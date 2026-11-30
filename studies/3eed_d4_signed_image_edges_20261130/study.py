"""Diagnose signed image-edge directions on sealed D4 translation candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_d4_mechanism_diagnosis_20261130"))
from mechanism_inputs import REG, base, frozen_data, init_worker, one_iou, truth
from native_cohort import PARENT

RUN = base.WORK/"runs/3eed-d4-signed-image-edges-20261130"
EPS = 1e-8
PIXEL_EDGE = 2
GT_EDGE_AGREEMENT = .05
AXIS_MAGNITUDE = .1
POOL_ORDER = ((1,3),(2,4))
EDGES = ("left","top","right","bottom")
EDGE_SETS = ("all","interior","gt_edge_agreement",*EDGES)


def envelope(corners,k):
    if corners[:,2].min()<=.1:
        return None
    projected = corners @ k.T
    uv = projected[:,:2]/projected[:,2:3]
    return np.r_[uv.min(0),uv.max(0)]


def projection(box,axes,transform):
    from geometry import SIGNS

    xyz = (SIGNS*np.asarray(box[3:6])) @ axes.T + box[:3]
    return xyz @ transform[:3,:3].T + transform[:3,3]


def edge_jacobian(corners,cam_basis,k):
    labels = corners @ k.T
    deriv = k @ cam_basis
    uv = labels[:,:2]/labels[:,2:3]
    jac = (deriv[:2] - uv[:,:,None]*deriv[2]) / labels[:,2,None,None]
    edges = np.r_[uv.min(0),uv.max(0)]
    # At a tied extremum average the active derivatives to get the symmetric subgradient.
    return np.stack([jac[np.isclose(uv[:,i%2],e,atol=EPS,rtol=0),i%2].mean(0)
                     for i,e in enumerate(edges)])


def iou(projection,roi):
    overlap = np.maximum(np.minimum(projection[2:],roi[2:])-np.maximum(projection[:2],roi[:2]),0.)
    inter = overlap.prod()
    return float(inter / ((projection[2:]-projection[:2]).prod()+(roi[2:]-roi[:2]).prod()-inter))


def gradients(rectangles,jacobian,roi,scale,size):
    normalized = (rectangles-roi)/scale
    lo = np.clip(rectangles,0,np.tile(size,2))
    return dict(residual=normalized.tolist(),jacobian=(jacobian/scale[:,None]).tolist(),
                iou=[iou(b,roi) for b in lo])


def build_query(job):
    from cray_simple import geometry as g
    from live_2d import visible_rectangle
    from trace_pairs import box_axes

    item,reply,bank = job
    row = dict(uid=item["uid"],stage="no_support")
    candidates = bank["candidates"]
    if len(candidates)!=5 or reply is None:
        return row
    spec,size,transform = g.camera(item["frame"])
    k,_,dist,_ = spec.validated()
    roi = visible_rectangle(np.asarray(reply["2d"]["value"])*np.tile(size,2)/1000.,size)
    if roi is None or np.any(dist) or not np.allclose(k[2],[0,0,1]):
        row["stage"]="no_projection"
        return row
    ref = np.asarray([candidate["reference"] for candidate in candidates])
    done = np.asarray([candidate["completed"] for candidate in candidates])
    axes = box_axes(ref[0,6])
    expected = ((ref[1:,:3]-ref[0,:3])@axes)[:,:2]
    np.testing.assert_allclose(expected,np.r_[np.eye(2),-np.eye(2)]*ref[0,3:5]/4,atol=EPS,rtol=0)
    assert np.array_equal(done[0],bank["boxes"]["D4"])
    scale = np.tile(roi[2:]-roi[:2],2)
    row.update(stage="valid",roi=roi.tolist(),size=size.tolist(),calibration=k.tolist(),
               transform=transform.tolist(),base_axes=axes.tolist(),blocks={})
    for arm,boxes in (("reference",ref),("completed",done)):
        geometry = [projection(b,box_axes(b[6]),transform) for b in boxes]
        rectangles = [envelope(c,k) for c in geometry]
        if any(b is None for b in rectangles):
            continue
        jacobian = edge_jacobian(geometry[0],transform[:3,:3]@axes[:,:2],k)
        row["blocks"][arm] = gradients(np.asarray(rectangles),jacobian,roi,scale,size)
    if not row["blocks"]:
        row["stage"]="no_projection"
    return row


def correct_sign(pred,want):
    aligned = pred*want
    good = abs(want)>EPS
    return [None if not keep else .5 if abs(x)<=EPS else float(x>0)
            for x,keep in zip(aligned,good,strict=True)]


def directional(block,masks,wanted,boxes,axis,gt,truth_iou):
    residual = np.asarray(block["residual"])
    j = np.asarray(block["jacobian"])
    out = {}
    step_indices = np.asarray(POOL_ORDER)
    delta2 = ((boxes[:,:3]-gt[:3])@axis)[:,:2]
    # Compare Euclidean horizontal error between archived +/- candidates.
    cost_center = np.sum(delta2**2,axis=1)
    pair_gt = cost_center[step_indices[:,1]] - cost_center[step_indices[:,0]]
    for name,keep in masks.items():
        keep=np.asarray(keep,dtype=bool)
        if not keep.any():
            continue
        locally = -j[keep].T@residual[0,keep]
        losses = np.square(residual[:,keep]).mean(1)
        diff = losses[step_indices[:,1]]-losses[step_indices[:,0]]
        length = np.linalg.norm(locally)*np.linalg.norm(wanted)
        out[name] = dict(
            sign=correct_sign(locally,wanted),
            sign_large=correct_sign(locally,np.where(abs(wanted)>=AXIS_MAGNITUDE,wanted,0.)),
            angle_cos=None if length<=EPS else float(np.dot(locally,wanted)/length),
            pair=correct_sign(diff,pair_gt),
            edge_winner=int(np.argmin(losses)),
            edge_iou=float(truth_iou[int(np.argmin(losses))]),
            edges=int(keep.sum()), directions=locally.tolist(),
        )
    uv_scores = np.asarray(block["iou"])
    uv_diff = uv_scores[step_indices[:,0]]-uv_scores[step_indices[:,1]]
    out["iou"] = dict(pair=correct_sign(uv_diff,pair_gt),
        winner=int(np.argmax(uv_scores)),winner_iou=float(truth_iou[np.argmax(uv_scores)]))
    out["D4_iou"] = float(truth_iou[0])
    out["oracle_iou"] = float(max(truth_iou))
    return out


def score_query(job):
    from metrics import box_geometry

    p,entry,row,bank,gt,history = job
    ans = dict(uid=entry["uid"],recording=entry["recording"],stage=row["stage"],blocks={})
    if not row.get("blocks"):
        return ans
    roi,size,transform,k,ax = (np.asarray(row[key],dtype=float) for key in
                             ("roi","size","transform","calibration","base_axes"))
    nonborder = np.r_[roi[:2],size-roi[2:]] > PIXEL_EDGE
    _,_,_,true_corners = box_geometry(gt[:7])
    true_cam = true_corners @ transform[:3,:3].T + transform[:3,3]
    gt_box = envelope(true_cam,k)
    masks = dict(all=[True]*4,interior=nonborder.tolist())
    masks.update({name:(np.eye(4,dtype=bool)[i] & nonborder).tolist()
                  for i,name in enumerate(EDGES)})
    if gt_box is not None:
        difference = abs(gt_box-roi)/np.tile(roi[2:]-roi[:2],2)
        within_image = np.r_[gt_box[:2],size-gt_box[2:]] > PIXEL_EDGE
        masks["gt_edge_agreement"] = (nonborder & within_image & (difference<=GT_EDGE_AGREEMENT)).tolist()
    ans.update(nonborder=nonborder.tolist(),gt_agreement=masks.get("gt_edge_agreement"))
    ans["clear_support"] = bool(history["selected_gt"]>=5 and history["gt"]>0
                                and history["selected_gt"]>=.8*history["selected"]
                                and history["selected_gt"]>=.8*history["gt"])
    for method,data in row["blocks"].items():
        key = "reference" if method=="reference" else "completed"
        geometry = np.asarray([v[key] for v in bank["candidates"]])
        box_map = {str(i):box for i,box in enumerate(geometry)}
        values=one_iou((p,dict(suffix=bank["suffix"],boxes=box_map),gt))
        target_iou=[values["official"][str(i)] for i in range(5)]
        if method=="completed":
            assert target_iou[0] == history["official"]["D4"]
        wanted=((np.asarray(gt[:3])-geometry[0,:3])@ax)[:2]
        ans["blocks"][method]=directional(data,masks,wanted,geometry,ax,np.asarray(gt),np.asarray(target_iou))
    return ans


def combine(group):
    values=[x for x in group if x is not None]
    return dict(n=len(values),mean=float(np.mean(values)) if values else None)


def summary(rows,arm):
    v=[r["blocks"][arm] for r in rows if arm in r["blocks"]]
    out = dict(n=len(v),n_clear=sum(r.get("clear_support",False) for r in rows if arm in r["blocks"]))
    if not v:
        return out
    out["pool"]={key:combine(a[key] for a in v)["mean"]
                 for key in ("D4_iou","oracle_iou")}
    out["iou"] = dict(pair=combine(x for a in v for x in a["iou"]["pair"]),
                      selected_miou=float(np.mean([a["iou"]["winner_iou"] for a in v])))
    for name in EDGE_SETS:
        group=[r[name] for r in v if name in r]
        out[name] = dict(n=len(group),**{k:combine(x for r in group for x in r[k])
                                     for k in ("sign","sign_large","pair")},
                         by_axis=[combine(r["sign"][axis] for r in group) for axis in range(2)],
                         angle_cos=combine(r["angle_cos"] for r in group),
                         selected_miou=combine(r["edge_iou"] for r in group)["mean"],
                         usable_edges=combine(r["edges"] for r in group)["mean"])
        if group:
            paired=[r for r in v if name in r]
            out[name]["matched_iou_pair"]=combine(d for r in paired for d in r["iou"]["pair"])
    return out


def sign_difference(record,kind,control):
    if kind not in record:
        return 0.,0
    current = record[kind]["sign_large"]
    other = record[control]["sign_large"] if control is not None else (.5,.5)
    differences = [a-b for a,b in zip(current,other,strict=True) if a is not None and b is not None]
    return sum(differences),len(differences)


def paired_ci(data,arm):
    """Bootstrap pooled differences within platform and recording."""
    pairs=(
        ("sign_vs_chance",lambda r:sign_difference(r,"all",None)),
        ("gt_edge_sign_vs_chance",lambda r:sign_difference(r,"gt_edge_agreement",None)),
        ("gt_edge_sign_vs_all_matched",lambda r:sign_difference(r,"gt_edge_agreement","all")),
        ("signed_pair_vs_iou",lambda r:(sum(a-b for a,b in zip(r["all"]["pair"],r["iou"]["pair"],strict=True)
                                         if a is not None and b is not None),
                                        sum(a is not None and b is not None for a,b in zip(r["all"]["pair"],r["iou"]["pair"],strict=True)))),
        ("signed_selection_miou_vs_iou",lambda r:(r["all"]["edge_iou"]-r["iou"]["winner_iou"],1)),
    )
    result={}
    for name,extract in pairs:
        points = np.zeros(2)
        samples = np.zeros((10000,2))
        for i,group in enumerate(data.values()):
            good = [q for q in group if arm in q["blocks"]]
            _,rids = np.unique([q["recording"] for q in good],return_inverse=True)
            n = rids.max()+1
            paired = np.array([extract(q["blocks"][arm]) for q in good])
            selected = np.random.default_rng(20261130+i).integers(n,size=(10000,n))
            points += paired.sum(0)
            samples += np.stack([np.bincount(rids,weights=v)[selected].sum(axis=1) for v in paired.T],axis=1)
        dist = 100*samples[:,0]/samples[:,1]
        result[name] = dict(delta_pp=float(100*points[0]/points[1]),
                            ci95_pp=np.quantile(dist,[.025,.975]).tolist())
    return result


def assets():
    roster,inventory,cache,d4=frozen_data()
    pin = PARENT/"prediction-seal.json"
    seal = base.read(pin)
    assert not seal["labels_read"] and seal["plan"]==base.digest(PARENT/"protocol.json")
    assert base.read(PARENT/"protocol.json")["d4_registration"]==base.digest(REG)
    pred={}
    for p,rr in roster.items():
        f=PARENT/f"{p}.prediction.json"
        assert base.digest(f)==seal["payloads"][p]
        pred[p]=base.read(f)
        assert all(q["uid"]==a["uid"] and a["boxes"]["D4"]==d4[p][q["uid"]]["boxes"]["D4"]
                   for q,a in zip(rr,pred[p],strict=True))
    plan=dict(d4=base.digest(REG),archived_candidates=base.digest(pin),code=base.digest(Path(__file__)),
              guess="squared signed edge residual normalized by 2D ROI, negative horizontal gradient",
              truncation_margin_px=PIXEL_EDGE,offline_gt_edge_agreement=GT_EDGE_AGREEMENT,
              min_meaningful_direction_m=AXIS_MAGNITUDE,
              source="sealed D4 zero + four existing quarter-extent horizontal translations")
    return roster,inventory,cache,pred,plan


def run(phase,workers):
    from mechanism_inputs import ORACLE,oracle_rows

    if phase=="build":
        sys.addaudithook(base.blind)
    roster,inventory,cache,pred,plan=assets()
    seal=RUN/"signals.seal.json"
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        if phase=="build":
            stamps={}
            for p,items in roster.items():
                jobs=((q,cache[q["uid"]],a) for q,a in zip(items,pred[p],strict=True))
                rows=list(pool.map(build_query,jobs,chunksize=24))
                f=RUN/f"{p}.signals.json"
                base.write(f,rows)
                stamps[p]=base.digest(f)
                print(p,len(rows),"sealed",flush=True)
            base.write(seal,dict(protocol=plan,payloads=stamps,labels_read=False))
            return
        pin=base.read(seal)
        assert pin["protocol"]==plan and not pin["labels_read"]
        paths={p:RUN/f"{p}.signals.json" for p in roster}
        assert all(base.digest(f)==pin["payloads"][p] for p,f in paths.items())
        out={}
        for p,items in roster.items():
            gt=truth(inventory,p)
            previous,_=oracle_rows(ORACLE,f"{p}.diagnosis.json")
            rows=base.read(paths[p])
            jobs=((p,q,r,b,gt[q["uid"]],previous[q["uid"]])
                  for q,r,b in zip(items,rows,pred[p],strict=True))
            scored=list(pool.map(score_query,jobs,chunksize=20))
            base.write(RUN/f"{p}.scores.json",scored)
            out[p]=scored
            print(p,len(scored),"scored",flush=True)
    union=[r for group in out.values() for r in group]
    strata={**out,"pooled":union,"clear_support":[r for r in union if r.get("clear_support",False)]}
    results={arm:{p:summary(v,arm) for p,v in strata.items()} for arm in ("reference","completed")}
    base.write(HERE/"results.json",dict(plan=plan,signal_seal=base.digest(seal),
               summaries=results,paired={arm:paired_ci(out,arm) for arm in results}))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("build","score"))
    ap.add_argument("--workers",type=int,default=10)
    args=ap.parse_args()
    run(args.phase,args.workers)
