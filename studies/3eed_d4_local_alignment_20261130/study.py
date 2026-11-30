"""Test small visual center steps on D4 with and without a fixed-ray gate."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_d4_mechanism_diagnosis_20261130"))
from mechanism_inputs import CORE, ORACLE, REG, base, bbox_scene, complete, depth_regions
from mechanism_inputs import frozen_data, init_worker, one_iou, oracle_rows, truth
from run_templates import metrics, subsets

RUN = base.WORK/"runs/3eed-d4-local-alignment-20261130"
EDGE = base.WORK/"runs/3eed-d4-signed-image-edges-20261130"
ARMS = ("D4","C3","C4")
STEPS = (0.,.05,.10,.15,.20)
EDGE_MARGIN = 2
VALUE_EPS = 1e-12
RAY_EPS = 1e-8


def image_cost(box,axes,transform,k,roi,keep):
    from geometry import extent_corners

    xyz = extent_corners(box[:3],box[3:6],axes)
    cam = xyz @ transform[:3,:3].T + transform[:3,3]
    if np.any(cam[:,2]<=.1):
        return None
    pixels = cam @ k.T
    uv = pixels[:,:2]/pixels[:,2:3]
    rectangle = np.r_[uv.min(0),uv.max(0)]
    residual = (rectangle-roi)/np.tile(roi[2:]-roi[:2],2)
    return float(np.square(residual[keep]).mean())


def physical_values(depth,base_depth,measured,cap):
    from trace_pairs import clipped_residual

    changed = ((depth>0)!=(base_depth>0)) | ((depth>0)&(base_depth>0)&(abs(depth-base_depth)>RAY_EPS))
    return dict(physical=float(clipped_residual(depth,measured,cap).mean()),
                misses=int((depth<=0).sum()),changed_hit_or_depth=int(changed.sum()))


def select_trial(trials,physical_gate):
    origin = trials[0]
    best = origin
    for trial in trials[1:]:
        if trial["visual"] is None:
            continue
        if physical_gate and trial["physical"] > origin["physical"]+VALUE_EPS:
            continue
        if trial["visual"] < best["visual"]-VALUE_EPS:
            best = trial
    return best


def predict_row(job):
    from extent_attention_entry import first_hits_match
    from live_2d import live
    from trace_pairs import box_axes
    from unified import project

    item,reply,baseline,signal=job
    d4 = baseline["boxes"]["D4"]
    result = dict(uid=item["uid"],suffix=baseline["suffix"],boxes=dict.fromkeys(ARMS,d4),
                  trial_audit=None,selected={},stage="no_direction")
    if not signal.get("blocks",{}).get("completed"):
        return result
    roi,size,transform,k,axes = (np.asarray(signal[name]) for name in
                                ("roi","size","transform","calibration","base_axes"))
    keep = np.r_[roi[:2],size-roi[2:]]>EDGE_MARGIN
    if not keep.any():
        return result
    data = signal["blocks"]["completed"]
    jacobian = np.asarray(data["jacobian"])
    residual = np.asarray(data["residual"])[0]
    direction = -jacobian[keep].T @ residual[keep]
    length = np.linalg.norm(direction)
    if length<=VALUE_EPS:
        return result
    direction = (axes[:,:2] @ (direction/length))[:2]
    scene,span,_ = bbox_scene(item,reply)
    assert np.array_equal(transform,scene.transform) and np.array_equal(roi,scene.window)
    region, = depth_regions(scene.evidence,scene.spec,scene.size,scene.window,span,1)
    rays = scene.rays[region.associated]
    measured = rays[:,2]
    support = scene.evidence.g.rigid_xyz(region.points,scene.raw_from_model)
    sigma = max(.1,.5*min(scene.prior[:2]))
    reference = np.asarray(baseline["boxes"]["reference_size"],dtype=float)
    assert np.allclose(box_axes(reference[6]),axes,atol=RAY_EPS,rtol=0)
    raw_d4 = np.asarray(d4,dtype=float)
    base_depth = live.first_depth(raw_d4,rays,transform)
    first = project(reference,support,rays,transform,dict(ray_casts=0))
    check,_ = complete(first,scene,rays)
    assert np.allclose(check,raw_d4,atol=RAY_EPS,rtol=0)
    assert first_hits_match(first.depth,base_depth)
    error = image_cost(raw_d4,axes,transform,k,roi,keep)
    assert error is not None and abs(error-np.square(residual[keep]).mean())<=RAY_EPS
    trials=[dict(alpha=0.,visual=error,box=d4,contracted=False,rollback=False,
                 max_depth_change=0.,**physical_values(base_depth,base_depth,measured,sigma))]
    for alpha in STEPS[1:]:
        moved = reference.copy()
        moved[:2] += alpha*direction
        proof = project(moved,support,rays,transform,dict(ray_casts=0))
        fitted,audit = complete(proof,scene,rays)
        depths = live.first_depth(fitted,rays,transform)
        assert first_hits_match(proof.depth,depths)
        trials.append(dict(alpha=alpha,visual=image_cost(fitted,axes,transform,k,roi,keep),
                           box=fitted.tolist(),
                           **audit,**physical_values(depths,base_depth,measured,sigma)))

    choices=dict(D4=trials[0],C3=select_trial(trials,False),C4=select_trial(trials,True))
    assert choices["C4"]["physical"]<=choices["D4"]["physical"]+VALUE_EPS
    for arm,choice in choices.items():
        result["boxes"][arm] = choice["box"]
        stamp = {f:choice[f] for f in ("alpha","physical","misses","changed_hit_or_depth","visual")}
        stamp["net_xy"] = float(np.linalg.norm(np.asarray(choice["box"][:2])-raw_d4[:2]))
        result["selected"][arm] = stamp
    result.update(stage="tested",rays=len(rays),trial_audit=dict(
        trials=len(trials)-1,scorable=sum(q["visual"] is not None for q in trials[1:]),
        physically_feasible=sum(q["physical"]<=trials[0]["physical"]+VALUE_EPS
                              and q["visual"] is not None for q in trials[1:]),
        rollback=sum(q["rollback"] for q in trials[1:]),
        contracted=sum(q["contracted"] for q in trials[1:]),
        max_depth_change=max(q["max_depth_change"] for q in trials[1:])))
    return result


def evaluate_row(job):
    p,row,gt,old = job
    center = np.asarray(gt[:2],dtype=float)
    values = one_iou((p,row,gt))
    assert values["official"]["D4"]==old["official"]["D4"]
    assert values["oriented"]["D4"]==old["oriented"]["D4"]
    out = {k:v for k,v in row.items() if k!="boxes"}
    out["xy"] = {a:None if b is None else float(np.linalg.norm(np.asarray(b[:2])-center))
                 for a,b in row["boxes"].items()}
    return out|values


def stat(values,aggregate=np.mean):
    v=list(values)
    return float(aggregate(v)) if v else None


def aggregate(rows):
    active=[r for r in rows if r["stage"]=="tested"]
    out = dict(n=len(rows),tested=len(active),
               total_trials=sum(r["trial_audit"]["trials"] for r in active),
               scorable_trials=sum(r["trial_audit"]["scorable"] for r in active),
               physically_feasible_trials=sum(r["trial_audit"]["physically_feasible"] for r in active),
               trial_rays=sum(r["rays"]*r["trial_audit"]["trials"] for r in active),
               rollback=sum(r["trial_audit"]["rollback"] for r in active),
               contracted=sum(r["trial_audit"]["contracted"] for r in active),
               max_depth_change=max((r["trial_audit"]["max_depth_change"] for r in active),default=0.),
               arms={})
    gate=[r for r in active if r["selected"]["C3"]["physical"]>r["selected"]["D4"]["physical"]+VALUE_EPS]
    assert all(r["selected"]["C3"]["alpha"]!=r["selected"]["C4"]["alpha"] for r in gate)
    out["gate_changes"]=len(gate)
    out["gate_returns_to_zero"]=sum(r["selected"]["C4"]["alpha"]==0. for r in gate)
    out["gate_paired_official"]= {arm:stat(100*r["official"][arm] for r in gate) for arm in ARMS}
    for a in ARMS:
        moved=[r for r in active if r["selected"][a]["alpha"]>0]
        out["arms"][a] = dict(
            moved=len(moved),
            alpha_hist=dict(Counter(str(r["selected"][a]["alpha"]) for r in active)),
            alpha_median_if_moved=stat((r["selected"][a]["alpha"] for r in moved),np.median),
            net_xy_median_if_moved=stat((r["selected"][a]["net_xy"] for r in moved),np.median),
            xy_median=stat((r["xy"][a] for r in rows if r["xy"][a] is not None),np.median),
            xy_mean=stat(r["xy"][a] for r in rows if r["xy"][a] is not None),
            xy_delta_if_moved=stat(r["xy"][a]-r["xy"]["D4"] for r in moved),
            center_improved=sum(r["xy"][a]<r["xy"]["D4"]-RAY_EPS for r in moved),
            center_worse=sum(r["xy"][a]>r["xy"]["D4"]+RAY_EPS for r in moved),
            physical_mean=stat(r["selected"][a]["physical"] for r in active),
            physical_delta_if_moved=stat(r["selected"][a]["physical"]-r["selected"]["D4"]["physical"] for r in moved),
            physical_bad=sum(r["selected"][a]["physical"]>r["selected"]["D4"]["physical"]+VALUE_EPS for r in active),
            miss_fraction_if_moved=stat(r["selected"][a]["misses"]/r["rays"] for r in moved),
            miss_fraction_D4_same_queries=stat(r["selected"]["D4"]["misses"]/r["rays"] for r in moved),
            visual_delta_if_moved=stat(r["selected"][a]["visual"]-r["selected"]["D4"]["visual"] for r in moved),
            changed_against_D4=sum(r["selected"][a]["changed_hit_or_depth"] for r in moved),
            moved_rays=sum(r["rays"] for r in moved),
            moved_miou={b:stat(100*r["official"][b] for r in moved) for b in ("D4",a)},
            threshold_rescue=sum(r["official"][a]>.5>=r["official"]["D4"] for r in rows),
            threshold_harm=sum(r["official"]["D4"]>.5>=r["official"][a] for r in rows))
    return out


def paired_xy(rows,roster):
    estimates = {}
    for a,b in (("C3","D4"),("C4","D4"),("C4","C3")):
        totals,counts,raw=[],[],[]
        for i,(p,group) in enumerate(rows.items()):
            use=[(r,item) for r,item in zip(group,roster[p],strict=True) if r["xy"]["D4"] is not None]
            values=np.array([r["xy"][a]-r["xy"][b] for r,_ in use])
            _,recordings=np.unique([item["recording"] for _,item in use],return_inverse=True)
            num=recordings.max()+1
            selected=np.random.default_rng(20261130+i).integers(num,size=(10000,num))
            totals.append(np.bincount(recordings,weights=values)[selected].sum(1))
            counts.append(np.bincount(recordings)[selected].sum(1))
            raw.extend(values.tolist())
        distribution=sum(totals)/sum(counts)
        estimates[f"{a}_vs_{b}"]=dict(delta_m=float(np.mean(raw)),ci95_m=np.quantile(distribution,[.025,.975]).tolist())
    return estimates


def inputs():
    roster,inventory,cache,baseline=frozen_data()
    stamp=EDGE/"signals.seal.json"
    seal=base.read(stamp)
    assert not seal["labels_read"] and seal["protocol"]["d4"]==base.digest(REG)
    assert seal["protocol"]["truncation_margin_px"]==EDGE_MARGIN
    blocks={}
    for p,group in roster.items():
        f=EDGE/f"{p}.signals.json"
        assert base.digest(f)==seal["payloads"][p]
        blocks[p]=base.read(f)
        assert [r["uid"] for r in blocks[p]]==[r["uid"] for r in group]
    plan=dict(code=base.digest(Path(__file__)),d4=base.digest(REG),
              d4_predictions=base.digest(CORE/"core-seal.json"),prior_signed_edges=base.digest(stamp),
              steps_m=list(STEPS),visual="non-truncated normalized squared edges at completed boxes",
              gate="same D4 rays including missed rays; physical non-increase within 1e-12",
              source_geometry={f:base.digest(HERE.parent/f) for f in
                            ("3eed_d4_physical_evidence_20261130/physical_entry.py",
                             "3eed_unified_hypotheses_20261129/unified.py",
                             "3eed_training_free_20261130/training_free_entry.py")},
              budget_selection="fixed absolute budget and no tuning on labels or metrics")
    return roster,inventory,cache,baseline,blocks,plan


def run(mode,workers):
    if mode=="build":
        sys.addaudithook(base.blind)
    roster,inventory,cache,baseline,signals,plan=inputs()
    stamp=RUN/"predictions.seal.json"
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        if mode=="build":
            payloads={}
            for p,group in roster.items():
                jobs=((r,cache[r["uid"]],baseline[p][r["uid"]],s)
                      for r,s in zip(group,signals[p],strict=True))
                data=list(pool.map(predict_row,jobs,chunksize=12))
                f=RUN/f"{p}.predictions.json"
                base.write(f,data)
                payloads[p]=base.digest(f)
                print(p,len(data),"sealed",flush=True)
            base.write(stamp,dict(plan=plan,payloads=payloads,labels_read=False))
            return
        published=base.read(stamp)
        assert published["plan"]==plan and not published["labels_read"]
        potential={p:RUN/f"{p}.predictions.json" for p in roster}
        assert all(base.digest(f)==published["payloads"][p] for p,f in potential.items())
        scored={}
        for p,group in roster.items():
            reference,_=oracle_rows(ORACLE,f"{p}.diagnosis.json")
            gt=truth(inventory,p)
            data=base.read(potential[p])
            assert [r["uid"] for r in data]==[r["uid"] for r in group]
            jobs=((p,r,gt[r["uid"]],reference[r["uid"]]) for r in data)
            scored[p]=list(pool.map(evaluate_row,jobs,chunksize=15))
            base.write(RUN/f"{p}.scores.json",scored[p])
            print(p,len(scored[p]),"scored",flush=True)
    result=dict(plan=plan,predictions=base.digest(stamp),
                scores=metrics(scored,roster,ARMS,(("C4","C3"),)),
                xy_effects=paired_xy(scored,roster),
                strata={p:aggregate(v) for p,v in subsets(scored).items()})
    base.write(HERE/"results.json",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("build","score"))
    ap.add_argument("--workers",type=int,default=10)
    args=ap.parse_args()
    run(args.mode,args.workers)
