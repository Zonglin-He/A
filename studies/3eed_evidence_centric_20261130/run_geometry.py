"""Build predictions without ground-truth access and evaluate paired interventions."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from panels import KITTI, PLATFORMS, REG, RUN, read_inputs, targets, install_scoring_geometry
from reconstruct import ARMS, FACTORS, HERE, METHODS, arm, base, reconstruct
from mechanism_inputs import init_worker, one_iou


def protocol(pins):
    registration = base.read(REG)
    for item in (registration["entry"],registration["method"],registration["d4"],registration["c3"]):
        assert base.digest(REG.parent/item["file"])==item["sha256"]
    return dict(code={p:base.digest(HERE/p) for p in ("run_geometry.py","panels.py","reconstruct.py")},
                registration=base.digest(REG),panels=pins,methods=list(METHODS),factors=list(FACTORS),
                trim_quantiles=[.05,.95],training_steps=0,new_model_calls=0)


def evaluate_row(item):
    t = perf_counter()
    result = reconstruct(item["frame"],item["answers"])
    if "previous" in item:
        assert result["boxes"][arm("Lite-B",1.)]==item["previous"]
    if "d4" in item:
        assert result["boxes"][arm("Reference-fixed",1.)]==item["d4"]
    return result|dict(uid=item["uid"],suffix=item["frame"]["suffix"],seconds=perf_counter()-t)


def seal_file(panel):
    return RUN/f"{panel}.seal.json"


def prediction_file(panel):
    return RUN/f"{panel}.json"


def build(workers,nuscenes):
    import sys
    sys.addaudithook(base.blind)
    banks,pins = read_inputs(all_core=not nuscenes,nuscenes=nuscenes)
    plan = protocol(pins)
    RUN.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        for panel,items in banks.items():
            rows = list(pool.map(evaluate_row,items,chunksize=12))
            base.write(prediction_file(panel),rows)
            base.write(seal_file(panel),dict(protocol=plan,queries=len(rows),labels_read=False,
                                            predictions=base.digest(prediction_file(panel))))
            print(panel,len(rows),"predictions sealed",flush=True)


def score_row(job):
    from metrics import box_geometry, oriented_iou

    panel,row,label = job
    gt = label["box"]
    if panel in PLATFORMS:
        scored = one_iou((panel,row,gt))
    else:
        target = box_geometry(gt)
        scored = {"oriented":{name:0. if b is None else oriented_iou(target,box_geometry(b))
                              for name,b in row["boxes"].items()}}
    errors = {}
    tdims = np.asarray(gt[3:6],float)
    gt_size = sorted(tdims[:2],reverse=True)+[tdims[2]]
    for name,box in row["boxes"].items():
        if box is None:
            continue
        current = sorted(box[3:5],reverse=True)+[box[5]]
        errors[name] = dict(relative_size=(np.asarray(current)/gt_size-1).tolist(),
                            center_m=float(np.linalg.norm(np.asarray(box[:3])-gt[:3])))
    return row|scored|dict(errors=errors,category=label["category"],recording=label["recording"])


def scores(rows,key):
    vals = {a:np.asarray([r[key][a] for r in rows]) for a in ARMS}
    grouped = {}
    for field in ("category","recording"):
        blocks = defaultdict(list)
        for i,r in enumerate(rows):
            blocks[r[field]].append(i)
        grouped[field] = [np.asarray(v) for v in blocks.values()]
    out = {}
    for a, v in vals.items():
        out[a] = dict(miou=100*float(v.mean()),acc25=100*float((v>.25).mean()),acc50=100*float((v>.5).mean()),
                      category_macro_miou=100*float(np.mean([v[p].mean() for p in grouped["category"]])),
                      recording_macro_miou=100*float(np.mean([v[p].mean() for p in grouped["recording"]])))
    dif = vals[arm("Evidence",1.)] - vals[arm("Reference-fixed",1.)]
    blocks = grouped["recording"]
    sel = np.random.default_rng(20261130).integers(len(blocks), size=(5000,len(blocks)))
    counts = np.asarray([len(i) for i in blocks])
    totals = np.asarray([dif[i].sum() for i in blocks])
    out["evidence_minus_reference"] = dict(pp=100*float(dif.mean()),ci95=(
        np.quantile(100*totals[sel].sum(1)/counts[sel].sum(1),[.025,.975]).tolist()))
    return out


def describe(rows):
    if not rows:
        return dict(n=0)
    supported = [r for r in rows if r["supported"]]
    report = dict(n=len(rows),supported=len(supported),recordings=len({r["recording"] for r in rows}),
                  categories=len({r["category"] for r in rows}))
    for key in ("oriented","official"):
        if all(key in r for r in rows):
            report[key] = scores(rows,key)
    if not supported:
        return report
    report["support"] = {}
    report["perturbation"] = {}
    report["observations"] = {}
    report["physical"] = {}
    for f in FACTORS:
        k = str(f)
        valid = [r["support"][k] for r in supported]
        report["support"][k] = dict(median_jaccard=float(np.median([v["jaccard"] for v in valid])),
                                     changed=sum(v["jaccard"]<1 for v in valid),
                                     missing=sum(v["count"]==0 for v in valid))
        report["observations"][k] = dict(
            floors_xyz=np.asarray([r["active_floors"][k] for r in supported],int).sum(0).tolist(),
            beyond_original_reference=sum(any(r["beyond_reference"][k]) for r in supported))
    for m in METHODS:
        report["perturbation"][m] = {}
        for f in FACTORS:
            a,b = arm(m,1.),arm(m,f)
            vv = [r for r in supported if r["boxes"][a] is not None and r["boxes"][b] is not None]
            if not vv:
                continue
            before,after = (np.asarray([r["boxes"][key] for r in vv]) for key in (a,b))
            dr = np.log(after[:,3:6]/before[:,3:6])
            if f!=1.:
                report["perturbation"][m][str(f)] = dict(
                    mean_abs_log_size_response=float(np.mean(np.abs(dr))),
                    median_size_elasticity_xyz=np.median(dr/np.log(f),axis=0).tolist(),
                    median_center_shift_m=float(np.median(np.linalg.norm(after[:,:3]-before[:,:3],axis=1))),
                    n=len(vv))
            de = np.asarray([r["errors"][b]["relative_size"] for r in vv])
            report["physical"][b] = dict(
                support_containment=100*float(np.mean([r["coverage"][b] for r in vv])),
                ray_loss=float(np.mean([r["ray_loss"][b] for r in vv])),
                center_error_m=float(np.median([r["errors"][b]["center_m"] for r in vv])),
                dimension_mean_abs_error_pct=100*np.abs(de).mean(),
                valid=len(vv))
    return report


def score(workers,nuscenes):
    install_scoring_geometry()
    banks,pins = read_inputs(all_core=True,nuscenes=nuscenes)
    plan = protocol(pins)
    data = {}
    receipts = {}
    for panel,items in banks.items():
        receipt = base.read(seal_file(panel))
        assert not receipt["labels_read"] and receipt["predictions"]==base.digest(prediction_file(panel))
        assert receipt["protocol"]["panels"][panel]==plan["panels"][panel]
        assert receipt["protocol"]["code"]==plan["code"]
        receipts[panel] = base.digest(seal_file(panel))
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        for panel,items in banks.items():
            gt = targets(panel,items)
            rows = base.read(prediction_file(panel))
            assert [r["uid"] for r in rows]==[r["uid"] for r in items]
            jobs = ((panel,row,gt[row["uid"]]) for row in rows)
            data[panel] = list(pool.map(score_row,jobs,chunksize=12))
            base.write(RUN/f"{panel}.scored.json",data[panel])
            print(panel,len(rows),"scored",flush=True)
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"]+data["mono-train"]
    result = dict(protocol=plan,receipts=receipts,panels={})
    for p,rows in data.items():
        classes = sorted({r["category"] for r in rows})
        result["panels"][p] = dict(
            all=describe(rows),supported=describe([r for r in rows if r["supported"]]),
            by_category={c:describe([r for r in rows if r["category"]==c]) for c in classes})
    panels = ["3EED","Mono3DRefer","kitti"]+(["talk-mini"] if nuscenes else [])
    result["panel_equal_oriented_miou"] = {
        a:float(np.mean([result["panels"][p]["all"]["oriented"][a]["miou"] for p in panels]))
        for a in ARMS}
    result["panel_macro_members"] = panels
    base.write(HERE/"reconstruction-results.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("build","score"))
    parser.add_argument("--talk-mini",action="store_true")
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    {"build":build,"score":score}[args.phase](args.workers,args.talk_mini)
