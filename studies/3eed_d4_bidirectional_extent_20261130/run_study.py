"""Seal paired predictions, then score existing 3EED Val with the official evaluator."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from bidirectional import ARMS, EPS, HERE, lite, predict
from compare_lite import RUN as PREVIOUS
from mechanism_inputs import frozen_data, init_worker, one_iou, truth
from run_anchor import d3, subsets
from score_table import summary

base = lite.base
RUN = base.WORK / "runs/3eed-d4-bidirectional-extent-20261130"
REPO = HERE.parents[1]
REG = REPO / "QWEN_C3_LITE_B_CANDIDATE.json"
STRATA = ("all", "length_under_20pct", "longest_extent_under_20pct", "all_axes_within_10pct")


def protocol():
    paths = ("bidirectional.py","category_priors.py","category-priors.json","run_study.py")
    registry = base.read(REG)
    for key in ("entry","method","d4","c3"):
        entry = registry[key]
        assert base.digest(REPO/entry["file"]) == entry["sha256"]
    assert base.read(HERE/"category-priors.json")["revision"] == registry["qwen_revision"]
    return dict(
        code={p:base.digest(HERE/p) for p in paths}, lite_b=base.digest(REG),
        prior_seal=base.digest(PREVIOUS/"predictions.seal.json"),
        panel="3EED single-object Val, previously exposed, 9694 queries", variants=list(ARMS),
        category_trigger=.8, gt_diagnostic_thresholds=dict(length_under=-.20, all_axes_accurate=.10),
        axis_order=["length","width","height"], training_steps=0, new_image_reads=0,
        rays="The exact support proxy rays used by the accepted frozen Lite-B reference; hits and misses.",
        bounds="Recompute with current other two axes; protect the original witnesses and first hits.")


def predict_one(job):
    item,reply,old,priors = job
    result = predict(item["frame"],reply,priors)
    assert old["uid"] == item["uid"]
    assert result["boxes"]["Lite-B"] == old["boxes"]["Lite-B"]
    return result | dict(uid=item["uid"],suffix=item["frame"]["suffix"])


def build(workers):
    sys.addaudithook(base.blind)
    roster,_,replies,_ = frozen_data()
    src = base.read(PREVIOUS/"predictions.seal.json")
    assert not src["labels_read"]
    priors = {k:v["dimensions"] for k,v in base.read(HERE/"category-priors.json")["priors"].items()}
    RUN.mkdir(parents=True,exist_ok=True)
    plan = protocol()
    base.write(RUN/"protocol.json",plan)
    files = {}
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        for platform,items in roster.items():
            path = PREVIOUS/f"{platform}.predictions.json"
            assert src["payloads"][platform] == base.digest(path)
            jobs = ((item,replies[item["uid"]],row,priors)
                    for item,row in zip(items,base.read(path),strict=True))
            rows = list(pool.map(predict_one,jobs,chunksize=12))
            out = RUN/f"{platform}.predictions.json"
            base.write(out,rows)
            files[platform] = base.digest(out)
            print(platform,len(rows),"predictions sealed",flush=True)
    base.write(RUN/"seal.json",dict(plan=base.digest(RUN/"protocol.json"),predictions=files,labels_read=False))


def geometry_errors(box,target):
    if box is None:
        return None
    target = np.asarray(target[:7],float)
    box = np.asarray(box,float)
    long_axis = int(target[4]>target[3])
    gt_yaw = target[6]+long_axis*np.pi/2
    delta = box[6]-gt_yaw
    axis_swapped = bool(abs(np.sin(delta))>abs(np.cos(delta)))
    pred_order = [4,3,5] if axis_swapped else [3,4,5]
    ratios = box[pred_order]/target[[3+long_axis,4-long_axis,5]]
    displacement = box[:3]-target[:3]
    return dict(signed=(ratios-1).tolist(), center=float(np.linalg.norm(displacement)),
                center_xy=float(np.linalg.norm(displacement[:2])), axis_swapped=axis_swapped,
                longest_extent_error=float(max(box[3:5])/max(target[3:5])-1))


def score_one(job):
    platform,row,gt = job
    errors = {a:geometry_errors(row["boxes"][a],gt) for a in ARMS}
    return one_iou((platform,row,gt)) | dict(uid=row["uid"], errors=errors)


def in_stratum(error, name):
    if name == "all":
        return True
    if error is None:
        return False
    if name == "length_under_20pct":
        return error["signed"][0] < -.20
    if name == "longest_extent_under_20pct":
        return error["longest_extent_error"] < -.20
    return max(abs(x) for x in error["signed"]) <= .10


def describe(rows):
    out = {}
    for a in ARMS:
        e = [r["errors"][a] for r in rows if r["errors"][a] is not None]
        signed = np.asarray([v["signed"] for v in e],float)
        coverage = [r["base_support"] if a=="Lite-B" or a not in r["details"]
                    else r["details"][a]["support_fraction"] for r in rows]
        coverage = [c for c in coverage if c is not None]
        changed = sum(a in r["details"] and any(abs(x)>EPS for x in r["details"][a]["axis_delta_m"]) for r in rows)
        out[a] = dict(
            official=summary(np.array([r["official"][a] for r in rows])),
            oriented=summary(np.array([r["oriented"][a] for r in rows])), changed_queries=changed,
            measured_mean_inside_pct=100*float(np.mean(coverage)) if coverage else None,
            measured_support_n=len(coverage))
        if e:
            out[a].update(valid=len(e), mean_abs_dimension_error_pct=(100*abs(signed).mean(0)).tolist(),
                          median_dimension_error_pct=(100*np.median(signed,axis=0)).tolist(),
                          dimension_under_20pct=(signed<-.20).sum(0).tolist(),
                          longest_extent_mean_abs_error_pct=100*float(np.mean([abs(v["longest_extent_error"]) for v in e])),
                          axis_swapped=sum(v["axis_swapped"] for v in e),
                          center_median_m=float(np.median([v["center"] for v in e])),
                          center_xy_median_m=float(np.median([v["center_xy"] for v in e])))
        if a != "Lite-B":
            d = np.asarray([r["oriented"][a]-r["oriented"]["Lite-B"] for r in rows])
            out[a].update(oriented_improved=int((d>EPS).sum()),oriented_worsened=int((d < -EPS).sum()),
                          harmed_acc50=sum(r["oriented"]["Lite-B"]>.5>=r["oriented"][a] for r in rows),
                          rescued_acc50=sum(r["oriented"][a]>.5>=r["oriented"]["Lite-B"] for r in rows))
    return out


def physical(rows):
    eligible = [r for r in rows if r["eligible"]]
    counts = dict(eligible=len(eligible), support_queries=sum(r["support_rays"]>0 for r in rows),
                  supported_classes=dict(Counter(r.get("category") or "unresolved" for r in eligible)),
                  hits=sum(r["baseline_hits"] for r in eligible),
                  misses=sum(r["support_rays"]-r["baseline_hits"] for r in eligible))
    for a in ARMS[1:]:
        d = [r["details"][a] for r in eligible]
        deltas = np.asarray([v["axis_delta_m"] for v in d]).reshape(-1,3)
        changed = np.any(abs(deltas)>EPS,axis=1)
        selected = [r for r,on in zip(eligible,changed,strict=True) if on]
        beyond_ref = np.asarray([np.asarray(r["boxes"][a][3:6]) > np.asarray(r["reference_size"])+EPS
                                 for r in selected]).reshape(-1,3)
        image_change = [r["details"][a]["image_delta"] for r in selected if r["details"][a]["image_delta"] is not None]
        counts[a] = dict(changed=int(changed.sum()),expanded=(deltas>EPS).sum(0).tolist(),
                         shrunk=(deltas < -EPS).sum(0).tolist(),
                         beyond_reference_queries=int(beyond_ref.any(1).sum()),
                         beyond_reference_axes=beyond_ref.sum(0).tolist(),
                         improved_image_queries=sum(v < -lite.legacy.VALUE_EPS for v in image_change),
                         worsen_image_queries=sum(v > lite.legacy.VALUE_EPS for v in image_change),
                         hits_checked=sum(r["baseline_hits"] for r in selected),
                         misses_checked=sum(r["support_rays"]-r["baseline_hits"] for r in selected),
                         max_depth_delta=max((v["max_hit_delta"] for v in d),default=0.),
                         **{k:sum(v[k] for v in d) for k in ("attempts","physical_reject","image_reject")},
                         **{k:np.asarray([v[k] for v in d],int).sum(0).tolist()
                            for k in ("expand_room","unbounded","target_expand","target_shrink")})
    return counts


def score(workers):
    seal = base.read(RUN/"seal.json")
    assert not seal["labels_read"] and seal["plan"] == base.digest(RUN/"protocol.json")
    assert base.read(RUN/"protocol.json") == protocol()
    roster,inventory,_,_ = frozen_data()
    assert all(seal["predictions"][p] == base.digest(RUN/f"{p}.predictions.json") for p in roster)
    data = {}
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        for p,queries in roster.items():
            raw = base.read(RUN/f"{p}.predictions.json")
            assert [r["uid"] for r in raw] == [r["uid"] for r in queries]
            gt = truth(inventory,p)
            jobs = ((p,r,gt[r["uid"]]) for r in raw)
            scores = list(pool.map(score_one,jobs,chunksize=24))
            previous = base.read(PREVIOUS/f"{p}.scores.json")
            for current,old in zip(scores,previous,strict=True):
                assert current["uid"] == old["uid"]
                assert all(current[k]["Lite-B"]==old[k]["Lite-B"] for k in ("official","oriented"))
            data[p] = [r|s for r,s in zip(raw,scores,strict=True)]
            base.write(RUN/f"{p}.scores.json",data[p])
            print(p,len(raw),"scored",flush=True)
    parts = subsets(data)
    stats = {p:{name:describe([r for r in rows if in_stratum(r["errors"]["Lite-B"],name)])
                for name in STRATA} for p,rows in parts.items()}
    cohorts = {p:[r["recording"] for r in rows] for p,rows in roster.items()}
    paired = {}
    for kind in ("official","oriented"):
        paired[kind] = {}
        for a in ARMS[1:]:
            group = {p:{key:np.asarray([r[kind][arm] for r in rows])
                         for key,arm in (("TF2",a),("historical_F","Lite-B"))}
                     for p,rows in data.items()}
            paired[kind][a] = d3.previous.paired(group,cohorts)
    result = dict(protocol=protocol(),prediction_seal=base.digest(RUN/"seal.json"),
                  stats=stats,physical={p:physical(rows) for p,rows in parts.items()},paired=paired)
    base.write(HERE/"results.json",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("build","score"))
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    {"build":build,"score":score}[args.phase](args.workers)
