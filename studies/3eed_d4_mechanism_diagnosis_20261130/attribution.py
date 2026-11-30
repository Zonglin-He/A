"""Audit D4 failure attribution against existing annotations and oracle outcomes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from mechanism_inputs import AXIS, HERE, NATIVE, ORACLE, REG, RUN, SIZE, base, bbox_scene
from mechanism_inputs import depth_regions, frozen_data, init_worker, oracle_rows, truth, verified_previous

MIN_POINTS = 5
CLEAR_SUPPORT = .8
MAX_SIBLING_IOU = .1
MIN_RIVAL_IOU = .5
MIN_RIVAL_MARGIN = .25
THRESHOLDS = (.5,.25)
HIT_EPS = 1e-8


def membership(points, geometry):
    center, half, axes, _ = geometry
    return (abs((points-center)@axes) <= half + HIT_EPS).all(1)


def image_key(item):
    return item["recording"], item["frame"]["rgb_sha"], item["frame"]["suffix"]


@lru_cache(maxsize=None)
def asset_digest(path):
    return base.digest(Path(path))


def observation_groups(group):
    images = defaultdict(list)
    for item in group:
        if not item["missing"]:
            images[image_key(item)].append(item)
    output = {}
    for items in images.values():
        scenes = defaultdict(list)
        for item in items:
            if len(items) > 1:
                frame = item["frame"]
                key = asset_digest(frame["points"]), asset_digest(frame["calibration"])
            else:
                key = None
            scenes[key].append(item["uid"])
        for uids in scenes.values():
            for uid in uids:
                output[uid] = [sibling for sibling in uids if sibling != uid]
    return output


def localize_identity(item,reply,own,rival,counts):
    """Locate where the alternate instance becomes dominant in D4's evidence."""
    scene,span,roi = bbox_scene(item,reply)
    if scene is None or scene.window is None or not len(roi):
        return "stage_unresolved", {}
    xyz = scene.evidence.g.rigid_xyz(scene.rays,np.linalg.inv(scene.transform))
    belongs = membership(xyz,own)
    other = membership(xyz,rival) & ~belongs
    windows = depth_regions(scene.evidence,scene.spec,scene.size,scene.window,span,1)
    ids = windows[0].associated if windows else np.empty(0,dtype=int)
    a, b = int(belongs[ids].sum()), int(other[ids].sum())
    tr, rr = int(belongs[roi].sum()), int(other[roi].sum())
    assert (len(ids),a,tr)==(counts["selected"],counts["selected_gt"],counts["gt"])
    tot = int(belongs.sum())
    if tr == 0 and tot >= MIN_POINTS and b >= MIN_POINTS and 2*b > len(ids):
        stage = "roi_excluded_visible_target"
    elif tr >= MIN_POINTS and a == 0 and b >= MIN_POINTS and 2*b > len(ids):
        stage = "window_selected_rival"
    elif a >= MIN_POINTS and a >= CLEAR_SUPPORT*len(ids) and b == 0:
        stage = "fit_shifted_to_rival"
    else:
        stage = "stage_unresolved"
    return stage,dict(target_visible=tot,target_roi=tr,rival_roi=rr,
                      target_selected=a,rival_selected=b,selected=len(ids))


def identity(item, reply, geometry, baseline, had_support, candidates):
    from metrics import box_geometry, oriented_iou

    if baseline is None:
        return dict(n_rivals=len(candidates),stage=None,rival_iou=0.,same_iou=0.,counts={})
    predicted = box_geometry(baseline)
    own = oriented_iou(predicted,geometry)
    if not candidates:
        return dict(n_rivals=0,stage=None,rival_iou=0.,same_iou=own,counts={})
    possibilities = [oriented_iou(predicted,rival) for rival in candidates]
    index = int(np.argmax(possibilities))
    alt = float(possibilities[index])
    strong = alt > MIN_RIVAL_IOU and alt-own >= MIN_RIVAL_MARGIN
    stage, counts = (localize_identity(item,reply,geometry,candidates[index],had_support)
                     if strong else (None,{}))
    return dict(n_rivals=len(candidates),stage=stage,rival_iou=alt,same_iou=own,counts=counts)


def category(row, threshold):
    value = row["scores"]
    d4 = value["D4"]
    if d4 > threshold:
        return "success","success"
    if row["identity"]["stage"] is not None:
        return "Instance Identity Error", row["identity"]["stage"]

    support = row["support"]
    quality = (support["selected_gt"] >= MIN_POINTS and support["gt"] > 0
               and support["selected_gt"] >= CLEAR_SUPPORT*support["selected"]
               and support["selected_gt"] >= CLEAR_SUPPORT*support["gt"])
    window_rescue = value["oracle_window"] > threshold
    support_rescue = value["oracle_support"] > threshold
    center_rescue = value["gt_center"] > threshold
    dims_rescue = value["gt_dims"] > threshold
    if window_rescue or support_rescue:
        if quality and (center_rescue or dims_rescue):
            return "Unresolved","competing_rescues_with_high_quality_support"
        return "Physical Support Error", ("window_rescue" if window_rescue else "point_support_rescue")
    if quality and (center_rescue or dims_rescue):
        return "Geometric Fitting Error", ("center_rescue" if center_rescue else "dimensions_rescue")
    if row["missing_prediction"]:
        return "Unresolved","no_prediction"
    if support["gt"]==0:
        return "Unresolved","no_target_return_in_roi"
    if support["gt"]<MIN_POINTS:
        return "Unresolved","fewer_than_five_target_returns"
    if not quality:
        return "Unresolved","no_confirmed_rescue_with_weak_support"
    return "Unresolved","clean_support_no_isolated_rescue"


def audit(job):
    from metrics import box_geometry, oriented_iou

    item,reply,pred,gt,other,prior,size,axis = job
    g = box_geometry(gt[:7])
    geoms = [box_geometry(x[:7]) for x in other]
    different = [x for x in geoms if oriented_iou(g,x) <= MAX_SIBLING_IOU]
    official = prior["official"]
    original = pred["boxes"]["D4"]
    scores = official | {"gt_dims":size["official"]["gt_dims"], "gt_xy":axis["official"]["gt_xy"],
                         "gt_z":axis["official"]["gt_z"]}
    assert official["D4"] == axis["official"]["D4"] == size["official"]["D4"]
    assert official["gt_center"] == axis["official"]["gt_center"] == size["official"]["gt_center"]
    if scores["D4"] <= max(THRESHOLDS):
        case = identity(item,reply,g,original,prior,different)
    else:
        case = dict(n_rivals=len(different),stage=None,counts={})
    row = dict(uid=item["uid"], recording=item["recording"],scores=scores,identity=case,
               missing_prediction=original is None,
               support={k:prior[k] for k in ("gt","selected","selected_gt","support_applied")},
               oracle_center_error=prior["centers"]["oracle_support"])
    row["attribution"] = {str(t):category(row,t) for t in THRESHOLDS}
    return row


def audit_pair(job):
    from metrics import box_geometry, oriented_iou

    chosen, priors, predictions, ground, supports = job
    a,b = (box_geometry(g[:7]) for g in ground)
    separated = oriented_iou(a,b) <= MAX_SIBLING_IOU
    result = []
    for i,(own,rival) in enumerate(((a,b),(b,a))):
        p = predictions[i]["boxes"]["D4"]
        if p is None:
            result.append(("unresolved",None))
            continue
        box = box_geometry(p)
        yes, no = oriented_iou(box,own), oriented_iou(box,rival)
        if separated and yes > MIN_RIVAL_IOU and yes-no >= MIN_RIVAL_MARGIN:
            result.append(("own",None))
        elif separated and no > MIN_RIVAL_IOU and no-yes >= MIN_RIVAL_MARGIN:
            stage,_ = localize_identity(chosen[i],priors[i],own,rival,supports[i])
            result.append(("rival",stage))
        else:
            result.append(("unresolved",None))
    return dict(separated=separated,outcome=result, recording=chosen[0]["recording"])


def statistics(rows, threshold):
    name = str(threshold)
    fail = [r for r in rows if r["scores"]["D4"] <= threshold]
    sub = Counter(r["attribution"][name][0] for r in fail)
    desc = Counter(r["attribution"][name][1] for r in fail)
    keyset = ("oracle_window","oracle_support","gt_center","gt_xy","gt_z","gt_dims")
    among_high = [r for r in fail if r["support"]["support_applied"]]
    return dict(queries=len(rows),failures=len(fail),with_distinct_labeled_rivals=
                sum(r["identity"]["n_rivals"]>0 for r in fail),categories=dict(sub),details=dict(desc),
                rescues={stage:sum(r["scores"][stage]>threshold for r in fail) for stage in keyset},
                mean_iou={stage:100*float(np.mean([r["scores"][stage] for r in rows]))
                          for stage in ("D4",*keyset)},
                with_oracle_point_support=len(among_high),
                support_and_center_rescued=sum(r["scores"]["oracle_support"]>threshold
                                               and r["scores"]["gt_center"]>threshold for r in fail),
                center_only_after_support_still_fails=sum(r["scores"]["gt_center"]>threshold
                             and r["scores"]["oracle_support"]<=threshold for r in among_high))


def pair_stats(rows):
    strict = [r for r in rows if r["separated"]]
    pairs = Counter()
    choices = Counter()
    stages = Counter()
    for r in strict:
        a,b = (v[0] for v in r["outcome"])
        for value,stage in r["outcome"]:
            choices[value] += 1
            if stage is not None:
                stages[stage] += 1
        if a==b=="own":
            pairs["both_own"] += 1
        elif a==b=="rival":
            pairs["both_swapped"] += 1
        elif {a,b}=={"own","rival"}:
            pairs["same_instance"] += 1
        else:
            pairs["unresolved"] += 1
    return dict(n=len(rows),geometrically_separated=len(strict),pair_outcomes=dict(pairs),
                directed_outcomes=dict(choices),rival_stages=dict(stages))


def run(workers):
    roster, inventory, qwen, preds = frozen_data()
    _, panels = verified_previous()
    rows, paired, hashes = {}, {}, {}
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        for p, group in roster.items():
            ground = truth(inventory,p)
            oracle, oh = oracle_rows(ORACLE,f"{p}.diagnosis.json")
            dims, dh = oracle_rows(SIZE,f"{p}.diagnosis.json")
            axes, ah = oracle_rows(AXIS,f"{p}.oracle.json")
            hashes[p] = dict(support=oh,dimensions=dh,axis=ah,gt=inventory["labels"][f"{p}-val"])
            lookup = {r["uid"]:r for r in group}
            siblings = observation_groups(group)
            jobs = ((r,qwen[k],preds[p][k],ground[k],
                     [ground[u] for u in siblings.get(k,[])],
                     oracle[k],dims[k],axes[k]) for k,r in lookup.items())
            rows[p] = list(pool.map(audit,jobs,chunksize=20))
            assert all(r["uids"][1] in siblings[r["uids"][0]] for r in panels[p]["pairs"])
            pair_jobs = (tuple([bank[uid] for uid in r["uids"]]
                               for bank in (lookup,qwen,preds[p],ground,oracle)) for r in panels[p]["pairs"])
            paired[p] = list(pool.map(audit_pair,pair_jobs,chunksize=4))
            base.write(RUN/f"{p}.attributions.json",rows[p])
            print(p,len(rows[p]),len(paired[p]),"audited",flush=True)
    combined = {**rows,"pooled":[r for group in rows.values() for r in group]}
    output = dict(d4=base.digest(REG),same_image_seal=base.digest(NATIVE/"candidates.seal.json"),
                  gt_oracle_inputs=hashes,code=base.digest(Path(__file__)),
                  rules=dict(d4_failure_iou=list(THRESHOLDS),min_points=MIN_POINTS,
                             high_support=CLEAR_SUPPORT,distinct_iou_max=MAX_SIBLING_IOU,
                             rival_iou_min=MIN_RIVAL_IOU,rival_margin=MIN_RIVAL_MARGIN),
                  breakdown={str(t):{p:statistics(v,t) for p,v in combined.items()} for t in THRESHOLDS},
                  same_image={p:pair_stats(v) for p,v in
                              {**paired,"pooled":[r for g in paired.values() for r in g]}.items()})
    base.write(HERE/"attribution_results.json",output)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=8)
    run(ap.parse_args().workers)
