"""Measure shape ratios and separate true-scale and visible-span diagnostics."""
from pathlib import Path
import sys

import numpy as np

from panels import RUN, PLATFORMS, install_scoring_geometry, read_inputs, targets
from reconstruct import HERE, base

sys.path.append(str(HERE.parent/"3eed_qwen_cross_dataset_size_bias_20261130"))
import size_bias

AXES = ("length","width","height")
PAIRS = ((0,2),(1,2),(0,1))
RATIO_NAMES = ("length_over_height","width_over_height","length_over_width")


def size_iou(ratios):
    intersect = np.minimum(ratios,1.).prod(1)
    return intersect/(1.+ratios.prod(1)-intersect)


def diagnose(rows):
    valid = [r for r in rows if r["ratios"] is not None]
    result = dict(n=len(rows),valid=len(valid),recordings=len({r["recording"] for r in valid}))
    if not valid:
        return result
    d = np.asarray([r["ratios"][:3] for r in valid])
    ratio = np.stack([d[:,i]/d[:,j] for i,j in PAIRS],axis=1)
    result.update(spans={},ratios={},true_axis={})
    for names,err,dest in ((AXES,d,"spans"),(RATIO_NAMES,ratio,"ratios")):
        for j,key in enumerate(names):
            values = err[:,j]
            result[dest][key] = dict(
                median_signed_pct=100*float(np.median(values-1.)),
                median_absolute_log_pct=100*float(np.median(abs(np.log(values)))),
                within10_pct=100*float(np.mean((values>=.9)&(values<=1.1))))
    result["shape_centered_log_mae_pct"]=100*float(np.mean(abs(np.log(d)-np.log(d).mean(1,keepdims=True))))
    result["absolute_log_mae_pct"]=100*float(np.mean(abs(np.log(d))))
    result["native_size_only_miou"]=100*float(size_iou(d).mean())
    for j,a in enumerate(AXES):
        keep = [k for k in range(3) if k!=j]
        fitted = d/d[:,j:j+1]
        original = np.mean(abs(d[:,keep]-1),axis=1)
        adjusted = np.mean(abs(fitted[:,keep]-1),axis=1)
        result["true_axis"][a] = dict(
            heldout=list(AXES[k] for k in keep),
            before_median_heldout_abs_pct=100*float(np.median(original)),
            after_median_heldout_abs_pct=100*float(np.median(adjusted)),
            before_axis_median_abs_pct=(100*np.median(abs(d[:,keep]-1),axis=0)).tolist(),
            after_axis_median_abs_pct=(100*np.median(abs(fitted[:,keep]-1),axis=0)).tolist(),
            improved_queries=int((adjusted<original-1e-12).sum()),
            worsened_queries=int((adjusted>original+1e-12).sum()),
            size_only_miou=100*float(size_iou(fitted).mean()))
    return result


def lidar_scale(p,rows,labels):
    """Smallest uniform scale that covers all three robust visible spans."""
    current = {r["uid"]:r for r in rows}
    pairs = []
    for box in base.read(RUN/f"{p}.json"):
        q = current[box["uid"]]
        if box["evidence_span"] is None or q["ratios"] is None:
            continue
        relative = np.asarray(q["ratios"][:3],float)
        dims = np.asarray(labels[q["uid"]]["dims"],float)
        dims[:2] = sorted(dims[:2],reverse=True)
        floor = np.asarray(box["evidence_span"])/(dims*relative)
        scale = max(floor)
        if scale>0 and np.isfinite(scale):
            pairs.append((relative,relative*scale,scale))
    return pairs


def lidar_summary(pairs):
    raw,fit,scale = (np.asarray(x) for x in zip(*pairs,strict=True))
    return dict(n=len(fit),median_factor=float(np.median(scale)),
                native_size_only_miou=100*float(size_iou(raw).mean()),
                lidar_size_only_miou=100*float(size_iou(fit).mean()),
                native_median_abs_pct=(100*np.median(abs(raw-1),axis=0)).tolist(),
                lidar_median_abs_pct=(100*np.median(abs(fit-1),axis=0)).tolist())


def run():
    install_scoring_geometry()
    source,pins=size_bias.audits_3eed()
    panels={p:source[f"3EED {p}"] for p in PLATFORMS}
    panels["3EED"]=[r for p in PLATFORMS for r in panels[p]]
    mono,mono_pin=size_bias.audits_mono()
    panels["mono-test"],panels["mono-train"]=mono.values()
    panels["Mono3DRefer"]=panels["mono-test"]+panels["mono-train"]
    panels["kitti"],kitti_pin=size_bias.audit_kitti()
    panels["talk-rgb"],talk_pin=size_bias.audit_talk()
    inputs,_=read_inputs()
    result=dict(code=base.digest(Path(__file__)),scope="Shape statistics and GT-conditioned oracle are offline",
                source_pins=dict(three_eed=pins,mono=mono_pin,kitti=kitti_pin,talk=talk_pin),
                panels={},visible_scale={})
    for p,cases in panels.items():
        categories=sorted({r["category"] for r in cases})
        result["panels"][p]=dict(
            all=diagnose(cases),
            matched_2d=diagnose([r for r in cases if r["match_2d"] is not None and r["match_2d"]>=.5]),
            by_category={c:diagnose([r for r in cases if r["category"]==c]) for c in categories})
    visible={}
    for p,items in inputs.items():
        seal=base.read(RUN/f"{p}.seal.json")
        assert not seal["labels_read"] and seal["predictions"]==base.digest(RUN/f"{p}.json")
        visible[p]=lidar_scale(p,panels[p],targets(p,items))
    visible["3EED"]=[v for p in PLATFORMS for v in visible[p]]
    visible["Mono3DRefer"]=visible["mono-test"]+visible["mono-train"]
    result["visible_scale"]={k:lidar_summary(v) for k,v in visible.items() if v}
    base.write(HERE/"knowledge-results.json",result)
    for p in ("3EED","Mono3DRefer","kitti","talk-rgb"):
        v=result["panels"][p]["all"]
        print(p,v["valid"],v["true_axis"]["height"],flush=True)


if __name__=="__main__":
    run()
