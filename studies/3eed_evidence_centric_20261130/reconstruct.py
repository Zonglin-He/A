"""Matched intervention on dimensional priors and reference-free boundary fitting."""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_d4_c3_lite_20261130"))
import c3_lite as lite

base = lite.base
FACTORS = (0.75, 1.0, 1.25)
METHODS = ("Lite-B", "Reference-fixed", "Evidence")
TRIM = .05


def arm(method,factor):
    return f"{method}@{factor:g}"


ARMS = tuple(arm(m,f) for m in METHODS for f in FACTORS)


def scaled(replies,factor):
    if factor==1 or replies is None or replies["3d"]["value"] is None:
        return replies
    v = np.asarray(replies["3d"]["value"],float).copy()
    v[3:6] *= factor
    return replies|{"3d":replies["3d"]|{"value":v.tolist()}}


def traced(frame,replies):
    reference = []
    regions = []
    complete = lite.complete
    depth_regions = lite.legacy.depth_regions

    def capture_reference(proof,scene,rays):
        box,audit = complete(proof,scene,rays)
        reference.append((proof,scene,rays,box))
        return box,audit

    def capture_regions(*args):
        selected = depth_regions(*args)
        regions.extend(selected)
        return selected

    with patch.object(lite,"complete",capture_reference), patch.object(lite.legacy,"depth_regions",capture_regions):
        result = lite.predict_set(frame,replies,("Lite-B",))
    return result, reference[0] if reference else None, regions[0] if regions else None


def boundary_box(bounds,prior,eye,axes,yaw):
    lo,hi = bounds
    span = hi-lo
    mode = np.r_[(eye[:2]<lo[:2]).astype(float)-(eye[:2]>hi[:2]),1.]
    dimensions = np.maximum(prior,span)
    center_local = (lo+hi)/2 + mode*(dimensions-span)/2
    return np.r_[axes@center_local,dimensions,yaw]


def scaled_fallback(box,factor):
    if box is None or factor==1.:
        return box
    out = np.asarray(box,float).copy()
    out[3:6] *= factor
    return out.tolist()


def reconstruct(frame,replies):
    from trace_pairs import box_axes, clipped_residual, first_depth
    from unified import project

    outputs = {f:traced(frame,scaled(replies,f)) for f in FACTORS}
    baseline, trace, region = outputs[1.]
    boxes = {arm("Lite-B",f):out[0]["boxes"]["Lite-B"] for f,out in outputs.items()}
    available = region is not None
    support = {}
    for factor,(_,_,current) in outputs.items():
        if region is None and current is None:
            intersection = None
        elif region is None or current is None:
            intersection = 0.
        else:
            intersection = len(np.intersect1d(region.associated,current.associated,assume_unique=True))
            intersection /= len(region.associated)+len(current.associated)-intersection
        support[str(factor)] = dict(jaccard=intersection,count=0 if current is None else len(current.associated))
    info = dict(boxes=boxes, reference_d4=baseline["boxes"]["D4"], support=support,
                supported=available, coverage={}, ray_loss={}, evidence_span=None, active_floors={},
                beyond_reference={})
    if not available:
        for m in METHODS[1:]:
            for f in FACTORS:
                boxes[arm(m,f)] = scaled_fallback(baseline["boxes"]["Lite-B"],f)
        return info

    proof,scene,rays,original_d4 = trace
    ref = proof.reference
    yaw = ref[6]
    axes = box_axes(yaw)
    inverse = np.linalg.inv(scene.transform)
    eye = inverse[:3,3]
    support_xyz = scene.evidence.g.rigid_xyz(region.points,scene.raw_from_model)
    measured = support_xyz@axes
    robust_bounds = np.quantile(measured,[TRIM,1.-TRIM],axis=0)
    full_bounds = np.stack((measured.min(0),measured.max(0)))
    span = robust_bounds[1]-robust_bounds[0]
    info["evidence_span"] = span.tolist()
    reference_anchor = np.r_[(eye@axes)[:2]<full_bounds[0,:2],True].astype(float)
    reference_anchor[:2] -= ((eye@axes)[:2]>full_bounds[1,:2]).astype(float)
    cap = max(.1,.5*min(scene.prior[:2]))

    for factor in FACTORS:
        d = scene.prior*factor
        if factor==1.:
            reference_box = original_d4
        else:
            dimensions = ref[3:6]*factor
            rebuilt = ref.copy()
            rebuilt[:3] += axes@(reference_anchor*(dimensions-ref[3:6])/2)
            rebuilt[3:6] = dimensions
            interval = project(rebuilt,support_xyz,rays,scene.transform,dict(ray_casts=0))
            reference_box,_ = lite.complete(interval,replace(scene,prior=d),rays)
        evidence_box = boundary_box(robust_bounds,d,eye@axes,axes,yaw)
        boxes[arm("Reference-fixed",factor)] = reference_box.tolist()
        boxes[arm("Evidence",factor)] = evidence_box.tolist()
        info["active_floors"][str(factor)] = (span>d+1e-8).tolist()
        info["beyond_reference"][str(factor)] = (evidence_box[3:6]>ref[3:6]*factor+1e-8).tolist()
        assert (evidence_box[3:6]+1e-8>=span).all()
    for k,v in boxes.items():
        box = np.asarray(v)
        local = (support_xyz-box[:3])@box_axes(box[6])
        info["coverage"][k] = float((np.abs(local)<=box[3:6]/2+1e-8).all(1).mean())
        depth = first_depth(box,rays,scene.transform)
        info["ray_loss"][k] = float(clipped_residual(depth,rays[:,2],cap).mean())
    return info
