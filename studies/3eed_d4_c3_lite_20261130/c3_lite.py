"""A shared preparation path for the frozen C3 search and two single-step alternatives."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_d4_c3_candidate_20261130"))
import c3_predict as frozen
from physical_entry import UngroundedEvidence, complete, prepare, select_reference

base = frozen.base
legacy = frozen.local
edges = frozen.edges
VARIANTS = ("C3","Lite-A","Lite-B")
MAX_STEP = legacy.STEPS[-1]


def visual_step(jacobian,residual,direction):
    """Minimize the linearized squared residual along a fixed unit direction."""
    change = jacobian @ direction
    denominator = float(change @ change)
    if denominator<=legacy.VALUE_EPS or not np.isfinite(denominator):
        return 0.
    numerator = -float(residual @ change)
    return float(np.clip(numerator/denominator,0.,MAX_STEP)) if np.isfinite(numerator) else 0.


def predict_set(frame,replies,variants):
    from trace_pairs import box_axes
    from unified import project

    base.tf.configure()
    scene,span = prepare(frame,replies,None)
    native = None if scene is None else scene.fallback[0]
    variants=tuple(variants)
    out=dict(boxes=dict.fromkeys(("D4",*variants),native),
             requested=dict.fromkeys(variants,0.),selected=dict.fromkeys(variants,0.),
             attempted=dict.fromkeys(variants,0),rollback=dict.fromkeys(variants,0),
             tested=False,n_rays=0)
    if scene is None or scene.window is None:
        return out
    evidence = UngroundedEvidence(frame,None)
    evidence.raw = scene.evidence.raw
    scene = replace(scene,evidence=evidence)
    regions = legacy.depth_regions(evidence,scene.spec,scene.size,scene.window,span,1)
    if not regions:
        return out
    region, = regions
    support = scene.evidence.g.rigid_xyz(region.points,scene.raw_from_model)
    rays = scene.rays[region.associated]
    original = select_reference(scene,region,support,rays)
    d4,_ = complete(original,scene,rays)
    out["boxes"] = dict.fromkeys(("D4",*variants),d4.tolist())
    k,_,dist,_ = scene.spec.validated()
    if np.any(dist) or not np.allclose(k[2],[0,0,1]):
        return out
    axes = box_axes(original.reference[6])
    camera = edges.projection(d4,axes,scene.transform)
    rectangle = edges.envelope(camera,k)
    if rectangle is None:
        return out
    roi = scene.window
    keep = np.r_[roi[:2],scene.size-roi[2:]]>legacy.EDGE_MARGIN
    if not keep.any():
        return out
    scale = np.tile(roi[2:]-roi[:2],2)
    residual = (rectangle-roi)/scale
    jacobian = edges.edge_jacobian(camera,scene.transform[:3,:3]@axes[:,:2],k)/scale[:,None]
    j,r = jacobian[keep],residual[keep]
    raw = -j.T @ r
    norm = np.linalg.norm(raw)
    if not np.isfinite(norm) or norm<=legacy.VALUE_EPS:
        return out
    direction = raw/norm
    delta = (axes[:,:2]@direction)[:2]
    baseline = float(np.square(r).mean())
    out.update(tested=True,n_rays=len(rays))
    cache = {}
    for arm in variants:
        if arm=="C3":
            steps = legacy.STEPS[1:]
        else:
            alpha = MAX_STEP if arm=="Lite-A" else visual_step(j,r,direction)
            steps = (alpha,) if alpha>0. else ()
            out["requested"][arm] = alpha
        best = baseline
        for alpha in steps:
            if alpha not in cache:
                ref = original.reference.copy()
                ref[:2] += alpha*delta
                proof = project(ref,support,rays,scene.transform,dict(ray_casts=0))
                fitted,audit = complete(proof,scene,rays)
                error = legacy.image_cost(fitted,axes,scene.transform,k,roi,keep)
                cache[alpha]=(fitted.tolist(),error,audit["rollback"])
            b,e,rolled_back=cache[alpha]
            out["attempted"][arm]+=1
            out["rollback"][arm]+=int(rolled_back)
            if e is not None and e<best-legacy.VALUE_EPS:
                best=e
                out["boxes"][arm]=b
                out["selected"][arm]=alpha
    return out


def predict_fixed(frame,replies):
    return dict(box=predict_set(frame,replies,("Lite-A",))["boxes"]["Lite-A"])


def predict_analytic(frame,replies):
    return dict(box=predict_set(frame,replies,("Lite-B",))["boxes"]["Lite-B"])


def predict_compact(frame,replies):
    return dict(box=predict_set(frame,replies,("C3",))["boxes"]["C3"])
