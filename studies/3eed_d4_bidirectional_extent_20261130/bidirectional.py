"""Experimental one-sweep bidirectional completion of the frozen Lite-B output."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_c3_lite_20261130"))
import c3_lite as lite
from category_priors import category

EPS = 1e-8
PARALLEL = 1e-12
MIN_DIMENSION = 1e-6
CLASS_TRIGGER = .8
ARMS = ("Lite-B", "Extent-A", "Extent-B")


def expansion_limit(half, origin, directions, depth, axis, mode):
    """Infimum size at which a proxy ray can acquire a new or earlier entry."""
    rest = [j for j in range(3) if j != axis]
    v = directions[:, rest]
    parallel = np.abs(v) < PARALLEL
    low = np.divide(-half[rest]-origin[rest], v, out=np.zeros_like(v), where=~parallel)
    high = np.divide(half[rest]-origin[rest], v, out=np.zeros_like(v), where=~parallel)
    enter = np.maximum(0., np.where(parallel,-np.inf,np.minimum(low,high)).max(1))
    leave = np.where(parallel,np.inf,np.maximum(low,high)).min(1)
    possible = ~(parallel & (np.abs(origin[rest]) > half[rest])).any(1)

    slope = directions[:, axis].copy()
    slope[np.abs(slope) < PARALLEL] = 0.
    offset = origin[axis]
    if mode:
        # q(t) is distance towards the movable face from the fixed face.
        slope *= mode
        offset = mode*offset + half[axis]
        root = np.divide(-offset, slope, out=np.zeros_like(slope), where=slope!=0)
        enter = np.where(slope>0.,np.maximum(enter,root),enter)
        leave = np.where(slope<0.,np.minimum(leave,root),leave)
        possible &= (slope!=0) | (offset>=0.)

    hit = depth > 0.
    leave = np.minimum(leave,np.where(hit,depth,np.inf))
    possible &= (leave>=enter) & (leave>0.) & (~hit | (enter < depth))
    if not possible.any():
        return np.inf
    slope = slope[possible]
    ends = tuple(offset + np.multiply(slope,t[possible],out=np.zeros_like(slope),where=slope!=0)
                 for t in (enter,leave))
    lo, hi = np.minimum(*ends),np.maximum(*ends)
    required = np.maximum(lo,0.) if mode else 2*np.maximum(np.maximum(lo,-hi),0.)
    return float(required.min())


def shrink_limit(half, points, axis, mode):
    low, high = points[:,axis].min(), points[:,axis].max()
    if mode > 0:
        return half[axis]+high
    if mode < 0:
        return half[axis]-low
    return 2*max(-low,high)


def move_axis(box, axes, axis, mode, size):
    proposal = box.copy()
    proposal[:3] += axes[:,axis] * (mode*(size-box[axis+3])/2)
    proposal[axis+3] = size
    return proposal


def image_state(box, axes, scene, k, keep, scale, axis=None, mode=0.):
    from geometry import SIGNS

    corners = lite.edges.projection(box,axes,scene.transform)
    rectangle = lite.edges.envelope(corners,k)
    if rectangle is None:
        return None,None
    residual = ((rectangle-scene.window)/scale)[keep]
    if axis is None:
        return residual,None
    derivatives = (SIGNS[:,axis]+mode/2)[:,None]*(scene.transform[:3,:3]@axes[:,axis])[None,:]
    derivative = derivatives@k.T
    hom = corners@k.T
    pixels = hom[:,:2]/hom[:,2:3]
    jacobian = (derivative[:,:2]-pixels*derivative[:,2:3])/hom[:,2:3]
    values = np.array([jacobian[np.isclose(pixels[:,edge%2],bound,atol=EPS,rtol=0),edge%2].mean()
                       for edge,bound in enumerate(rectangle)])
    return residual,(values/scale)[keep]


def change_extent(name, initial, axes, modes, scene, rays, depth, witnesses, directions, eye, target):
    from extent_attention_entry import first_hits_match
    from trace_pairs import first_depth

    box = initial.copy()
    info = dict(attempts=0, physical_reject=0, image_reject=0,
                expand_room=[False]*3, unbounded=[False]*3,
                target_expand=[False]*3, target_shrink=[False]*3,
                max_hit_delta=0., support_fraction=None, image_delta=None)
    k,_,dist,_ = scene.spec.validated()
    keep = np.r_[scene.window[:2],scene.size-scene.window[2:]]>lite.legacy.EDGE_MARGIN
    image_available = keep.any() and not np.any(dist) and np.allclose(k[2],[0,0,1])
    scale = np.tile(scene.window[2:]-scene.window[:2],2)
    for axis, mode in enumerate(modes):
        half = box[3:6]/2
        origin = (eye-box[:3])@axes
        if name == "Extent-A":
            if target is None or not mode or origin[axis]*mode > half[axis]+EPS:
                continue
            desired = target[axis]
            if box[axis+3] >= CLASS_TRIGGER * desired:
                continue
        else:
            if not image_available:
                break
            residual,jac = image_state(box,axes,scene,k,keep,scale,axis,mode)
            if jac is None or not np.isfinite(jac).all() or jac@jac<=lite.legacy.VALUE_EPS:
                continue
            desired = box[axis+3] - (residual@jac)/(jac@jac)
        current = box[axis+3]
        if not np.isfinite(desired):
            continue
        info["target_expand"][axis] = bool(desired>current+EPS)
        info["target_shrink"][axis] = bool(desired<current-EPS)
        lower = min(current,max(MIN_DIMENSION,shrink_limit(half,(witnesses-box[:3])@axes,axis,mode)+EPS))
        upper = expansion_limit(half,origin,directions,depth,axis,mode)
        # A miss at the boundary can turn into a tangent hit. Stay inside the open endpoint.
        upper = max(current,upper-EPS)
        info["expand_room"][axis] = bool(upper>current+EPS)
        info["unbounded"][axis] = bool(np.isinf(upper))
        size = float(np.clip(desired,lower,upper))
        if abs(size-current)<=EPS:
            continue
        proposal = move_axis(box,axes,axis,mode,size)
        info["attempts"] += 1
        if (np.abs((eye-proposal[:3])@axes)<=proposal[3:6]/2+EPS).all():
            info["physical_reject"] += 1
            continue
        entry = first_depth(proposal,rays,scene.transform)
        if not first_hits_match(depth,entry) or not (
                np.abs((witnesses-proposal[:3])@axes)<=proposal[3:6]/2+EPS).all():
            info["physical_reject"] += 1
            continue
        if name == "Extent-B":
            new,_ = image_state(proposal,axes,scene,k,keep,scale)
            if new is None or np.mean(new**2)>=np.mean(residual**2)-lite.legacy.VALUE_EPS:
                info["image_reject"] += 1
                continue
        box = proposal
        info["max_hit_delta"] = float(abs(entry[depth>0]-depth[depth>0]).max(initial=0.))
    if image_available:
        before,_ = image_state(initial,axes,scene,k,keep,scale)
        after,_ = image_state(box,axes,scene,k,keep,scale)
        if before is not None and after is not None:
            info["image_delta"] = float(np.mean(after**2)-np.mean(before**2))
    info["axis_delta_m"] = (box[3:6]-initial[3:6]).tolist()
    return box,info


def predict(frame, replies, priors):
    from extent_attention_entry import first_hits_match
    from live_2d import live
    from trace_pairs import box_axes, first_depth

    completed = []
    original_complete = lite.complete

    def capture(proof,scene,rays):
        result = original_complete(proof,scene,rays)
        completed.append((proof,scene,rays))
        return result

    with patch.object(lite,"complete",capture):
        prediction = lite.predict_set(frame,replies,("Lite-B",))
    raw = prediction["boxes"]["Lite-B"]
    output = dict(boxes=dict.fromkeys(ARMS,raw), eligible=False, details={},
                  base_support=None, support_rays=0, baseline_hits=0)
    if not completed:
        return output

    index = int(prediction["selected"]["Lite-B"] > 0.)
    proof,scene,rays = completed[index]
    box = np.asarray(raw)
    axes = box_axes(box[6])
    inv = np.linalg.inv(scene.transform)
    points = rays@inv[:3,:3].T+inv[:3,3]

    def coverage(b):
        return float((np.abs((points-b[:3])@axes)<=b[3:6]/2+EPS).all(1).mean())

    output["base_support"] = coverage(box)
    output["support_rays"] = len(rays)
    output["baseline_hits"] = int((proof.depth>0.).sum())
    if proof.interval is None:
        return output
    _,measured,entries = live.protected_points(proof.reference,points,rays,proof.depth,scene.transform)
    witnesses = np.r_[measured,entries]@axes.T+proof.reference[:3]
    assert first_hits_match(proof.depth,first_depth(box,rays,scene.transform))
    if not (np.abs((witnesses-box[:3])@axes)<=box[3:6]/2+EPS).all():
        return output
    peer = category(replies)
    output.update(eligible=True, category=peer, reference_size=proof.reference[3:6].tolist())
    prior = None if peer is None else priors[peer]
    directions = (rays/rays[:,2:3])@inv[:3,:3].T@axes
    for arm in ARMS[1:]:
        proposal,details = change_extent(arm,box,axes,proof.interval.mode,scene,rays,proof.depth,
                                         witnesses,directions,inv[:3,3],prior)
        details["support_fraction"] = coverage(proposal)
        if any(abs(d)>EPS for d in details["axis_delta_m"]):
            end = first_depth(proposal,rays,scene.transform)
            assert first_hits_match(proof.depth,end)
            details["max_hit_delta"] = float(abs(end[proof.depth>0]-proof.depth[proof.depth>0]).max(initial=0.))
        output["boxes"][arm] = proposal.tolist()
        output["details"][arm] = details
    return output
