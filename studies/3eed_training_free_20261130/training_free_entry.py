"""Training-Free 3EED inference from frozen Qwen outputs and calibrated LiDAR."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

STUDIES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIES/n) for n in ("3eed_i_seed_ground_20261130","3eed_f_patch_evidence_20261130")]
from patch_geometry import Grid
from seed_ground import SeedEvidence
from tf_regions import Region, ranked_tree


@lru_cache(maxsize=1)
def configure():
    # These are the archived source and geometry path registrations. No verifier is loaded.
    from patch_study import common

    common.matched.lean_base.prev.width.parent.initialize_bank(False)


def prepare_auxiliary(processor, model, frames):
    """Get one ground-point answer and the native visual grid per distinct RGB."""
    from read_vision import one_batch

    jobs = {f["rgb_sha"]:f["rgb"] for f in frames}
    outputs = one_batch(processor,model,list(jobs.items()))
    return {meta["image_sha"]:(Grid(features,meta),meta) for features,meta in outputs}


@dataclass(frozen=True)
class Scene:
    spec: object
    size: np.ndarray
    transform: np.ndarray
    raw_from_model: np.ndarray
    eye: np.ndarray
    prior: np.ndarray
    upright: np.ndarray
    yaw: float
    evidence: SeedEvidence
    route: str
    window: np.ndarray | None
    uv: np.ndarray
    rays: np.ndarray
    regions: list

    @property
    def fallback(self):
        return [self.upright.tolist()] if self.upright is not None else [None]


def depth_regions(evidence, spec, size, window, span, maximum):
    import binding

    uv,rays = evidence.raw_data(spec,size)
    indices = np.flatnonzero(evidence.g.inside(uv,window))
    if len(indices)<5:
        return []
    ground = evidence.ground_scene(spec,size)
    xyz = evidence.g.rigid_xyz(rays[indices],evidence.raw["transform"])
    fg = evidence.foreground(xyz,ground,.20)
    out = []
    with patch.object(binding,"MIN_SUPPORT",5):
        for selected,_ in binding.depth_windows(rays[indices[fg],2],.8*span):
            ids = indices[fg][selected]
            out.append(Region(xyz[fg][selected],ids,float(len(ids))))
            if len(out)==maximum:
                break
    return out


def prepare(frame, replies, grid, *, maximum=1):
    from cray_simple import MIN_RETURNS, geometry as g
    from geometry import cook_rotation
    from live_2d import visible_rectangle

    if replies is None or replies["3d"]["value"] is None:
        return None
    raw = np.asarray(replies["3d"]["value"],dtype=float)
    spec,size,transform = g.camera(frame)
    model_camera = g.model_to_camera_matrix(spec)
    inverse_camera = np.linalg.inv(model_camera)
    raw_from_model = np.linalg.inv(transform)@model_camera
    upright,rotation = g.to_sensor(raw,transform)
    axis = int(abs(rotation[2]).argmax())
    prior = np.r_[np.sort(np.delete(raw[3:6],axis))[::-1],raw[3+axis]]
    yaw = float(upright[6])
    if frame["target"]=="waymo":
        yaw += np.deg2rad(g.WAYMO_ANGLES[frame["suffix"]])
    pixels = replies["2d"]["value"]
    window = None if pixels is None else visible_rectangle(np.asarray(pixels)*np.tile(size,2)/1000.,size)
    evidence = SeedEvidence(frame,grid)
    uv,rays = np.empty((0,2)),np.empty((0,3))
    regions = []
    route = "qwen_fallback"
    if window is not None:
        uv,rays = evidence.raw_data(spec,size)
        inside = g.inside(uv,window)
        central = g.inside(uv,window,.5)
        if central.sum()>=MIN_RETURNS:
            ground = evidence.ground_scene(spec,size)
            foreground = evidence.foreground(ground.sample,ground,.20)
            model_returns = g.rigid_xyz(rays,inverse_camera)
            regions = ranked_tree(ground.sample,np.concatenate((model_returns,model_returns[central])),inside,
                                  foreground,maximum=maximum)
        if regions:
            route = "hierarchy"
        else:
            span = abs(cook_rotation(raw)[2])@raw[3:6]
            regions = depth_regions(evidence,spec,size,window,span,maximum)
            if regions:
                route = "depth_recovery"
    return Scene(spec,size,transform,raw_from_model,inverse_camera[:3,3],prior,upright,yaw,evidence,
                 route,window,uv,rays,regions)


def fit_region(scene, region):
    """Use the same assigned rays for both poses and validate each size projection."""
    from cray_simple import pose_box
    from extent_attention_entry import first_hits_match
    from extent_core import box_key,pca_heading
    from live_2d import live
    from trace_pairs import clipped_residual
    from unified import project

    ground = scene.evidence.ground
    g = scene.evidence.g
    support = g.rigid_xyz(region.points,scene.raw_from_model)
    inside = g.inside(scene.uv[region.associated],scene.window)
    rays = scene.rays[region.associated[inside]]
    yaw = pca_heading(region.points,np.full(3,np.nan),scene.upright[3:6])
    frame = scene.evidence.frame
    diagnostics = dict(projectable=0,contracted=0,rollbacks=0,protected_rays=0,local_anchors=0)
    boxes, costs = [], []
    seen = set()
    cap = max(.1,.5*min(scene.prior[:2]))
    for angle in (scene.yaw,yaw):
        native = pose_box(region.points,None,scene.upright[3:6],angle,scene.eye)
        heights,local = ground.at(native[:2])
        diagnostics["local_anchors"] += int(local[0])
        if np.isfinite(heights[0]):
            native[2] = min(region.points[:,2].min(),heights[0])+native[5]/2.
        reference = g.sensor_frame_box(native,frame["target"],frame["suffix"])
        key = box_key(reference)
        if key in seen:
            continue
        seen.add(key)
        proof = project(reference,support,rays,scene.transform,dict(ray_casts=0))
        fitted = reference
        if proof.interval is not None:
            diagnostics["projectable"] += 1
            candidate = proof.project(scene.prior)
            if abs(candidate-reference).max()>1e-8 and np.all(candidate[3:6]>1e-6):
                measured = live.first_depth(candidate,rays,scene.transform)
                if first_hits_match(proof.depth,measured):
                    fitted = candidate
                    diagnostics["contracted"] += 1
                    diagnostics["protected_rays"] += len(rays)
                else:
                    diagnostics["rollbacks"] += 1
        # A successful contraction has the same depths on these rays by construction.
        cost = float(clipped_residual(proof.depth,rays[:,2],cap).mean()) if len(rays) else 1.0
        boxes.append((reference.tolist(),fitted.tolist()))
        costs.append(cost)
    # The first candidate is Qwen and stable argmin breaks ties in its favour.
    selected = int(np.argmin(costs))
    return dict(box=boxes[selected][1],reference=boxes[selected][0],candidates=len(boxes),
                choices=boxes,selected=selected,costs=costs,rays=len(rays),**diagnostics)


def appearance_choice(scene):
    grid = scene.evidence.grid
    window = scene.window / np.tile(scene.size,2)
    centers = grid.centers
    mask = ((centers>=window[:2]) & (centers<=window[2:])).all(1)
    if not mask.any():
        return 0
    roi = grid.features[mask].mean(0)
    norm = np.linalg.norm(roi)
    scores = []
    for region in scene.regions:
        p = np.unique(grid.indices(scene.uv[region.associated]))
        v = grid.features[p].mean(0)
        den = norm*np.linalg.norm(v)
        cosine = float(np.clip(roi@v/den,-1.,1.)) if den>1e-8 else 0.
        scores.append(region.score*(1.+cosine)/2.)
    return int(np.argmax(scores))


def predict(frame,replies,*,auxiliary):
    """Fold only the winning region into at most two final box hypotheses."""
    configure()
    grid = auxiliary[0]  # The auxiliary callback pairs a Grid and its documentable metadata.
    scene = prepare(frame,replies,grid)
    if scene is None or not scene.regions:
        value = [None] if scene is None else scene.fallback
        return dict(box=value[0],candidate_count=int(value[0] is not None),selected=0,
                    readout="missing_3d" if scene is None else scene.route,extent_corrected=False)
    result = fit_region(scene,scene.regions[0])
    return dict(box=result["box"],candidate_count=result["candidates"],selected=result["selected"],
                readout=scene.route,extent_corrected=result["box"]!=result["reference"])
