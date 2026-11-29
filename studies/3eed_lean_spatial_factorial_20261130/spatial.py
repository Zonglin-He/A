"""Change the physical regions or the second heading while reusing Lean's projection."""
from math import pi

import numpy as np

ARMS = {
    "A": ("depth", "quarter"),
    "B": ("hierarchy", "quarter"),
    "C": ("depth", "pca"),
    "D": ("hierarchy", "pca"),
}


def hierarchical_support(frame, spec, size, window, *, audit):
    from cray_simple import MIN_RETURNS, geometry as g
    from hierarchy import ranked_tree

    uv, returns = g.raw_returns(frame, spec, size)
    ids, cells = g.z_buffer(uv, returns, np.arange(len(uv)))
    parts = g.reserve(cells)
    fit = parts == 0
    inside = g.inside(uv[ids], window)
    central = fit & g.inside(uv[ids], window, .5)
    if np.count_nonzero(central) < MIN_RETURNS:
        return
    sample, split_audit = g.fit_sample(frame, spec, size)
    assert not split_audit["retained_withheld_raw"]
    if len(sample) < 12:
        return
    ground = g.regions.terrain(sample)
    if not np.isfinite(ground).all():
        return

    selection = returns[ids[inside & (parts == 1)]]
    held = returns[ids[inside & (parts == 2)]] if audit else returns[:0]
    camera_to_model = np.linalg.inv(g.model_to_camera_matrix(spec))
    fit_returns = g.rigid_xyz(returns[ids[np.r_[np.flatnonzero(fit), np.flatnonzero(central)]]], camera_to_model)
    held_returns = g.rigid_xyz(np.concatenate((selection, held)), camera_to_model)
    regions = ranked_tree(sample, ground, None, fit_returns, inside[fit], held_returns)
    for r in regions:
        mask = r.selection
        yield r.points, r.ground, selection[mask[:len(selection)]], held[mask[len(selection):]]


def pool(frame, replies, arm, *, audit=False):
    import lean
    from extent_core import pca_heading
    from param_calibration import support as depth_support

    stats = dict(supports=0, references=0, intervals=0, ray_casts=0, selection_checks=0,
                 rollbacks=0, selection_rays_passed=0, audit_rays=0, audit_changes=0, audit_pairs=0)
    if replies is None:
        return [None], None, "missing_input", stats
    raw, pixels = (replies[k]["value"] for k in ("3d", "2d"))
    if raw is None:
        return [None], None, "missing_3d", stats
    raw = np.asarray(raw, float)
    g = lean.g
    spec, size, transform = g.camera(frame)
    upright, rotation = g.to_sensor(raw, transform)
    window = None if pixels is None else np.asarray(pixels) * np.tile(size, 2) / 1000.
    rectangle = None if window is None else lean.visible_rectangle(window, size)
    binding, second_heading = ARMS[arm]
    regions = []
    if rectangle is not None:
        if binding == "depth":
            width = abs(lean.cook_rotation(raw)[2]) @ raw[3:6]
            regions = list(depth_support(frame, spec, size, window, width, minimum=5, ground_cut=.20))
        else:
            regions = list(hierarchical_support(frame, spec, size, window, audit=audit))
    if not regions:
        return [upright.tolist()], None, "qwen_fallback", stats

    stats["supports"] = len(regions)
    camera = g.model_to_camera_matrix(spec)
    eye = np.linalg.inv(camera)[:3, 3]
    raw_from_model = np.linalg.inv(transform) @ camera
    vertical = int(np.argmax(abs(rotation[2])))
    prior = np.r_[np.sort(np.delete(raw[3:6], vertical))[::-1], raw[3+vertical]]
    yaw = float(upright[6])
    local_yaw = yaw + (np.deg2rad(g.WAYMO_ANGLES[frame["suffix"]]) if frame["target"] == "waymo" else 0.)
    boxes, clouds, rays = {}, [], []
    for points, ground, selection, held in regions:
        support = g.rigid_xyz(points, raw_from_model)
        clouds.append(support)
        rays.append(selection)
        second = pca_heading(points, ground, upright[3:6]) if second_heading == "pca" else local_yaw + pi/2
        for direction in (local_yaw, second):
            model_box = lean.pose_box(points, ground, upright[3:6], direction, eye)
            ref = g.sensor_frame_box(model_box, frame["target"], frame["suffix"])
            stats["references"] += 1
            for box in lean.hypotheses(ref, support, selection, held if audit else held[:0], prior, transform, stats):
                boxes.setdefault(lean.box_key(box), box.tolist())
    K, _, distortion, _ = spec.validated()
    case = dict(transform=transform, measured=np.concatenate(clouds), selection=np.unique(np.concatenate(rays), axis=0),
                prior=prior, yaw=yaw, window=rectangle, first_window=True, K=K, dist=distortion, size=size)
    assert 1 <= len(boxes) <= lean.CAP and stats["references"] <= 6
    return list(boxes.values()), case, "physical", stats
