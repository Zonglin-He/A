"""Build all Lean Shared Extent candidates through one physical rule."""
from math import pi

import numpy as np

from binding import depth_windows
from cray_simple import geometry as g, pose_box
from extent_attention_entry import first_hits_match
from extent_core import box_key
from geometry import cook_rotation
from live_2d import live, visible_rectangle
from unified import project

CAP = 18


def depth_support(frame, spec, size, window, width):
    uv, cloud = g.raw_returns(frame, spec, size)
    ids, cells = g.z_buffer(uv, cloud, np.arange(len(uv)))
    parts = g.reserve(cells)
    in_window = g.inside(uv[ids], window)
    fit, select, audit = (cloud[ids[in_window & (parts == p)]] for p in range(3))
    if len(fit) < 8:
        return
    scene, _ = g.fit_sample(frame, spec, size)
    ground = g.regions.terrain(scene) if len(scene) >= 12 else np.full(3, np.nan)
    if not np.isfinite(ground).all():
        return
    xyz = g.rigid_xyz(fit, np.linalg.inv(g.model_to_camera_matrix(spec)))
    fg = xyz[:, 2] - xyz[:, :2] @ ground[:2] - ground[2] > .20
    for ids, start in depth_windows(fit[fg, 2], width):
        inside = lambda rays: rays[(rays[:, 2] >= start) & (rays[:, 2] <= start + width)]
        yield xyz[fg][ids], ground, inside(select), inside(audit)


def hypotheses(reference, support, selection, audit, prior, transform, stats):
    yield reference
    if not len(selection):
        return
    interval = project(reference, support, selection, transform, stats)
    if interval.interval is None:
        return
    stats["intervals"] += 1
    alternatives = (interval.project(prior), interval.project(np.zeros(3)))
    changed = set()
    before = live.first_depth(reference, audit, transform) if len(audit) else None
    for box in alternatives:
        key = box_key(box)
        if np.array_equal(box, reference) or key in changed or np.any(box[3:6] <= 1.e-6):
            continue
        changed.add(key)
        stats["ray_casts"] += 1
        stats["selection_checks"] += 1
        if not first_hits_match(interval.depth, live.first_depth(box, selection, transform)):
            stats["rollbacks"] += 1
            continue
        stats["selection_rays_passed"] += len(selection)
        if before is not None:
            after = live.first_depth(box, audit, transform)
            hit_before, hit_after = before > 0, after > 0
            changed_hits = (hit_before != hit_after) | (hit_before & hit_after & (abs(before-after) > 1.e-8))
            stats["audit_rays"] += len(audit)
            stats["audit_changes"] += int(changed_hits.sum())
            stats["audit_pairs"] += 1
        yield box


def pool(frame, replies, *, audit=False):
    stats = dict(supports=0, references=0, intervals=0, ray_casts=0, selection_checks=0,
                 rollbacks=0, selection_rays_passed=0, audit_rays=0, audit_changes=0, audit_pairs=0)
    raw, pixels = (replies[k]["value"] for k in ("3d", "2d"))
    if raw is None:
        return [None], None, {"readout": "missing_3d"}, stats
    raw = np.asarray(raw, float)
    spec, size, transform = g.camera(frame)
    upright, rotation = g.to_sensor(raw, transform)
    window = None if pixels is None else np.asarray(pixels) * np.tile(size, 2) / 1000.
    rectangle = None if window is None else visible_rectangle(window, size)
    width = abs(cook_rotation(raw)[2]) @ raw[3:6]
    regions = [] if rectangle is None else list(depth_support(frame, spec, size, window, width))
    if not regions:
        return [upright.tolist()], None, {"readout": "qwen_fallback"}, stats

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
        for direction in (local_yaw, local_yaw + pi/2):
            model_box = pose_box(points, ground, upright[3:6], direction, eye)
            ref = g.sensor_frame_box(model_box, frame["target"], frame["suffix"])
            stats["references"] += 1
            for box in hypotheses(ref, support, selection, held[:0] if not audit else held, prior, transform, stats):
                boxes.setdefault(box_key(box), box.tolist())
    K, _, distortion, _ = spec.validated()
    case = dict(transform=transform, measured=np.concatenate(clouds), selection=np.unique(np.concatenate(rays), axis=0),
                prior=prior, yaw=yaw, window=rectangle, first_window=True, K=K, dist=distortion, size=size)
    assert 1 <= len(boxes) <= CAP
    return list(boxes.values()), case, {"readout": "physical"}, stats
