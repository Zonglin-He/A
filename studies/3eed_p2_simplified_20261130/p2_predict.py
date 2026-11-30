"""Six-face proposal with only a trimmed LiDAR envelope and a genuine terrain row."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p_geometry_diagnosis_20261130"))

from p_reconstruction import fit, ground_reliability, six


def depth_basin(depth, weight, trim_mad):
    quartiles = np.quantile(depth, [.25, .75])
    scale = min(float(np.std(depth)), float(np.diff(quartiles)[0] / 1.349))
    bandwidth = float(np.clip(.9 * scale * len(depth) ** (-.2), .10, .75))
    step = bandwidth / 4
    cells = np.floor((depth - depth.min()) / step).astype(int)
    histogram = np.bincount(cells, weights=weight)
    density = six.gaussian_filter1d(histogram, bandwidth / step, mode="constant")
    minima = six.find_peaks(-density)[0]
    peak = int(density.argmax())
    below, above = minima[minima < peak], minima[minima > peak]
    left = int(below[-1]) if len(below) else -1
    right = int(above[0]) if len(above) else len(density)
    selected = np.flatnonzero((cells > left) & (cells <= right))
    if len(selected) < six.MIN_POINTS:
        return selected[:0]
    if not trim_mad:
        return selected
    center = np.median(depth[selected])
    deviation = np.abs(depth[selected] - center)
    core = selected[deviation <= max(bandwidth, 3 * 1.4826 * float(np.median(deviation)))]
    return core if len(core) >= six.MIN_POINTS else selected


def bind(scene, world, *, ground_filter=True, trim_mad=True):
    window = scene.window
    roi = ((scene.uv >= window[:2]) & (scene.uv <= window[2:])).all(axis=1)
    ids = np.flatnonzero(roi)
    if len(ids) < six.MIN_POINTS:
        return ids[:0], None
    offset = (scene.uv[ids] - (window[:2] + window[2:]) / 2) / ((window[2:] - window[:2]) / 2)
    weight = np.exp(-.5 * np.sum(offset ** 2, axis=1))
    returns = world[ids]
    plane = six.ground_height(np.median(returns[:, :2], axis=0), world, scene.evidence.g.regions.terrain)
    candidates = np.arange(len(ids))
    if plane is not None:
        foreground = np.flatnonzero(returns[:, 2] > returns[:, :2] @ plane[:2] + plane[2] + six.GROUND_CUT)
        # Keep the original terrain-availability rule in both arms so this ablation
        # changes which returns enter KDE, independently of the terrain estimator.
        if len(foreground) < six.MIN_POINTS:
            plane = None
        elif ground_filter:
            candidates = foreground
    keep = depth_basin(scene.rays[ids[candidates], 2], weight[candidates], trim_mad)
    return ids[candidates[keep]], plane


def prepare(frame, replies):
    six.base.tf.configure()
    scene, _ = six.lite.prepare(frame, replies, None)
    if scene is None or scene.window is None or not len(scene.rays):
        return scene, None
    return scene, scene.evidence.g.rigid_xyz(scene.rays, np.linalg.inv(scene.transform))


def terrain(world, ids, plane):
    if plane is None:
        return None, 0.
    center = np.median(world[ids, :2], axis=0)
    return float(center @ plane[:2] + plane[2]), ground_reliability(world, center, plane)


def build_problem(scene, points, rays, yaw, ground, ground_weight):
    from trace_pairs import box_axes

    axes = box_axes(yaw)
    k, _, distortion, _ = scene.spec.validated()
    rotation = scene.transform[:3, :3] @ axes
    origin = np.median(points, axis=0)
    offset = origin @ axes
    bounds = np.quantile((points - origin) @ axes, [six.TRIM, 1 - six.TRIM], axis=0)
    lower = np.column_stack((np.full(3, -np.inf), bounds[1])).ravel()
    upper = np.column_stack((bounds[0], np.full(3, np.inf))).ravel()
    translation = rotation @ offset + scene.transform[:3, 3]
    a_ground, b_ground = np.empty((0, 6)), np.empty(0)
    if ground is not None and ground < origin[2] + bounds[0, 2] - 1e-8:
        a_ground = np.eye(6)[[4]] / six.FACE_SIGMA
        b_ground = np.asarray([(ground - origin[2]) / six.FACE_SIGMA])
    if np.any(distortion) or not np.allclose(k[2], [0., 0., 1.]):
        a_image, b_image = np.empty((0, 6)), np.empty(0)
    else:
        a_image, b_image = six.frustum_rows(k, scene.window, scene.size, rotation,
                                         translation, float(np.median(rays[:, 2])))
    problem = (axes, yaw, origin, bounds, lower, upper, a_ground, b_ground, a_image, b_image,
               rotation, translation, None, None, None)
    weights = (np.full(len(a_ground), ground_weight), np.ones(len(a_image)), np.ones(3))
    return problem, weights


def solve(scene, world, ids, plane, factors, yaw_by_scale=None):
    """Fit each pose with the final objective and select without refitting."""
    fallback = None if scene is None else scene.fallback[0]
    boxes = {str(f): six.scaled_fallback(fallback, f) for f in factors}
    details = {str(f): {"poses": 0, "solved": 0, "has_ground_row": False} for f in factors}
    if world is None or not len(ids):
        return boxes, details
    points, rays = world[ids], scene.rays[ids]
    ground, weight = terrain(world, ids, plane)
    yaws = six.yaw_candidates(points, float(scene.upright[6])) if yaw_by_scale is None else None
    designs = {}
    for factor in factors:
        key = str(factor)
        forced = None if yaw_by_scale is None else yaw_by_scale[key]
        if yaw_by_scale is not None and forced is None:
            continue
        orientations = yaws if yaw_by_scale is None else [forced[6]]
        fits = []
        for yaw in orientations:
            if yaw not in designs:
                designs[yaw] = build_problem(scene, points, rays, yaw, ground, weight)
            problem, weights = designs[yaw]
            candidate = fit(problem, scene.prior * factor, weights, rays, scene.transform)
            if candidate is not None:
                fits.append((candidate, bool(len(problem[6]))))
        fallback = boxes[key] if forced is None else forced
        if fits:
            candidate, ground_row = min(fits, key=lambda x: x[0]["score"])
            boxes[key] = candidate["box"]
            details[key] = {"poses": len(orientations), "solved": len(fits), "has_ground_row": ground_row}
        else:
            boxes[key] = fallback
            details[key]["poses"] = len(orientations)
    return boxes, details


def predict_set(frame, replies, factors=six.FACTORS, *, ground_filter=True, trim_mad=True):
    scene, world = prepare(frame, replies)
    ids, plane = (np.empty(0, dtype=int), None) if world is None else bind(
        scene, world, ground_filter=ground_filter, trim_mad=trim_mad)
    boxes, details = solve(scene, world, ids, plane, factors)
    return {"boxes": boxes, "support": len(ids), "diagnostics": details,
            "support_digest": sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() if len(ids) else None}


def predict(frame, replies):
    return {"box": predict_set(frame, replies, (1.,))["boxes"]["1.0"]}
