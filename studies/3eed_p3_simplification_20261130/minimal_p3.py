"""Purpose-built controls for simplifying frozen P3 without adding geometric stages."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_no_ground_anchor_20261130"))
from p3_predict import bind, prepare, solve_p3
from p2_predict import build_problem, depth_basin, six

NAMES = {
    "P3": "Frozen P3",
    "symmetric": "One symmetric solve per pose",
    "objective only": "One solve, rank by its objective",
    "two yaws": "Objective ranking of Qwen and PCA yaws",
    "Qwen yaw": "One solve in the Qwen yaw",
    "flat ground": "Replace local RANSAC with flat local height",
    "no ground": "KDE with no ground estimation or filtering",
    "no MAD": "Original KDE basin without MAD",
    "flat and Qwen": "Flat local height and one Qwen-yaw solve",
}


def fallback(scene):
    return None if scene is None else scene.fallback[0]


def flat_height(world, center):
    """Median of the same local grid minima formerly supplied to RANSAC."""
    near = world[np.sum((world[:, :2] - center) ** 2, axis=1) <= six.GROUND_RADIUS ** 2]
    if len(near) < 12:
        return None
    cell = np.floor(near[:, :2]).astype(int)
    order = np.lexsort((near[:, 2], cell[:, 1], cell[:, 0]))
    first = np.r_[True, np.any(np.diff(cell[order], axis=0), axis=1)]
    minima = near[order[first], 2]
    return float(np.median(minima)) if len(minima) >= 12 else None


def bind_simple(scene, world, use_flat_ground):
    roi = np.flatnonzero(((scene.uv >= scene.window[:2]) & (scene.uv <= scene.window[2:])).all(axis=1))
    if len(roi) < six.MIN_POINTS:
        return roi[:0]
    ids = roi
    if use_flat_ground:
        height = flat_height(world, np.median(world[roi, :2], axis=0))
        if height is not None:
            foreground = roi[world[roi, 2] > height + six.GROUND_CUT]
            if len(foreground) >= six.MIN_POINTS:
                ids = foreground
    offset = (scene.uv[ids] - (scene.window[:2] + scene.window[2:]) / 2) / ((scene.window[2:] - scene.window[:2]) / 2)
    weights = np.exp(-.5 * np.sum(offset ** 2, axis=1))
    return ids[depth_basin(scene.rays[ids, 2], weights, True)]


def pose_fit(scene, points, rays, yaw):
    """Use the existing P3 bounds and camera rows with a symmetric visual residual."""
    problem, _ = build_problem(scene, points, rays, yaw, None, 0.)
    axes, _, origin, bounds, lower, upper, _, _, a_image, b_image, rotation, translation = problem[:12]
    prior = scene.prior
    sigma = np.maximum(six.PRIOR_REL * prior, 1e-8)
    a = np.vstack((a_image, six.WIDTH / sigma[:, None], six.GAUGE * six.CENTER))
    b = np.r_[b_image, prior / sigma, six.GAUGE * bounds.mean(axis=0)]
    fitted = six.lsq_linear(a, b, bounds=(lower, upper), method="bvls", tol=1e-10)
    if not fitted.success or not np.isfinite(fitted.x).all():
        return None
    f = fitted.x
    sizes = six.WIDTH @ f
    depth = translation[2] - (six.support_rows(-rotation[2:3]) @ f)[0]
    if depth <= six.NEAR_DEPTH or np.any(sizes <= 1e-6):
        return None
    objective = np.square(a @ f - b).sum() / (len(a_image) + 3)
    return np.r_[origin + axes @ (six.CENTER @ f), sizes, yaw].tolist(), float(objective)


def raw_yaw(scene):
    return (float(scene.upright[6]) + np.pi / 2) % np.pi - np.pi / 2


def best(fits, scene, rays, use_ray=False):
    if not fits:
        return fallback(scene)
    if use_ray:
        from trace_pairs import clipped_residual, first_depth

        def value(fit):
            box, cost = fit
            depth = first_depth(np.asarray(box), rays, scene.transform)
            return cost + float(clipped_residual(depth, rays[:, 2], .50).mean())
    else:
        def value(fit):
            return fit[1]
    return min(fits, key=value)[0]


def solve_variants(scene, world, ids):
    output = dict.fromkeys(("symmetric", "objective only", "two yaws", "Qwen yaw"), fallback(scene))
    if not len(ids):
        return output
    points, rays = world[ids], scene.rays[ids]
    yaws = six.yaw_candidates(points, float(scene.upright[6]))
    fits = [pose_fit(scene, points, rays, yaw) for yaw in yaws]
    valid = [p for p in fits if p is not None]
    pca_raw = np.median(points[:, :2], axis=0)
    x = points[:, :2] - pca_raw
    _, axes = np.linalg.eigh(x.T @ x)
    pca = float(np.arctan2(axes[1, -1], axes[0, -1]))
    closest = min(range(len(yaws)), key=lambda i: abs(np.sin(yaws[i] - pca)))
    output["symmetric"] = best(valid, scene, rays, use_ray=True)
    output["objective only"] = best(valid, scene, rays)
    output["two yaws"] = best([fits[i] for i in sorted({0, closest}) if fits[i] is not None], scene, rays)
    if fits[0] is not None:
        output["Qwen yaw"] = fits[0][0]
    return output


def solve_single(scene, world, ids):
    if not len(ids):
        return fallback(scene)
    fit = pose_fit(scene, world[ids], scene.rays[ids], raw_yaw(scene))
    return fallback(scene) if fit is None else fit[0]


def infer_all(frame, replies):
    scene, world = prepare(frame, replies)
    return measure(scene, world)


def measure(scene, world):
    if world is None:
        return dict.fromkeys(NAMES, fallback(scene))
    ids, _ = bind(scene, world)
    orig, _ = solve_p3(scene, world, ids)
    estimates = solve_variants(scene, world, ids)
    estimates["P3"] = orig["1.0"]
    for arm, bound in {
        "flat ground": bind_simple(scene, world, True),
        "no ground": bind_simple(scene, world, False),
        "no MAD": bind(scene, world, trim_mad=False)[0],
    }.items():
        saved, _ = solve_p3(scene, world, bound)
        estimates[arm] = saved["1.0"]
        if arm == "flat ground":
            estimates["flat and Qwen"] = solve_single(scene, world, bound)
    return estimates
