"""Training-free spatial binding and fixed-yaw six-face reconstruction."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_evidence_centric_20261130"))
from reconstruct import FACTORS, TRIM, base, lite, scaled_fallback

MIN_POINTS = 5
GROUND_RADIUS = 8.
GROUND_CUT = .20
FACE_SIGMA = .05
VISUAL_FLOOR = .10
VISUAL_REL = .08
PRIOR_REL = .20
TRUNCATION = .015
INSIDE_WEIGHT = .45
REWEIGHTS = 2
GAUGE = .001
NEAR_DEPTH = .10
WIDTH = np.zeros((3, 6))
WIDTH[np.arange(3), 2 * np.arange(3)] = -1.
WIDTH[np.arange(3), 2 * np.arange(3) + 1] = 1.
CENTER = np.abs(WIDTH) / 2


def support_rows(normals):
    """Linear coefficients for the support of an axis-aligned box."""
    return np.stack((np.minimum(normals, 0.), np.maximum(normals, 0.)), axis=-1).reshape(-1, 6)


def frustum_rows(k, roi, size, rotation, translation, depth):
    """Each rectangle boundary is a plane in the calibrated pinhole camera."""
    left, top, right, bottom = roi
    # Written using rows of K to also handle finite horizontal skew.
    x, y, z = k
    normals = np.stack((left * z - x, top * z - y, x - right * z, y - bottom * z))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    keep = np.r_[roi[:2], size - roi[2:]] > TRUNCATION * np.tile(size, 2)
    normals = normals[keep]
    width, height = (roi[2:] - roi[:2]) * depth / np.diag(k)[:2]
    sigma = np.maximum(VISUAL_FLOOR, VISUAL_REL * np.array([width, height, width, height]))[keep]
    return support_rows(normals @ rotation) / sigma[:, None], -(normals @ translation) / sigma


def density_basin(depth, weight):
    """Estimate a 1D Gaussian KDE on a grid and take its peak's depth basin."""
    if len(depth) < MIN_POINTS:
        return np.empty(0, dtype=int)
    quartiles = np.quantile(depth, [.25, .75])
    scale = min(float(np.std(depth)), float(np.diff(quartiles)[0]) / 1.349)
    bandwidth = float(np.clip(.9 * scale * len(depth) ** (-.2), .10, .75))
    dx = bandwidth / 4
    cells = np.floor((depth - depth.min()) / dx).astype(int)
    counts = np.bincount(cells, weights=weight)
    density = gaussian_filter1d(counts, bandwidth / dx, mode="constant")
    boundaries = find_peaks(-density)[0]
    peak = int(density.argmax())
    below, above = boundaries[boundaries < peak], boundaries[boundaries > peak]
    left = int(below[-1]) if len(below) else -1
    right = int(above[0]) if len(above) else len(density)
    selected = np.flatnonzero((cells > left) & (cells <= right))
    if len(selected) < MIN_POINTS:
        return np.empty(0, dtype=int)
    center = np.median(depth[selected])
    mad = float(np.median(np.abs(depth[selected] - center)))
    core = selected[np.abs(depth[selected] - center) <= max(bandwidth, 3 * 1.4826 * mad)]
    return core if len(core) >= MIN_POINTS else selected


def ground_height(xy, xyz, terrain):
    local = xyz[np.sum((xyz[:, :2] - xy) ** 2, axis=1) <= GROUND_RADIUS ** 2]
    if len(local) < 12:
        return None
    plane = terrain(local)
    return plane if np.isfinite(plane).all() else None


def bind(uv, camera_returns, world, rect, terrain):
    """Return indices of usable foreground returns using no 3D prediction values."""
    inside = ((uv >= rect[:2]) & (uv <= rect[2:])).all(axis=1)
    ids = np.flatnonzero(inside)
    if len(ids) < MIN_POINTS:
        return ids[:0], None
    offset = (uv[ids] - (rect[:2] + rect[2:]) / 2) / ((rect[2:] - rect[:2]) / 2)
    weight = np.exp(-.5 * np.sum(offset ** 2, axis=1))
    xy = np.median(world[ids, :2], axis=0)
    plane = ground_height(xy, world, terrain)
    candidates = np.arange(len(ids))
    if plane is not None:
        roi = world[ids]
        candidates = np.flatnonzero(roi[:, 2] > roi[:, :2] @ plane[:2] + plane[2] + GROUND_CUT)
        if len(candidates) < MIN_POINTS:
            candidates = np.arange(len(ids))
            plane = None
    support = density_basin(camera_returns[ids[candidates], 2], weight[candidates])
    return ids[candidates[support]], plane


def yaw_candidates(world, native):
    horizontal = world[:, :2] - np.median(world[:, :2], axis=0)
    _, vectors = np.linalg.eigh(horizontal.T @ horizontal)
    pca = float(np.arctan2(vectors[1, -1], vectors[0, -1]))
    yaws = []
    for candidate in (native, pca, native + np.pi / 2, pca + np.pi / 2):
        candidate = (candidate + np.pi / 2) % np.pi - np.pi / 2
        if all(abs(np.sin(candidate - x)) > 1e-8 for x in yaws):
            yaws.append(candidate)
    return yaws


def face_rows(bounds, eye, ground):
    lo, hi = bounds
    low, high = eye < lo, eye > hi
    mask = np.column_stack((low, high))
    targets = bounds.T.copy()
    if ground is not None:
        mask[2, 0] = True
        targets[2, 0] = min(lo[2], ground)
    active = mask.ravel()
    return np.eye(6)[active] / FACE_SIGMA, targets.ravel()[active] / FACE_SIGMA


def physical_precision(a):
    """Per-width precision after eliminating all other directions of face motion."""
    _, singular, vectors = np.linalg.svd(a, full_matrices=True)
    rank = int((singular > singular.max(initial=0.) * 1e-9).sum())
    directions = WIDTH @ vectors.T
    in_nullspace = np.linalg.norm(directions[:, rank:], axis=1) > 1e-8
    variance = np.sum((directions[:, :rank] / singular[:rank]) ** 2, axis=1)
    precision = np.divide(1., variance, out=np.zeros(3), where=~in_nullspace & (variance > 0))
    return rank, precision, np.pad(singular ** 2, (0, 6 - len(singular)))


def make_problem(world, rays, yaw, scene, ground):
    from trace_pairs import box_axes

    axes = box_axes(yaw)
    k, _, distortion, _ = scene.spec.validated()
    rotation = scene.transform[:3, :3] @ axes
    translation = scene.transform[:3, 3]
    eye = -translation @ rotation
    world_origin = np.median(world, axis=0)
    origin = world_origin @ axes
    bounds = np.quantile((world - world_origin) @ axes, [TRIM, 1 - TRIM], axis=0)
    # Bounds and objectives use face offsets about the support median for conditioning.
    reference_translation = rotation @ origin + translation
    lower = np.column_stack((np.full(3, -np.inf), bounds[1])).ravel()
    upper = np.column_stack((bounds[0], np.full(3, np.inf))).ravel()
    a_face, b_face = face_rows(bounds, eye - origin, None if ground is None else ground - origin[2])
    if np.any(distortion) or not np.allclose(k[2], [0., 0., 1.]):
        a_vis, b_vis = np.empty((0, 6)), np.empty(0)
    else:
        a_vis, b_vis = frustum_rows(k, scene.window, scene.size, rotation,
                                    reference_translation, float(np.median(rays[:, 2])))
    rank, precision, spectrum = physical_precision(np.vstack((a_face, a_vis)))
    return (axes, yaw, world_origin, bounds, lower, upper, a_face, b_face, a_vis, b_vis,
            rotation, reference_translation, rank, precision, spectrum)


def fit(problem, prior, rays, transform, cap):
    from trace_pairs import clipped_residual, first_depth

    (axes, yaw, world_origin, bounds, lower, upper, a_face, b_face, a_vis, b_vis,
     rotation, translation, rank, precision, spectrum) = problem
    prior_sd = np.maximum(PRIOR_REL * prior, 1e-8)
    fixed_a = np.vstack((a_face, WIDTH / prior_sd[:, None], GAUGE * CENTER))
    fixed_b = np.r_[b_face, prior / prior_sd, GAUGE * bounds.mean(axis=0)]
    best, solution = np.inf, None
    weight = np.ones(len(a_vis))
    calls = 0
    start = perf_counter()
    stable = False
    for _ in range(REWEIGHTS + 1):
        fitted = lsq_linear(np.vstack((fixed_a, weight[:, None] * a_vis)),
                            np.r_[fixed_b, weight * b_vis], bounds=(lower, upper),
                            method="bvls", tol=1e-10)
        calls += 1
        if not fitted.success or not np.isfinite(fitted.x).all():
            break
        residual = a_vis @ fitted.x - b_vis
        next_weight = np.where(residual > 0, 1., np.sqrt(INSIDE_WEIGHT))
        cost = float(np.sum((fixed_a @ fitted.x - fixed_b) ** 2) + np.sum((next_weight * residual) ** 2))
        if cost < best:
            best, solution = cost, fitted.x
        stable = np.array_equal(weight, next_weight)
        if stable:
            break
        weight = next_weight
    seconds = perf_counter() - start
    if solution is None:
        return None, calls, seconds, "solver"
    min_depth = translation[2] - (support_rows(-rotation[2:3]) @ solution)[0]
    width = WIDTH @ solution
    if min_depth <= NEAR_DEPTH or np.any(width <= 1e-6):
        return None, calls, seconds, "positive_depth_or_extent"
    box = np.r_[world_origin + axes @ (CENTER @ solution), width, yaw]
    depth = first_depth(box, rays, transform)
    ray_loss = float(clipped_residual(depth, rays[:, 2], cap).mean())
    # Unit weight on the mean capped ray error after averaging standardized fit residuals.
    score = best / (len(a_face) + len(a_vis) + 3) + ray_loss
    return dict(box=box.tolist(), rank=rank, precision=precision.tolist(), spectrum=spectrum.tolist(),
                ray_loss=ray_loss, score=score, active_sides=len(a_face), image_edges=len(a_vis),
                reweight_stable=bool(stable)), calls, seconds, None


def solve_support(scene, world, ids, plane, factors):
    ray = scene.rays[ids]
    points = world[ids]
    ground = None if plane is None else float(np.median(points[:, :2], axis=0) @ plane[:2] + plane[2])
    problems = [make_problem(points, ray, yaw, scene, ground)
                for yaw in yaw_candidates(points, float(scene.upright[6]))]
    # Fixed positive metric scale allows comparing orientations and prior perturbations.
    cap = .5
    output, candidates = {}, {}
    data = dict(qps=0, solver_seconds=0., rejections={}, ground=ground is not None)
    for f in factors:
        candidates[f] = []
        for problem in problems:
            candidate, calls, seconds, failure = fit(problem, scene.prior * f, ray, scene.transform, cap)
            data["qps"] += calls
            data["solver_seconds"] += seconds
            if failure is not None:
                data["rejections"][failure] = data["rejections"].get(failure, 0) + 1
            candidates[f].append(candidate)
        valid = [i for i, p in enumerate(candidates[f]) if p is not None]
        winner = min(valid, key=lambda i: candidates[f][i]["score"]) if valid else None
        output[f] = winner
    return output, candidates, data


def predict_set(frame, replies, factors=FACTORS, legacy_control=False):
    """Return predictions and an audit record without opening any annotations."""
    from hashlib import sha256

    base.tf.configure()
    scene, span = lite.prepare(frame, replies, None)
    fallback = None if scene is None else scene.fallback[0]
    boxes = {str(f): scaled_fallback(fallback, f) for f in factors}
    out = dict(boxes=boxes, support=0, support_digest=None, legacy_box=fallback, legacy_support=0,
               spectral=None, qps=0, solver_seconds=0., rejections={}, ground=False, ray_loss={})
    if scene is None or scene.window is None or not len(scene.rays):
        return out
    g = scene.evidence.g
    world = g.rigid_xyz(scene.rays, np.linalg.inv(scene.transform))
    ids, plane = bind(scene.uv, scene.rays, world, scene.window, g.regions.terrain)
    out["support"] = len(ids)
    if len(ids):
        out["support_digest"] = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest()
        winners, candidates, stats = solve_support(scene, world, ids, plane, factors)
        out.update(stats)
        for f, winner in winners.items():
            if winner is not None:
                key = str(f)
                out["boxes"][key] = candidates[f][winner]["box"]
                out["ray_loss"][key] = candidates[f][winner]["ray_loss"]
        if 1. in winners and winners[1.] is not None:
            index = winners[1.]
            nominal = candidates[1.][index]
            out["spectral"] = dict(
                rank=nominal["rank"], eigenvalues=nominal["spectrum"], precision=nominal["precision"],
                prior=scene.prior.tolist(), image_edges=nominal["image_edges"],
                active_sides=nominal["active_sides"], reweight_stable=nominal["reweight_stable"],
                boxes={str(f): None if group[index] is None else group[index]["box"]
                       for f, group in candidates.items()},
            )
    if legacy_control:
        evidence = lite.UngroundedEvidence(frame, None)
        evidence.raw = scene.evidence.raw
        regions = lite.legacy.depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
        if regions:
            legacy_ids = regions[0].associated
            out["legacy_support"] = len(legacy_ids)
            winner, candidates, _ = solve_support(scene, world, legacy_ids, plane, (1.,))
            if winner[1.] is not None:
                out["legacy_box"] = candidates[1.][winner[1.]]["box"]
    return out


def predict(frame, replies):
    result = predict_set(frame, replies, (1.,))
    return dict(box=result["boxes"]["1.0"])
