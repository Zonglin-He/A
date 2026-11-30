"""Per-boundary reliability for frozen six-face RGB–LiDAR reconstruction."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_six_face_qp_20261130"))
import six_face as six

MIN_WEIGHT = .05
FACTOR_KEYS = tuple(str(f) for f in six.FACTORS)
CONTROLS = ("fixed-I", "fixed-P", "fixed-Q")


def bounded(signal):
    return np.clip(signal, MIN_WEIGHT, 1.)


@lru_cache(maxsize=12)
def luminance(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def image_reliability(gray, roi, uv):
    """Compare edge-local contrast and independently projected return coverage."""
    extent = roi[2:] - roi[:2]
    target_bounds = np.quantile(uv, [.05, .95], axis=0).ravel()
    distances = abs(target_bounds - roi) / np.tile(.12 * extent, 2)
    coverage = 1 / (1 + distances ** 2)
    contrasts = []
    for j, edge in enumerate(roi):
        axis = j % 2
        normal_step = max(2., .03 * extent[axis])
        tangent = roi[1 - axis] + extent[1 - axis] * np.linspace(.1, .9, 32)
        centerlines = edge + normal_step * np.arange(-3, 4)
        normal = centerlines[:, None, None] + normal_step * np.array([-.5, .5])[None, :, None]
        normal = np.rint(normal).astype(int).clip(0, gray.shape[1 - axis] - 1)
        tangent = np.rint(tangent).astype(int).clip(0, gray.shape[axis] - 1)
        pix = gray[tangent, normal] if axis == 0 else gray[normal, tangent]
        power = np.quantile(abs(pix[:, 1, :].astype(float) - pix[:, 0, :]), .65, axis=1)
        background = np.median(np.r_[power[:3], power[4:]])
        contrasts.append(power[3] / (power[3] + background + 4.))
    return bounded(np.sqrt(coverage * np.asarray(contrasts)))


def ground_reliability(world, xy, plane):
    if plane is None:
        return MIN_WEIGHT
    shift = world[:, :2] - xy
    local = world[(shift ** 2).sum(axis=1) <= six.GROUND_RADIUS ** 2]
    if not len(local):
        return MIN_WEIGHT
    cells = np.floor(local[:, :2]).astype(int)
    order = np.lexsort((local[:, 2], cells[:, 1], cells[:, 0]))
    floor = local[order[np.r_[True, np.any(np.diff(cells[order], axis=0), axis=1)]]]
    residual = abs(floor[:, 2] - floor[:, :2] @ plane[:2] - plane[2])
    consistent = residual <= six.GROUND_CUT
    n = int(consistent.sum())
    if not n:
        return MIN_WEIGHT
    quadrants = (floor[consistent, :2] > xy).astype(int) @ [1, 2]
    spread = len(np.unique(quadrants)) / 4.
    return float(bounded(n / (n + 12) * consistent.mean() * spread /
                         (1 + (np.median(residual[consistent]) / six.FACE_SIGMA) ** 2)))


def face_reliability(problem, world, ground, ground_weight):
    """Measure the density, spread and dispersion of returns around each active face."""
    axes, _, origin, bounds, _, _, rows, targets = problem[:8]
    coordinates = (world - origin) @ axes
    full_span = np.maximum(bounds[1] - bounds[0], 2 * six.FACE_SIGMA)
    weights = []
    for index, value in zip(rows.argmax(axis=1), targets * six.FACE_SIGMA, strict=True):
        j = index // 2
        if index == 4 and ground is not None and ground - origin[2] < bounds[0, 2]:
            weights.append(ground_weight)
            continue
        distance = abs(coordinates[:, j] - value)
        close = distance <= 2 * six.FACE_SIGMA
        n = int(close.sum())
        if n < 3:
            weights.append(MIN_WEIGHT)
            continue
        keep = np.arange(3) != j
        spread = np.ptp(np.quantile(coordinates[close][:, keep], [.05, .95], axis=0), axis=0)
        coverage = np.sqrt(np.prod(np.minimum(1., spread / full_span[keep])))
        dispersion = np.median(distance[close]) / six.FACE_SIGMA
        weights.append(float(bounded(n / (n + 6) * coverage / (1 + dispersion ** 2))))
    return np.asarray(weights)


def prior_context(problem, physical_weight, image_weight):
    """Measure width compatibility without supplying Qwen dimensions to the observation fit."""
    face, surface, image, edges = problem[6:10]
    sqrt_p, sqrt_i = np.sqrt(physical_weight), np.sqrt(image_weight)
    a = np.vstack((sqrt_p[:, None] * face, sqrt_i[:, None] * image))
    b = np.r_[sqrt_p * surface, sqrt_i * edges]
    result, _, _, _ = np.linalg.lstsq(a, b, rcond=1e-9)
    rank, precision, _ = six.physical_precision(a)
    residual = a @ result - b
    inflation = max(1., float(residual @ residual) / max(1, len(a) - rank))
    return six.WIDTH @ result, precision / inflation


def prior_reliability(prior, context):
    estimated, precision = context
    variance = (six.PRIOR_REL * prior) ** 2
    evidence = precision * variance
    standardized_sq = np.square(prior - estimated) * precision / (1 + evidence)
    return bounded(1 / (1 + standardized_sq * evidence / (1 + evidence)))


def fit(problem, prior, weights, rays, transform):
    from trace_pairs import clipped_residual, first_depth

    (axes, yaw, origin, bounds, lower, upper, a_p, b_p, a_i, b_i,
     rotation, translation, _, _, _) = problem
    wp, wi, wq = (np.sqrt(w) for w in weights)
    prior_scale = wq / np.maximum(six.PRIOR_REL * prior, 1e-8)
    fixed_a = np.vstack((wp[:, None] * a_p, prior_scale[:, None] * six.WIDTH, six.GAUGE * six.CENTER))
    fixed_b = np.r_[wp * b_p, prior_scale * prior, six.GAUGE * bounds.mean(axis=0)]
    asymmetry = np.ones(len(a_i))
    best_cost, solution = np.inf, None
    for _ in range(six.REWEIGHTS + 1):
        v = wi * asymmetry
        solved = six.lsq_linear(np.vstack((fixed_a, v[:, None] * a_i)), np.r_[fixed_b, v * b_i],
                                bounds=(lower, upper), method="bvls", tol=1e-10)
        if not solved.success or not np.isfinite(solved.x).all():
            break
        residual = a_i @ solved.x - b_i
        next_asymmetry = np.where(residual > 0, 1., np.sqrt(six.INSIDE_WEIGHT))
        cost = float(np.sum((fixed_a @ solved.x - fixed_b) ** 2) + np.sum((wi * next_asymmetry * residual) ** 2))
        if cost < best_cost:
            best_cost, solution = cost, solved.x
        if np.array_equal(asymmetry, next_asymmetry):
            break
        asymmetry = next_asymmetry
    if solution is None:
        return None
    sizes = six.WIDTH @ solution
    min_depth = translation[2] - (six.support_rows(-rotation[2:3]) @ solution)[0]
    if min_depth <= six.NEAR_DEPTH or np.any(sizes <= 1e-6):
        return None
    box = np.r_[origin + axes @ (six.CENTER @ solution), sizes, yaw]
    ray_depth = first_depth(box, rays, transform)
    cost = best_cost / sum(w.sum() for w in weights)
    return dict(box=box.tolist(), score=float(cost + clipped_residual(ray_depth, rays[:, 2], .50).mean()))


def readout(frame, replies, factor_keys=FACTOR_KEYS, controls=False, fixed_yaw=None, audit=False):
    """Build the same LiDAR support and yaw candidates as the frozen six-face method."""
    six.base.tf.configure()
    scene, _ = six.lite.prepare(frame, replies, None)
    fallback = None if scene is None else scene.fallback[0]
    boxes = {k: six.scaled_fallback(fallback, float(k)) for k in factor_keys}
    if controls:
        boxes.update(dict.fromkeys(CONTROLS, fallback))
    out = dict(boxes=boxes, fixed_yaw=fallback, support=0, support_digest=None, cues=None, solved=0)
    if scene is None or scene.window is None or not len(scene.rays):
        return out
    g = scene.evidence.g
    world = g.rigid_xyz(scene.rays, np.linalg.inv(scene.transform))
    ids, plane = six.bind(scene.uv, scene.rays, world, scene.window, g.regions.terrain)
    if not len(ids):
        return out
    out["support"] = len(ids)
    out["support_digest"] = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest()
    support, rays = world[ids], scene.rays[ids]
    xy = np.median(support[:, :2], axis=0)
    ground = None if plane is None else float(xy @ plane[:2] + plane[2])
    ground_weight = ground_reliability(world, xy, plane)
    all_image_weights = image_reliability(luminance(frame["rgb"]), scene.window, scene.uv[ids])
    active_image = np.r_[scene.window[:2], scene.size - scene.window[2:]] > six.TRUNCATION * np.tile(scene.size, 2)
    options = {}
    for yaw in six.yaw_candidates(support, float(scene.upright[6])):
        problem = six.make_problem(support, rays, yaw, scene, ground)
        face = face_reliability(problem, support, ground, ground_weight)
        image = all_image_weights[active_image] if len(problem[8]) else np.empty(0)
        context = prior_context(problem, face, image)
        options[yaw] = (problem, face, image, context)
    for key in boxes:
        prior = scene.prior * (1. if key in CONTROLS else float(key))
        candidates = {}
        for yaw, (problem, face, image, context) in options.items():
            weights = (face, image, prior_reliability(prior, context))
            if key in CONTROLS:
                group = ("fixed-P", "fixed-I", "fixed-Q").index(key)
                weights = tuple(np.ones_like(w) if j == group else w for j, w in enumerate(weights))
            solution = fit(problem, prior, weights, rays, scene.transform)
            if solution is not None:
                candidates[yaw] = solution
        if candidates:
            winner = min(candidates, key=lambda y: candidates[y]["score"])
            out["boxes"][key] = candidates[winner]["box"]
            out["solved"] += 1
            if key == "1.0":
                yaw = winner if fixed_yaw is None else min(options, key=lambda y: abs(np.sin(y - fixed_yaw)))
                if yaw in candidates:
                    out["fixed_yaw"] = candidates[yaw]["box"]
                if audit:
                    problem, face, image, context = options[yaw]
                    a_face, b_face = problem[6:8]
                    face_ids = a_face.argmax(axis=1)
                    shift = problem[2] @ problem[0]
                    k, _, distortion, _ = scene.spec.validated()
                    out["cues"] = dict(yaw=float(yaw), face_ids=face_ids.tolist(), face_weight=face.tolist(),
                        face_target=(b_face * six.FACE_SIGMA + shift[face_ids // 2]).tolist(),
                        image_ids=np.flatnonzero(active_image).tolist() if len(image) else [],
                        image_weight=image.tolist(), prior=scene.prior.tolist(),
                        prior_weight=prior_reliability(prior, context).tolist(), rank=problem[12],
                        camera=(k @ scene.transform[:3]).tolist(), roi=scene.window.tolist(), size=scene.size.tolist(),
                        camera_distorted=bool(np.any(distortion)))
    return out


def predict(frame, replies):
    return dict(box=readout(frame, replies, ("1.0",))["boxes"]["1.0"])
