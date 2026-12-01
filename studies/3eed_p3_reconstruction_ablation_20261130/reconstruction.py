"""Isolate changes to the frozen P3 optimizer and yaw selection."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_no_ground_anchor_20261130"))
from p3_predict import bind, prepare
from p2_predict import build_problem, six


@dataclass(frozen=True)
class Variant:
    yaws: str = "four"
    ray: bool = True
    symmetric: bool = False
    center: bool = True


ARMS = {
    "P3": Variant(),
    "no_ray": Variant(ray=False),
    "symmetric": Variant(symmetric=True),
    "two_yaws": Variant(yaws="two"),
    "qwen_only": Variant(yaws="qwen", ray=False),
    "pca_only": Variant(yaws="pca", ray=False),
    "no_center": Variant(center=False),
    "joint_four": Variant(ray=False, symmetric=True),
    "joint_two": Variant(yaws="two", ray=False, symmetric=True),
}


def orientations(points, native, mode):
    if mode == "four":
        return six.yaw_candidates(points, native)
    native = (native + np.pi / 2) % np.pi - np.pi / 2
    if mode == "qwen":
        return [native]
    horizontal = points[:, :2] - np.median(points[:, :2], axis=0)
    _, vectors = np.linalg.eigh(horizontal.T @ horizontal)
    pca = float(np.arctan2(vectors[1, -1], vectors[0, -1]))
    pca = (pca + np.pi / 2) % np.pi - np.pi / 2
    if mode == "pca":
        return [pca]
    return [native, pca] if abs(np.sin(pca - native)) > 1e-8 else [native]


def fit(problem, prior, variant):
    (axes, yaw, origin, bounds, lower, upper, physical, _, a_image, b_image,
     rotation, translation, _, _, _) = problem
    assert len(physical) == 0
    scale = 1. / np.maximum(six.PRIOR_REL * prior, 1e-8)
    fixed_a, fixed_b = scale[:, None] * six.WIDTH, scale * prior
    if variant.center:
        fixed_a = np.vstack((fixed_a, six.GAUGE * six.CENTER))
        fixed_b = np.r_[fixed_b, six.GAUGE * bounds.mean(axis=0)]
    weights = np.ones(len(a_image))
    best_cost, solution = np.inf, None
    calls = 0
    for _ in range(1 if variant.symmetric else six.REWEIGHTS + 1):
        result = six.lsq_linear(np.vstack((fixed_a, weights[:, None] * a_image)),
                                np.r_[fixed_b, weights * b_image],
                                bounds=(lower, upper), method="bvls", tol=1e-10)
        calls += 1
        if not result.success or not np.isfinite(result.x).all():
            break
        residual = a_image @ result.x - b_image
        next_weights = weights if variant.symmetric else np.where(residual > 0, 1., np.sqrt(six.INSIDE_WEIGHT))
        cost = float(np.sum((fixed_a @ result.x - fixed_b) ** 2) + np.sum((next_weights * residual) ** 2))
        if cost < best_cost:
            best_cost, solution = cost, result.x
        if np.array_equal(weights, next_weights):
            break
        weights = next_weights
    if solution is None:
        return None, calls
    sizes = six.WIDTH @ solution
    min_depth = translation[2] - (six.support_rows(-rotation[2:3]) @ solution)[0]
    if min_depth <= six.NEAR_DEPTH or np.any(sizes <= 1e-6):
        return None, calls
    box = np.r_[origin + axes @ (six.CENTER @ solution), sizes, yaw]
    return (box, best_cost / (len(a_image) + 3)), calls


def reconstruct(scene, world, ids, variant):
    from trace_pairs import clipped_residual, first_depth

    fallback = None if scene is None else scene.fallback[0]
    if not len(ids):
        return fallback, (0, 0, 0, 0)
    points, rays = world[ids], scene.rays[ids]
    yaws = orientations(points, float(scene.upright[6]), variant.yaws)
    winner, best = fallback, np.inf
    valid, calls, ray_calls = 0, 0, 0
    for yaw in yaws:
        problem, _ = build_problem(scene, points, rays, yaw, None, 0.)
        candidate, count = fit(problem, scene.prior, variant)
        calls += count
        if candidate is None:
            continue
        valid += 1
        box, objective = candidate
        if variant.ray:
            depth = first_depth(box, rays, scene.transform)
            objective += float(clipped_residual(depth, rays[:, 2], .50).mean())
            ray_calls += 1
        assert np.isfinite(objective)
        if objective < best:
            best, winner = objective, box.tolist()
    return winner, (len(yaws), valid, calls, ray_calls)


def bind_frame(frame, answers):
    scene, world = prepare(frame, answers)
    ids = np.empty(0, dtype=int) if world is None else bind(scene, world)[0]
    return scene, world, ids
