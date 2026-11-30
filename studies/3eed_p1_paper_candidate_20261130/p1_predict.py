"""Frozen P1 inference from the established RGB/LiDAR frame and Qwen replies."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p_geometry_diagnosis_20261130"))

from p_reconstruction import design, fit, prepare, six

TOP = 5


def fit_p1(scene, problem, weights, rays, prior, reference):
    """Suppress only the top-face soft row in the final refit."""
    top_rows = problem[6][:, TOP] > 0
    p1_weights = (weights[0] * ~top_rows, *weights[1:])
    solution = fit(problem, prior, p1_weights, rays, scene.transform)
    if solution is not None:
        return solution["box"]
    if top_rows.any():
        original = fit(problem, prior, weights, rays, scene.transform)
        if original is not None:
            return original["box"]
    return reference


def predict_set(frame, replies, factors=six.FACTORS):
    """Predict each requested scale using the original fixed-weight QP yaw selection."""
    scene, _, world, ids, plane = prepare(frame, replies)
    fallback = None if scene is None else scene.fallback[0]
    boxes = {str(f): six.scaled_fallback(fallback, f) for f in factors}
    support_digest = sha256(ids[ids.argsort()].astype("<i8").tobytes()).hexdigest() if len(ids) else None
    out = dict(boxes=boxes, support=len(ids), support_digest=support_digest)
    if not len(ids):
        return out

    indices, candidates, _ = six.solve_support(scene, world, ids, plane, factors)
    problems = {}
    for factor, selected in indices.items():
        if selected is None:
            continue
        reference = candidates[factor][selected]["box"]
        yaw = reference[6]
        if yaw not in problems:
            problem, weights, rays, _ = design(scene, world, ids, plane, yaw)
            problems[yaw] = problem, weights, rays
        problem, weights, rays = problems[yaw]
        boxes[str(factor)] = fit_p1(scene, problem, weights, rays, scene.prior * factor, reference)
    return out


def predict(frame, replies):
    return {"box": predict_set(frame, replies, (1.,))["boxes"]["1.0"]}
