"""Controlled replacements for the three constraints in P4 reconstruction."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_reconstruction_ablation_20261130"))
from reconstruction import ARMS as P4_ARMS, bind_frame, build_problem, fit, orientations, six

ARMS = ("P4", "native_qwen", "raw_point_box", "quantile_box", "hard_minmax", "no_envelope", "soft_envelope",
        "no_visual", "hard_visual", "no_size", "hard_size")
SIGNS = np.tile([-1., 1.], 3)
FROM_CENTER = 2 * six.CENTER.T
FROM_CENTER_SIZE = np.column_stack((FROM_CENTER, six.WIDTH.T / 2))
POSITIVE_SIZE = 1e-5
GEOMETRY_TOL = 1e-8


def objectives(problem, prior):
    sigma = np.maximum(six.PRIOR_REL * prior, 1e-8)
    return {
        "size": (six.WIDTH / sigma[:, None], prior / sigma),
        "center": (six.GAUGE * six.CENTER, six.GAUGE * problem[3].mean(0)),
        "image": (problem[8], problem[9]),
    }


def stack(rows):
    return np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])


def bounded(a, b, lo, hi):
    result = six.lsq_linear(a, b, bounds=(lo, hi), method="bvls", tol=1e-10)
    return result.x if result.success and np.isfinite(result.x).all() else None


def positive_solve(a, b, envelope=None):
    matrix = a @ FROM_CENTER_SIZE
    lo, hi = np.r_[[float('-inf')] * 3, [POSITIVE_SIZE] * 3], np.full(6, np.inf)
    free = bounded(matrix, b, lo, hi)
    if free is None or envelope is None:
        return None if free is None else FROM_CENTER_SIZE @ free
    sign = -SIGNS
    faces_to_outside = sign[:, None] * FROM_CENTER_SIZE
    limit = sign * envelope
    strength = 1. / six.FACE_SIGMA ** 2

    def objective(x):
        residual = matrix @ x - b
        overflow = np.maximum(faces_to_outside @ x - limit, 0.)
        return (float(residual @ residual + strength * (overflow @ overflow)),
                2 * (matrix.T @ residual + strength * (faces_to_outside.T @ overflow)))

    result = minimize(objective, free, jac=True, bounds=Bounds(lo, hi), method="L-BFGS-B",
                      options={"maxiter": 400, "ftol": 1e-14, "gtol": 1e-7})
    return FROM_CENTER_SIZE @ result.x if result.success and np.isfinite(result.x).all() else None


def hard_visual(a, b, af, bf, envelope):
    if not len(af):
        return None
    budget = bf - af @ envelope
    if np.any(budget < -GEOMETRY_TOL):
        return None
    # Expanding the minimal enclosure only increases every outward support value.
    linear = af * SIGNS
    assert np.min(linear, initial=0.) >= 0.
    matrix, target = a * SIGNS, b - a @ envelope

    def objective(x):
        residual = matrix @ x - target
        return float(residual @ residual), 2 * (matrix.T @ residual)

    result = minimize(objective, np.zeros(6), jac=True, method="SLSQP", bounds=Bounds(0, np.inf),
                      constraints=LinearConstraint(linear, -np.inf, np.maximum(budget, 0.)),
                      options={"maxiter": 120, "ftol": 1e-10})
    if not result.success or np.any(linear @ result.x > budget + 1e-7):
        return None
    return envelope + SIGNS * result.x


def hard_size(a, b, prior, limits):
    lo = limits[1] - prior / 2
    hi = limits[0] + prior / 2
    if np.any(lo > hi + GEOMETRY_TOL):
        return None
    free = hi - lo > 1e-10
    center = (lo + hi) / 2
    fixed = (SIGNS * np.repeat(prior / 2, 2)) + FROM_CENTER[:, ~free] @ center[~free]
    if np.any(free):
        found = bounded(a @ FROM_CENTER[:, free], b - a @ fixed, lo[free], hi[free])
        if found is None:
            return None
        center[free] = found
    return FROM_CENTER @ center + SIGNS * np.repeat(prior / 2, 2)


def box_from_faces(f, problem):
    axes, yaw, origin = problem[:3]
    sizes = six.WIDTH @ f
    rotation, translation = problem[10:12]
    if np.any(sizes <= 1e-6) or translation[2] - (six.support_rows(-rotation[2:3]) @ f)[0] <= six.NEAR_DEPTH:
        return None
    return np.r_[origin + axes @ (six.CENTER @ f), sizes, yaw].tolist()


def infer(scene, world, ids):
    fallback = None if scene is None else scene.fallback[0]
    best = dict.fromkeys(ARMS, fallback)
    scores = dict.fromkeys(ARMS, np.inf)
    fitted = dict.fromkeys(ARMS, 0)
    conditions = []
    if not len(ids):
        return best, fitted, conditions
    points, rays = world[ids], scene.rays[ids]
    prior = scene.prior
    for yaw in orientations(points, float(scene.upright[6]), "two"):
        problem, _ = build_problem(scene, points, rays, yaw, None, 0.)
        limits, lo, hi = problem[3:6]
        raw = (points - problem[2]) @ problem[0]
        raw_lo, raw_hi = raw.min(0), raw.max(0)
        raw_faces = np.column_stack((raw_lo, raw_hi)).ravel()
        envelope = limits.T.ravel()
        rows = objectives(problem, prior)
        a, b = stack(rows.values())
        ap, bp = stack((rows["size"], rows["center"]))
        ai, bi = stack((rows["center"], rows["image"]))
        af, bf = rows["image"]
        image_conflict = (bool(np.any(af @ envelope - bf > GEOMETRY_TOL)) if len(af) else None)
        size_conflict = bool(np.any(limits[1] - limits[0] - prior > GEOMETRY_TOL))
        row = dict(yaw=yaw, visual_conflict=image_conflict, size_conflict=size_conflict)
        conditions.append(row)
        candidate, _ = fit(problem, prior, P4_ARMS["joint_two"])
        if candidate is not None:
            fitted["P4"] += 1
            box, cost = candidate
            if cost < scores["P4"]:
                scores["P4"], best["P4"] = cost, box.tolist()
        faces = {
            "raw_point_box": raw_faces,
            "quantile_box": envelope,
            "hard_minmax": bounded(a, b, np.column_stack((np.full(3, -np.inf), raw_hi)).ravel(),
                                   np.column_stack((raw_lo, np.full(3, np.inf))).ravel()),
            "no_envelope": positive_solve(a, b),
            "soft_envelope": positive_solve(a, b, envelope),
            "no_visual": bounded(ap, bp, lo, hi),
            "hard_visual": bounded(a, b, lo, hi) if not len(af) else hard_visual(a, b, af, bf, envelope),
            "no_size": bounded(ai, bi, lo, hi),
            "hard_size": hard_size(a, b, prior, limits),
        }
        for arm, f in faces.items():
            if f is None:
                continue
            box = box_from_faces(f, problem)
            if box is None:
                continue
            fitted[arm] += 1
            mat, rhs = (ap, bp) if arm == "no_visual" else (ai, bi) if arm == "no_size" else (a, b)
            cost = float(np.square(mat @ f - rhs).sum())
            if arm == "soft_envelope":
                cost += float(np.square(np.maximum(-SIGNS * (f - envelope), 0.) / six.FACE_SIGMA).sum())
            if arm == "hard_visual":
                assert image_conflict is not True and np.all(af @ f <= bf + 1e-7)
            if arm == "hard_size":
                assert not size_conflict and np.allclose(six.WIDTH @ f, prior, rtol=0, atol=1e-8)
            if cost < scores[arm]:
                scores[arm], best[arm] = cost, box
    return best, fitted, conditions
