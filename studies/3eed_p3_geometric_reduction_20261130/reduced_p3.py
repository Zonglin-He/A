"""Further 3EED controls that replace depth KDE or the constrained six-face solve."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_simplification_20261130"))
from combined_p3 import best, bind_simple, fallback, fit_bound, prepare, six, two_orientations
from minimal_p3 import build_problem

BASELINE = "Lean P3"
ALTERNATIVES = ("shortest half mass", "central half mass", "projected center",
                "shortest + projected center", "central + projected center")
ARMS = (BASELINE, *ALTERNATIVES)
MASS = .5


def half_mass_support(scene, *, shortest):
    window = scene.window
    ids = np.flatnonzero(((scene.uv >= window[:2]) & (scene.uv <= window[2:])).all(axis=1))
    if len(ids) < six.MIN_POINTS:
        return ids[:0]
    ids = ids[np.argsort(scene.rays[ids, 2], kind="stable")]
    offset = (scene.uv[ids] - (window[:2] + window[2:]) / 2) / ((window[2:] - window[:2]) / 2)
    depth = scene.rays[ids, 2]
    mass = np.exp(-.5 * np.sum(offset ** 2, axis=1))
    prefix = np.r_[0., np.cumsum(mass, dtype=np.float64)]
    if shortest:
        start = np.arange(len(ids) - six.MIN_POINTS + 1)
        end = np.maximum(np.searchsorted(prefix, prefix[start] + MASS * prefix[-1], side="left"),
                         start + six.MIN_POINTS)
        valid = end <= len(ids)
        starts, ends = start[valid], end[valid]
        assert len(starts)
        index = int(np.argmin(depth[ends - 1] - depth[starts]))
        return ids[starts[index]:ends[index]]
    # A weighted interquartile interval. Enlarge to the minimum count if needed.
    tail = (1 - MASS) / 2
    left = int(np.searchsorted(prefix[1:], tail * prefix[-1], side="left"))
    right = int(np.searchsorted(prefix[1:], (1 - tail) * prefix[-1], side="left")) + 1
    if right - left < six.MIN_POINTS:
        middle = (left + right) // 2
        left = int(np.clip(middle - six.MIN_POINTS // 2, 0, len(ids) - six.MIN_POINTS))
        right = left + six.MIN_POINTS
    return ids[left:right]


def projected_fit(scene, points, rays, yaw):
    """Fix feasible widths, then clip the linear image center to its feasible interval."""
    problem, _ = build_problem(scene, points, rays, yaw, None, 0.)
    axes, _, origin, bounds, _, _, _, _, image, rhs, rotation, translation = problem[:12]
    lo, hi = bounds
    widths = np.maximum(scene.prior, hi - lo)
    if np.any(widths <= 1e-6):
        return None

    # Given widths, each lower or upper face is one center coordinate plus its offset.
    offsets = (widths[:, None] * [-.5, .5]).ravel()
    linear = image[:, ::2] + image[:, 1::2]
    target = rhs - image @ offsets
    center_prior = bounds.mean(axis=0)
    center, _, _, _ = np.linalg.lstsq(np.vstack((linear, six.GAUGE * np.eye(3))),
                                      np.r_[target, six.GAUGE * center_prior], rcond=None)
    if not np.isfinite(center).all():
        return None
    lower, upper = hi - widths / 2, lo + widths / 2
    # Intervals are mathematically nonempty. Collapse any roundoff at equality.
    upper = np.maximum(upper, lower)
    center = np.clip(center, lower, upper)
    face = np.repeat(center, 2) + offsets
    depth = translation[2] - (six.support_rows(-rotation[2:3]) @ face)[0]
    if not np.isfinite(depth) or depth <= six.NEAR_DEPTH:
        return None
    rel = (widths - scene.prior) / np.maximum(six.PRIOR_REL * scene.prior, 1e-8)
    cost = ((np.square(linear @ center - target).sum() + np.square(rel).sum()
             + six.GAUGE ** 2 * np.square(center - center_prior).sum()) / (len(image) + 3))
    return np.r_[origin + axes @ center, widths, yaw].tolist(), float(cost)


def projected_box(scene, world, ids, yaws):
    points, rays = world[ids], scene.rays[ids]
    fits = [f for yaw in yaws if (f := projected_fit(scene, points, rays, yaw)) is not None]
    return best(fits, scene, rays)


def solve_method(scene, world, ids, use_projection):
    if not len(ids):
        return fallback(scene)
    yaws = two_orientations(scene, world[ids])
    if use_projection:
        return projected_box(scene, world, ids, yaws)
    fits, rays = fit_bound(scene, world, ids, yaws)
    return best(fits, scene, rays)


def predict(frame, replies, *, support="kde", projection=False):
    """Run a standalone ablation, or reproduce Lean P3 with the default settings."""
    scene, world = prepare(frame, replies)
    if world is None:
        return {"box": fallback(scene)}
    ids = bind_simple(scene, world, False) if support == "kde" else half_mass_support(
        scene, shortest=support == "shortest")
    return {"box": solve_method(scene, world, ids, projection)}


def measure(frame, replies):
    scene, world = prepare(frame, replies)
    if world is None:
        return dict.fromkeys(ARMS, fallback(scene)), dict.fromkeys(("kde", "shortest", "central"), 0)
    supports = {"kde": bind_simple(scene, world, False), "shortest": half_mass_support(scene, shortest=True),
                "central": half_mass_support(scene, shortest=False)}
    original, short, central = supports.values()
    variants = ((original, False), (short, False), (central, False), (original, True),
                (short, True), (central, True))
    return ({a: solve_method(scene, world, ids, project) for a, (ids, project) in zip(ARMS, variants, strict=True)},
            {a: len(ids) for a, ids in supports.items()})
