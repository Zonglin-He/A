"""Joint linear fit with a face-wise envelope projection."""
import numpy as np

from reduced_p3 import best, bind_simple, build_problem, fallback, prepare, six, two_orientations


def fit(scene, points, rays, yaw):
    problem, _ = build_problem(scene, points, rays, yaw, None, 0.)
    axes, _, origin, bounds, lower, upper, _, _, image, rhs, rotation, translation = problem[:12]
    sigma = np.maximum(six.PRIOR_REL * scene.prior, 1e-8)
    a = np.vstack((image, six.WIDTH / sigma[:, None], six.GAUGE * six.CENTER))
    b = np.r_[rhs, scene.prior / sigma, six.GAUGE * bounds.mean(axis=0)]
    f, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    if not np.isfinite(f).all():
        return None
    f = np.clip(f, lower, upper)
    size = six.WIDTH @ f
    minimum_depth = translation[2] - (six.support_rows(-rotation[2:3]) @ f)[0]
    if minimum_depth <= six.NEAR_DEPTH or np.any(size <= 1e-6):
        return None
    cost = np.square(a @ f - b).sum() / (len(image) + 3)
    return np.r_[origin + axes @ (six.CENTER @ f), size, yaw].tolist(), float(cost)


def predict(frame, replies):
    scene, world = prepare(frame, replies)
    ids = np.empty(0, dtype=int) if world is None else bind_simple(scene, world, False)
    if not len(ids):
        return {"box": fallback(scene)}
    points, rays = world[ids], scene.rays[ids]
    fits = [r for yaw in two_orientations(scene, points) if (r := fit(scene, points, rays, yaw)) is not None]
    return {"box": best(fits, scene, rays)}
