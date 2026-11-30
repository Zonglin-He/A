"""Combine the minimal binding and single-pass fits for 3EED."""
import numpy as np

from minimal_p3 import HERE, best, bind_simple, fallback, pose_fit, prepare, raw_yaw, six


def two_orientations(scene, points):
    qwen = raw_yaw(scene)
    xy = points[:, :2] - np.median(points[:, :2], axis=0)
    _, axes = np.linalg.eigh(xy.T @ xy)
    pca = (float(np.arctan2(axes[1, -1], axes[0, -1])) + np.pi / 2) % np.pi - np.pi / 2
    return [qwen] if abs(np.sin(qwen - pca)) <= 1e-8 else [qwen, pca]


def fit_bound(scene, world, ids, yaws):
    rays, points = scene.rays[ids], world[ids]
    return [c for yaw in yaws if (c := pose_fit(scene, points, rays, yaw)) is not None], rays


def predict(frame, replies, *, two_yaws=False):
    """Use no terrain, one symmetric fit per pose, and the original ray score."""
    scene, world = prepare(frame, replies)
    ids = np.empty(0, dtype=int) if world is None else bind_simple(scene, world, False)
    if not len(ids):
        return {"box": fallback(scene)}
    yaws = (two_orientations(scene, world[ids]) if two_yaws
            else six.yaw_candidates(world[ids], float(scene.upright[6])))
    fits, rays = fit_bound(scene, world, ids, yaws)
    return {"box": best(fits, scene, rays, use_ray=True)}
