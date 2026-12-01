"""P4 inference with a raw min–max enclosure for the bound LiDAR returns."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_reconstruction_ablation_20261130"))
from reconstruction import ARMS, bind_frame, fit, orientations, six


def minmax_problem(scene, points, rays, yaw):
    from trace_pairs import box_axes

    axes = box_axes(yaw)
    camera, _, distortion, _ = scene.spec.validated()
    rotation = scene.transform[:3, :3] @ axes
    origin = np.median(points, axis=0)
    local = (points - origin) @ axes
    lo, hi = local.min(0), local.max(0)
    bounds = np.stack((lo, hi))
    lower = np.column_stack((np.full(3, -np.inf), hi)).ravel()
    upper = np.column_stack((lo, np.full(3, np.inf))).ravel()
    translation = rotation @ (origin @ axes) + scene.transform[:3, 3]
    a_image, b_image = np.empty((0, 6)), np.empty(0)
    if not np.any(distortion) and np.allclose(camera[2], [0., 0., 1.]):
        a_image, b_image = six.frustum_rows(camera, scene.window, scene.size, rotation, translation,
                                            float(np.median(rays[:, 2])))
    # The shared fitter uses bounds.mean(0) as the weak center anchor.
    return (axes, yaw, origin, bounds, lower, upper, np.empty((0, 6)), np.empty(0), a_image, b_image,
            rotation, translation, None, None, None)


def predict(frame, replies):
    scene, world, ids = bind_frame(frame, replies)
    box = None if scene is None else scene.fallback[0]
    if len(ids):
        points, rays = world[ids], scene.rays[ids]
        fits = []
        for yaw in orientations(points, float(scene.upright[6]), "two"):
            fit_result, _ = fit(minmax_problem(scene, points, rays, yaw), scene.prior, ARMS["joint_two"])
            if fit_result is not None:
                fits.append(fit_result)
        if fits:
            box = min(fits, key=lambda result: result[1])[0].tolist()
    return {"box": box}
