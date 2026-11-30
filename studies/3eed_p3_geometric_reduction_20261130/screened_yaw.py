"""Rank yaw with the cheap fixed-size score, then jointly fit the chosen pose."""
import numpy as np

from reduced_p3 import best, bind_simple, fallback, fit_bound, prepare, projected_box, two_orientations
from minimal_p3 import pose_fit


def readout(frame, replies):
    scene, world = prepare(frame, replies)
    indices = np.empty(0, dtype=int) if world is None else bind_simple(scene, world, False)
    if not len(indices):
        return {"box": fallback(scene)}, 0, False
    orientations = two_orientations(scene, world[indices])
    candidate = projected_box(scene, world, indices, orientations)
    attempts = 0
    if candidate is not None:
        attempts = 1
        fitted = pose_fit(scene, world[indices], scene.rays[indices], candidate[6])
        if fitted is not None:
            return {"box": fitted[0]}, attempts, False
    fitted, rays = fit_bound(scene, world, indices, orientations)
    return {"box": best(fitted, scene, rays)}, attempts + len(orientations), True


def predict(frame, replies):
    return readout(frame, replies)[0]
