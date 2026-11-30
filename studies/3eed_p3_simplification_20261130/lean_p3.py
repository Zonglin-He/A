"""Standalone 3EED candidate with KDE support and one six-face solve per yaw."""
import numpy as np

from combined_p3 import best, bind_simple, fallback, fit_bound, prepare, two_orientations


def predict(frame, replies):
    scene, world = prepare(frame, replies)
    indices = np.empty(0, dtype=int) if world is None else bind_simple(scene, world, False)
    if not len(indices):
        return {"box": fallback(scene)}
    fits, rays = fit_bound(scene, world, indices, two_orientations(scene, world[indices]))
    return {"box": best(fits, scene, rays)}
