"""Alternative residuals on an identical set of frozen direct-search boxes."""
import numpy as np

from search import MAX_RAYS, SIGMA, SIGNS, box_axes, g, image_overlap, visible_rectangle

ARMS = ("first_hit", "interval", "half_interval")


def ray_interval(points, dims, axes, camera_origin, raw_directions):
    origins = (camera_origin - points) @ axes
    directions = raw_directions @ axes
    half = dims / 2.
    enter = np.full((len(points), len(directions)), -np.inf)
    exit_ = np.full_like(enter, np.inf)
    valid = np.ones_like(enter, dtype=bool)
    for j in range(3):
        parallel = np.abs(directions[:, j]) < 1.e-12
        coord = origins[:, j, None]
        valid &= ~(parallel & (np.abs(coord) > half[j]))
        divisor = np.where(parallel, 1., directions[:, j])
        first = (-half[j] - coord) / divisor
        last = (half[j] - coord) / divisor
        enter = np.maximum(enter, np.where(parallel, -np.inf, np.minimum(first, last)))
        exit_ = np.minimum(exit_, np.where(parallel, np.inf, np.maximum(first, last)))
    hit = valid & (exit_ >= enter) & (enter > 0.)
    return np.where(hit, enter, 0.), np.where(hit, exit_, 0.), hit


def select(frame, replies, boxes, expected, audit):
    if audit["method"] != "search":
        return [expected] * len(ARMS)
    spec, size, transform = g.camera(frame)
    pixels = replies["2d"]["value"]
    rect = visible_rectangle(np.asarray(pixels) * np.tile(size, 2) / 1000., size)
    uv, cloud = g.raw_returns(frame, spec, size)
    candidates, _ = g.z_buffer(uv, cloud, np.flatnonzero(g.inside(uv, rect)))
    sampled = candidates[np.linspace(0, len(candidates)-1, min(len(candidates), MAX_RAYS), dtype=int)]
    assert len(sampled) == audit["rays"]
    rays = cloud[sampled]
    inverse = np.linalg.inv(transform)
    directions = (rays / rays[:, 2:3]) @ inverse[:3, :3].T
    visual = np.empty(len(boxes))
    physical = np.empty((len(ARMS), len(boxes)))
    poses, grouping = np.unique(boxes[:, 3:], axis=0, return_inverse=True)
    for i, pose in enumerate(poses):
        dims, axes = pose[:3], box_axes(pose[3])
        subset = grouping == i
        centers = boxes[subset, :3]
        visual[subset] = image_overlap(centers, (SIGNS * dims) @ axes.T, rect, spec, transform, size)
        lo, hi, hit = ray_interval(centers, dims, axes, inverse[:3, 3], directions)
        z = rays[:, 2]
        front = np.abs(z - lo)
        interval = np.maximum(np.maximum(lo-z, z-hi), 0.)
        residuals = (front, interval, (front+interval)/2.)
        for j, residual in enumerate(residuals):
            physical[j, subset] = np.where(hit, np.exp(-residual / SIGMA), 0.).mean(1)
    picks = [int(np.lexsort((-visual, -s * visual))[0]) for s in physical]
    assert picks[0] == expected and np.isclose(visual[expected], audit["si"], atol=1.e-12, rtol=0.)
    assert np.isclose(physical[0, expected], audit["sp"], atol=1.e-12, rtol=0.)
    return picks
