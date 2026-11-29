"""Search ground-contact boxes directly using Qwen and LiDAR."""
from functools import lru_cache
from time import perf_counter

import numpy as np

from cray_simple import geometry as g
from geometry import SIGNS, sensor_pixels
from live_2d import visible_rectangle
from trace_pairs import box_axes

MAX_CENTERS = 512
MAX_RAYS = 128
SIGMA = .30


def raw_plane(plane, model_from_raw):
    horizontal = model_from_raw[:2, :2].T @ plane[:2]
    intercept = plane[2] + model_from_raw[:2, 3] @ plane[:2] - model_from_raw[2, 3]
    return np.r_[horizontal, intercept]


@lru_cache(maxsize=128)
def disk_offsets(radius_in_cells):
    range_ = np.arange(-radius_in_cells, radius_in_cells + 1)
    x, y = np.meshgrid(range_, range_, indexing="ij")
    offsets = np.stack((x.ravel(), y.ravel()), axis=1)
    return offsets[(offsets**2).sum(axis=1) <= radius_in_cells**2]


def centers(points, dims):
    step = np.clip(.25 * min(dims[0, :2]), .15, .50)
    seeds, counts = np.unique(np.rint(points[:, :2] / step).astype(np.int64), axis=0, return_counts=True)
    radius = int(np.ceil(.5 * np.linalg.norm(dims[:, :2], axis=1).max() / step + .5))
    offsets = disk_offsets(radius)
    lower = seeds.min(axis=0) - radius
    shifted = seeds - lower
    width = int(shifted[:, 1].max()) + radius + 1
    seed_codes = shifted[:, 0] * width + shifted[:, 1]
    offset_codes = offsets[:, 0] * width + offsets[:, 1]
    codes = (seed_codes[:, None] + offset_codes).ravel()
    cells, remap = np.unique(codes, return_inverse=True)
    votes = np.bincount(remap, weights=np.repeat(counts, len(offsets)))
    order = np.argsort(-votes, kind="stable")[:MAX_CENTERS]
    keys = cells[order]
    return (np.c_[keys // width, keys % width] + lower) * step, len(cells)


def image_overlap(points, offsets, window, spec, transform, size):
    optical = g.rigid_xyz(points, transform)[:, None, :] + offsets @ transform[:3, :3].T
    valid = (optical[..., 2] > .1).all(axis=1)
    overlap = np.zeros(len(points))
    if not valid.any():
        return overlap
    projected = sensor_pixels(optical[valid].reshape(-1, 3), spec).reshape(-1, 8, 2)
    left = np.clip(projected.min(1), 0, size)
    right = np.clip(projected.max(1), 0, size)
    intersection = np.maximum(0., np.minimum(right, window[2:]) - np.maximum(left, window[:2])).prod(1)
    union = (right-left).prod(1) + np.prod(window[2:] - window[:2]) - intersection
    inside = ((right-left) >= 2).all(1) & (union > 0) & np.isfinite(union)
    overlap[valid] = np.divide(intersection, union, where=inside, out=np.zeros_like(intersection))
    return overlap


def slab_entries(centers_xyz, dims, axes, camera_origin, raw_directions):
    """Batched first intersections, in optical meters, with zero for a miss."""
    origins = (camera_origin - centers_xyz) @ axes
    directions = raw_directions @ axes
    half = dims / 2
    entry = np.full((len(centers_xyz), len(directions)), -np.inf)
    leave = np.full_like(entry, np.inf)
    hit = np.ones(entry.shape, bool)
    for j in range(3):
        component = directions[:, j]
        parallel = np.abs(component) < 1.e-12
        coord = origins[:, j, None]
        hit &= ~(parallel[None, :] & (np.abs(coord) > half[j]))
        divisor = np.where(parallel, 1., component)
        first = (-half[j] - coord) / divisor
        last = (half[j] - coord) / divisor
        entry = np.maximum(entry, np.where(parallel, -np.inf, np.minimum(first, last)))
        leave = np.minimum(leave, np.where(parallel, np.inf, np.maximum(first, last)))
    return np.where(hit & (leave >= entry) & (entry > 0), entry, 0.)


def search(frame, replies):
    start = perf_counter()
    raw, pixels = (replies[name]["value"] for name in ("3d", "2d"))
    stats = dict(method="missing_3d", terrain=False, returns=0, rays=0, lattice=0, centers=0,
                 si=0., sp=0., score=0., score_ms=0.)

    def finish(boxes, index=0):
        stats["ms"] = (perf_counter() - start) * 1000
        return boxes, index, stats

    if raw is None:
        return finish(np.empty((0, 7)))
    raw = np.asarray(raw, float)
    spec, size, transform = g.camera(frame)
    upright, rotation = g.to_sensor(raw, transform)
    stats["method"] = "missing_2d"
    rect = None if pixels is None else visible_rectangle(np.asarray(pixels) * np.tile(size, 2) / 1000., size)
    if rect is None:
        return finish(upright[None])
    uv, cloud = g.raw_returns(frame, spec, size)
    hits, _ = g.z_buffer(uv, cloud, np.flatnonzero(g.inside(uv, rect)))
    stats["returns"] = len(hits)
    stats["method"] = "no_returns"
    if not len(hits):
        return finish(upright[None])
    plane = g.regions.terrain(g.model_sample(frame))
    stats["terrain"] = bool(np.isfinite(plane).all())
    stats["method"] = "no_ground"
    if not stats["terrain"]:
        return finish(upright[None])
    plane = raw_plane(plane, np.linalg.inv(g.model_to_camera_matrix(spec)) @ transform)
    inverse = np.linalg.inv(transform)
    vertical = int(np.argmax(np.abs(rotation[2])))
    original = np.r_[np.sort(np.delete(raw[3:6], vertical))[::-1], raw[3 + vertical]]
    dimensions = np.unique(np.stack((original, upright[3:6])).round(10), axis=0)
    # The first row controls lattice resolution, so pin the native prior explicitly.
    xy, lattice = centers(g.rigid_xyz(cloud[hits], inverse), np.vstack((original, dimensions)))
    stats["centers"], stats["lattice"] = len(xy), lattice
    rays = cloud[hits[np.linspace(0, len(hits) - 1, min(len(hits), MAX_RAYS), dtype=int)]]
    stats["rays"] = len(rays)
    raw_directions = (rays / rays[:, 2:3]) @ inverse[:3, :3].T
    base_z = xy @ plane[:2] + plane[2]
    boxes, visual, physical = [], [], []
    begin = perf_counter()
    for dims in dimensions:
        xyz = np.c_[xy, base_z + dims[2] / 2.]
        for yaw in (upright[6], (upright[6] + np.pi) % np.pi - np.pi/2):
            axes = box_axes(yaw)
            projection = image_overlap(xyz, (SIGNS * dims) @ axes.T, rect, spec, transform, size)
            keep = projection > 0.
            if not keep.any():
                continue
            chosen = xyz[keep]
            entry = slab_entries(chosen, dims, axes, inverse[:3, 3], raw_directions)
            physical.append(np.where(entry > 0., np.exp(-abs(rays[:, 2] - entry) / SIGMA), 0.).mean(1))
            visual.append(projection[keep])
            boxes.append(np.c_[chosen, np.broadcast_to(dims, chosen.shape), np.full(len(chosen), yaw)])
    stats["score_ms"] = (perf_counter() - begin) * 1000
    stats["method"] = "no_projected_boxes"
    if not boxes:
        return finish(upright[None])
    si, sp = np.concatenate(visual), np.concatenate(physical)
    score = si * sp
    index = int(np.lexsort((-si, -score))[0])
    stats.update(method="search", si=float(si[index]), sp=float(sp[index]), score=float(score[index]))
    return finish(np.concatenate(boxes), index)
