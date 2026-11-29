"""Independent ground-estimation and physical-voxel binding replacements."""
from contextlib import ExitStack, contextmanager
from itertools import product
from unittest.mock import patch
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import geometry_trial as shared
from cray_simple import MIN_RETURNS
from extent_core import Region

QUANTILE = .20
WIDTH = .40
SLOPE_LIMIT = np.tan(np.deg2rad(25.))
FORWARD_NEIGHBORS = [d for d in product((-1, 0, 1), repeat=3) if d > (0, 0, 0)]


def ground_cells(points):
    cells = np.floor(points[:, :2])
    order = np.lexsort((points[:, 2], cells[:, 1], cells[:, 0]))
    first = np.r_[True, np.any(np.diff(cells[order], axis=0) != 0, axis=1)]
    return points[order[first]] if len(order) else points


def quantile_plane(points, tau=QUANTILE):
    selected = ground_cells(points)
    if len(selected) < 3:
        return np.full(3, np.nan)
    xy = selected[:, :2]
    origin = xy.mean(axis=0)
    design = np.c_[xy - origin, np.ones(len(xy))]
    if np.linalg.matrix_rank(design) < 3:
        return np.full(3, np.nan)
    # The equality multipliers of the box-constrained dual recover the three plane coefficients.
    with catch_warnings():
        filterwarnings("ignore", message="Unrecognized options detected.*threads", category=OptimizeWarning)
        sol = linprog(-selected[:, 2], A_eq=design.T, b_eq=np.zeros(3),
                      bounds=(tau - 1., tau), method="highs-ds", options={"threads": 1})
    if not sol.success:
        raise RuntimeError(f"Quantile ground solve failed: {sol.message}")
    plane = -sol.eqlin.marginals
    plane[2] -= origin @ plane[:2]
    return plane if np.linalg.norm(plane[:2]) <= SLOPE_LIMIT else np.full(3, np.nan)


def voxel_components(points, lookup, width=WIDTH):
    """Return component labels for sampled points and lookup points in occupied cells."""
    voxels = np.floor(points / width).astype(np.int64)
    lower = voxels.min(axis=0)
    voxels -= lower
    shape = voxels.max(axis=0) + 1
    stride = np.array([int(shape[1]) * int(shape[2]), int(shape[2]), 1], dtype=np.int64)
    assert int(shape[0]) * int(stride[0]) <= np.iinfo(np.int64).max
    cells, reverse = np.unique(voxels @ stride, return_inverse=True)
    occupied = np.c_[cells // stride[0], cells // stride[1] % shape[1], cells % shape[2]]

    def match(query):
        valid = np.all((query >= 0) & (query < shape), axis=1)
        key = query[valid] @ stride
        index = np.minimum(np.searchsorted(cells, key), len(cells) - 1)
        found = cells[index] == key
        return np.flatnonzero(valid)[found], index[found]

    adjacent = [match(occupied + offset) for offset in FORWARD_NEIGHBORS]
    sources, targets = map(np.concatenate, zip(*adjacent, strict=True))
    graph = coo_matrix((np.ones(len(sources), dtype=np.uint8), (sources, targets)),
                       shape=(len(cells), len(cells))).tocsr()
    count, labels = connected_components(graph, directed=False)
    ids, index = match(np.floor(lookup / width).astype(np.int64) - lower)
    associated = np.full(len(lookup), -1, dtype=np.int64)
    associated[ids] = labels[index]
    return count, labels[reverse], associated


def ranked_voxels(sample, ground, _scales, returns, inside, selection):
    points = sample[sample[:, 2] - sample[:, :2] @ ground[:2] - ground[2] > .20]
    if len(points) < 9 or not np.any(inside):
        return []
    n = len(returns)
    query = returns if selection is None else np.concatenate((returns, selection))
    count, labels, associated = voxel_components(points, query)

    def totals(ids):
        return np.bincount(ids[ids >= 0], minlength=count)

    scene = associated[:len(inside)]
    exposure = totals(scene)
    hits = totals(scene[inside])
    central = totals(associated[len(inside):n])
    eligible = np.flatnonzero((totals(labels) >= 8) & (central >= MIN_RETURNS) & (hits > 0))
    scores = hits[eligible].astype(float)**2 / exposure[eligible]
    top = eligible[np.argsort(-scores, kind="stable")[:3]]
    held = None if selection is None else associated[n:]
    return [Region(points[labels == j], ground, None if held is None else held == j) for j in top]


@contextmanager
def replace(arm):
    if arm == "quantile_ground":
        with patch.object(shared.g.regions, "terrain", quantile_plane):
            yield
    elif arm == "voxel_binding":
        with patch.object(shared, "ranked_tree", ranked_voxels):
            yield
    else:
        raise ValueError(arm)


def prepared_pool(frame, replies):
    counts = dict(terrain_calls=0, valid_terrain_calls=0, binder_calls=0, nonempty_bindings=0)
    estimate, bind = shared.g.regions.terrain, shared.ranked_tree

    def plane(points):
        counts["terrain_calls"] += 1
        value = estimate(points)
        counts["valid_terrain_calls"] += int(np.isfinite(value).all())
        return value

    def regions(*args):
        counts["binder_calls"] += 1
        result = bind(*args)
        counts["nonempty_bindings"] += int(bool(result))
        return result

    with ExitStack() as scope:
        scope.enter_context(patch.object(shared.g.regions, "terrain", plane))
        scope.enter_context(patch.object(shared, "ranked_tree", regions))
        boxes, context, base, stats = shared.pool(frame, replies, arm="extent")
    return boxes, context, base, stats | counts


def pool(frame, replies, *, arm):
    with replace(arm):
        return prepared_pool(frame, replies)
