"""Frozen 8-NN hierarchy with optional premerge patch compatibility on edges."""
import heapq

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree

from cray_simple import MIN_RETURNS
from extent_core import Region


def ranked_tree(sample, ground, _scales, returns, inside, selection, *, grid, patch_ids):
    foreground = np.flatnonzero(sample[:, 2] - sample[:, :2] @ ground[:2] - ground[2] > .20)
    n = len(foreground)
    if n < 9 or not inside.any():
        return []
    xyz = sample[foreground]
    distances, neighbors = cKDTree(xyz).query(xyz, k=9)
    u = np.repeat(np.arange(n), 8)
    v = neighbors[:, 1:].ravel()
    weights = np.maximum.reduce((distances[:, 1:].ravel(), distances[u, 4], distances[v, 4]))
    weights *= grid.edge_multiplier(patch_ids[foreground[u]], patch_ids[foreground[v]])
    # The minimum spanning forest preserves every threshold component of the input graph.
    forest = minimum_spanning_tree(coo_matrix((weights, (u, v)), shape=(n, n)).tocsr()).tocoo()
    order = np.lexsort((forest.col, forest.row, forest.data))
    src, dst, weights = forest.row[order], forest.col[order], forest.data[order]
    if not len(weights):
        return []

    distance, nearest = cKDTree(sample).query(returns)
    leaf = np.full(len(sample), -1, int)
    leaf[foreground] = np.arange(n)
    contacts = np.flatnonzero(leaf[nearest] >= 0)
    contacts = contacts[np.argsort(distance[contacts], kind="stable")]
    arrival = np.searchsorted(distance[contacts], weights, side="right")
    leaves = leaf[nearest[contacts]]
    scene_n = len(inside)
    hit = np.r_[inside, np.zeros(len(returns) - scene_n, bool)]

    parent = list(range(n))
    size, exposure, hits, centers = [1] * n, [0] * n, [0] * n, [0] * n
    node = list(range(n))
    children = []
    top = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    start = seen = 0
    ends = np.r_[np.flatnonzero(weights[1:] != weights[:-1]) + 1, len(weights)]
    for end in ends:
        for j in range(seen, arrival[start]):
            root = find(int(leaves[j]))
            i = contacts[j]
            exposure[root] += i < scene_n
            hits[root] += bool(hit[i])
            centers[root] += i >= scene_n
        seen = arrival[start]
        merged = []
        for i in range(start, end):
            a, b = find(int(src[i])), find(int(dst[i]))
            if a == b:
                continue
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            exposure[a] += exposure[b]
            hits[a] += hits[b]
            centers[a] += centers[b]
            children.append((node[a], node[b]))
            node[a] = n + len(children) - 1
            merged.append(a)
        weight = float(weights[start])
        for root in sorted({find(a) for a in merged}):
            if size[root] >= 8 and centers[root] >= MIN_RETURNS and hits[root]:
                candidate = (float(hits[root]) ** 2 / exposure[root], -node[root], weight)
                if len(top) < 3:
                    heapq.heappush(top, candidate)
                else:
                    heapq.heappushpop(top, candidate)
        start = end

    if selection is not None:
        held_distance, held_nearest = cKDTree(sample).query(selection)
    regions = []
    for _, identifier, weight in sorted(top, reverse=True):
        stack, members = [-identifier], []
        while stack:
            idx = stack.pop()
            if idx < n:
                members.append(foreground[idx])
            else:
                stack.extend(children[idx - n])
        members = np.sort(members)
        held = None if selection is None else (
            (held_distance <= weight) & np.isin(held_nearest, members))
        regions.append(Region(sample[members], ground, held))
    return regions
