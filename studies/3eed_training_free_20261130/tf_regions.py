"""Select connected 3D regions by their counts of associated image returns."""
from dataclasses import dataclass
import heapq

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree

@dataclass(frozen=True)
class Region:
    points: np.ndarray
    associated: np.ndarray
    score: float


def ranked_tree(sample, returns, inside, foreground_mask, *, maximum):
    """Use the original connectivity with geometry-only edge weights."""
    from cray_simple import MIN_RETURNS

    foreground = np.flatnonzero(foreground_mask)
    n = len(foreground)
    if n < 9 or not inside.any():
        return []
    xyz = sample[foreground]
    distances, neighbors = cKDTree(xyz).query(xyz, k=9)
    u = np.repeat(np.arange(n), 8)
    v = neighbors[:, 1:].ravel()
    weights = np.maximum.reduce((distances[:, 1:].ravel(), distances[u, 4], distances[v, 4]))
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
                if len(top) < maximum:
                    heapq.heappush(top, candidate)
                else:
                    heapq.heappushpop(top, candidate)
        start = end

    regions = []
    for score, identifier, weight in sorted(top, reverse=True):
        stack, members = [-identifier], []
        while stack:
            idx = stack.pop()
            if idx < n:
                members.append(foreground[idx])
            else:
                stack.extend(children[idx - n])
        members = np.sort(members)
        associated = np.flatnonzero((distance[:scene_n] <= weight) & np.isin(nearest[:scene_n], members))
        # Both score counts and fitted rays refer to real calibrated returns.
        assert score == np.count_nonzero(inside[associated])**2 / len(associated)
        regions.append(Region(sample[members], associated, score))
    return regions
