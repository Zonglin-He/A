"""Compare count and ground-weighted depth windows over identical LiDAR returns."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3eed_tf2_semantic_ground_20261130"))
import run as d3

from depth_entry import LocalGroundHeight, fallback, prepare
from tf_regions import Region
from training_free_entry import fit_region

MIN_SUPPORT = 5
WIDTH_FACTOR = .8
D5_LAMBDA = .5


def best_windows(depths, marked, width):
    """Return original indices of admissible count and weighted winners."""
    order = np.argsort(depths, kind="stable")
    depths = depths[order]
    marked = marked[order]
    # Multiply by two so .5 and 1 weights accumulate as exact integers.
    prefix = np.r_[0, np.cumsum(2 - int(2 * D5_LAMBDA) * marked, dtype=np.int64)]
    best_count = MIN_SUPPORT - 1
    best_weight = 0
    best_soft = None
    best_uniform = None
    right = 0
    for left, start in enumerate(depths):
        while right < len(depths) and depths[right] <= start + width:
            right += 1
        count = right - left
        if count < MIN_SUPPORT:
            continue
        if count > best_count:
            best_count = count
            best_uniform = (left, right)
        weight = prefix[right] - prefix[left]
        if weight > best_weight:
            best_weight = weight
            best_soft = (left, right)
    if best_uniform is None:
        return None, None
    return order[slice(*best_uniform)], order[slice(*best_soft)]


def predict_windows(frame, reply, grid, mask):
    scene, span = prepare(frame, reply, grid)
    if scene is None or scene.window is None:
        box = None if scene is None else scene.fallback[0]
        route = "missing_3d" if scene is None else scene.route
        return {arm: fallback(box, route) for arm in ("D4", "D5")}, False, 0

    evidence = scene.evidence
    indices = np.flatnonzero(evidence.g.inside(scene.uv, scene.window))
    if len(indices) < MIN_SUPPORT:
        return {arm: fallback(scene.fallback[0], scene.route) for arm in ("D4", "D5")}, False, 0

    marked = mask[grid.indices(scene.uv[indices])]
    d4, d5 = best_windows(scene.rays[indices, 2], marked, WIDTH_FACTOR * span)
    if d4 is None:
        out = {arm: fallback(scene.fallback[0], scene.route) for arm in ("D4", "D5")}
        for item in out.values():
            item["checked_sites"] = len(indices)
        return out, False, int(marked.sum())

    evidence.ground = LocalGroundHeight(np.empty((0, 3)), np.empty((0, 3)), None)
    xyz = evidence.g.rigid_xyz(scene.rays[indices], evidence.raw["transform"])

    def fitted(chosen):
        # All selected returns reach fitting, including ground-marked ones.
        region = Region(xyz[chosen], indices[chosen], float(len(chosen)))
        fit = fit_region(scene, region)
        assert fit["local_anchors"] == evidence.ground.plane_fits == 0
        return dict(box=fit["box"], candidate_count=fit["candidates"], selected=fit["selected"],
                    readout="depth_only", extent_corrected=fit["box"] != fit["reference"],
                    local_anchors=0, ground_fits=0, checked_sites=len(indices), local_sites=0,
                    support=len(chosen), marked_support=int(marked[chosen].sum()))

    changed = not np.array_equal(d4, d5)
    uniform = fitted(d4)
    weighted = fitted(d5) if changed else uniform
    return dict(D4=uniform, D5=weighted), changed, int(marked.sum())
