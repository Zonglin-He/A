"""Expose competing regions of the same KDE used by the frozen P3 selector."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_no_ground_anchor_20261130"))
from p3_predict import bind
from p2_predict import six

MAX_REGIONS = 3


def competition(scene, world, original, plane):
    """Keep the original P3 support first, then at most two distinct KDE basins."""
    if len(original) == 0:
        return [], [], np.empty(0, dtype=int)
    roi = np.flatnonzero(((scene.uv >= scene.window[:2]) & (scene.uv <= scene.window[2:])).all(axis=1))
    ids = roi
    if plane is not None:
        xyz = world[ids]
        ids = ids[xyz[:, 2] > xyz[:, :2] @ plane[:2] + plane[2] + six.GROUND_CUT]
    depth = scene.rays[ids, 2]
    offset = ((scene.uv[ids] - (scene.window[:2] + scene.window[2:]) / 2)
              / ((scene.window[2:] - scene.window[:2]) / 2))
    weight = np.exp(-.5 * np.sum(offset ** 2, axis=1))
    q1, q3 = np.quantile(depth, [.25, .75])
    scale = min(float(np.std(depth)), float((q3 - q1) / 1.349))
    bandwidth = float(np.clip(.9 * scale * len(depth) ** (-.2), .10, .75))
    step = bandwidth / 4
    cells = np.floor((depth - depth.min()) / step).astype(int)
    smooth = six.gaussian_filter1d(np.bincount(cells, weights=weight), bandwidth / step, mode="constant")
    minima = six.find_peaks(-smooth)[0]
    # Padding permits a mode at either end of the depth range.
    peaks = six.find_peaks(np.r_[-np.inf, smooth, -np.inf])[0] - 1
    largest = int(smooth.argmax())
    candidates = []
    heights = []
    visited = set()
    for peak in [largest, *sorted(peaks, key=lambda i: (-smooth[i], i))]:
        below, above = minima[minima < peak], minima[minima > peak]
        left = int(below[-1]) if len(below) else -1
        right = int(above[0]) if len(above) else len(smooth)
        if (left, right) in visited:
            continue
        visited.add((left, right))
        members = np.flatnonzero((cells > left) & (cells <= right))
        if len(members) < six.MIN_POINTS:
            continue
        center = np.median(depth[members])
        distance = np.abs(depth[members] - center)
        core = members[distance <= max(bandwidth, 3 * 1.4826 * float(np.median(distance)))]
        keep = ids[core if len(core) >= six.MIN_POINTS else members]
        candidates.append(keep)
        heights.append(float(smooth[peak]))
        if len(candidates) == MAX_REGIONS:
            break
    assert candidates and np.array_equal(candidates[0], original)
    return candidates, heights, roi


def visual_cells(uv, size, shape):
    grid_size = np.asarray(shape[::-1])
    index = np.floor(uv / size * grid_size).astype(int).clip(0, grid_size - 1)
    return index[:, 1], index[:, 0]


def select(regions, heights, uv, image_size, conditional, neutral):
    """Combine a physical mode prior with patch evidence above the same-image neutral prompt."""
    assert conditional.shape == neutral.shape
    scores = []
    for region, peak in zip(regions, heights, strict=True):
        coords = visual_cells(uv[region], image_size, conditional.shape)
        normalized = np.log(np.maximum(conditional[coords], 1e-6))
        neutral_score = np.log(np.maximum(neutral[coords], 1e-6))
        scores.append(float(np.log(peak) + np.mean(normalized - neutral_score)))
    return int(np.argmax(scores)), scores
