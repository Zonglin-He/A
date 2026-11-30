"""Align the full frozen Qwen cuboid to a bounded set of LiDAR-supported centers."""
from dataclasses import dataclass

import numpy as np

MAX_SEEDS = 3
MIN_SUPPORT = 5
STEP_FRACTION = .25


@dataclass(frozen=True)
class Template:
    center: np.ndarray
    selection: np.ndarray
    support: float
    ray_agreement: float
    image_iou: float
    utility: float
    seed: int
    move: int


def proposal_centers(rays, seeds, rotation, dims):
    """Construct one box-frame median and six axial translations for each seed."""
    local = rays @ rotation
    bases = np.array([np.median(local[ids], axis=0) for ids in seeds])
    axes = np.diag(dims * STEP_FRACTION)
    directions = np.vstack((np.zeros((1, 3)), axes, -axes))
    return (bases[:, None] + directions[None]) @ rotation.T


def select_templates(rays, seeds, dims, rotation, scene):
    from geometry import SIGNS
    from search import image_overlap, slab_entries

    centers = proposal_centers(rays, seeds, rotation, dims)
    count, moves = centers.shape[:2]
    flat = centers.reshape(-1, 3)
    offsets = (SIGNS * dims) @ rotation.T
    agreement_2d = image_overlap(flat, offsets, scene.window, scene.spec, np.eye(4), scene.size)
    local_rays = rays @ rotation
    local_centers = flat @ rotation
    member = np.ones((len(flat), len(rays)), dtype=bool)
    for j in range(3):
        member &= abs(local_rays[:, j] - local_centers[:, j, None]) <= dims[j]/2 + 1e-8
    counts = member.sum(axis=1)
    cap = max(.1, .5 * min(scene.prior[:2]))
    plausible = np.flatnonzero((counts >= MIN_SUPPORT) & (agreement_2d > 0))
    grid = [None] * len(flat)
    if len(plausible):
        direction = rays / rays[:, 2:3]
        entry = slab_entries(flat[plausible], dims, rotation, np.zeros(3), direction)
        hit = entry > 0
        score = np.where(hit, np.maximum(0., 1 - abs(entry - rays[:, 2]) / cap), 0.)
        hit_count = hit.sum(axis=1)
        ray_score = np.divide(score.sum(axis=1), hit_count,
                              where=hit_count > 0, out=np.zeros(len(plausible)))
        for idx, agreement in zip(plausible, ray_score, strict=True):
            support = float(counts[idx] / len(rays))
            image = float(agreement_2d[idx])
            agree = float(agreement)
            utility = support * agree * image
            if utility > 0:
                grid[idx] = Template(flat[idx], member[idx], support, agree, image, utility,
                                     int(idx // moves), int(idx % moves))
    # The seeds are ordered by original D4 count, the unshifted center precedes its offsets.
    bundles = [grid[i * moves:(i+1) * moves] for i in range(count)]
    def use_best(choices):
        return max((x for x in choices if x is not None), key=lambda x: x.utility, default=None)

    nominal = use_best([c[0] for c in bundles])
    refined_by_seed = [use_best(c) for c in bundles]
    refined = use_best(refined_by_seed)
    return nominal, refined, refined_by_seed, len(flat), sum(x is not None for x in grid)
