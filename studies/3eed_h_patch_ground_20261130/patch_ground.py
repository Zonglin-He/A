"""A dense ground patch field derived from positive Qwen marks and LiDAR background."""
import numpy as np

from evidence_pool import Evidence
from patch_geometry import PatchEvidence, weighted_terrain

GROUND_TOLERANCE = .20


def patch_ground_mask(grid, lowest, lowest_patches, geometric_plane):
    if not len(grid.marks):
        return None
    marks = np.unique(grid.indices(grid.marks * grid.size / 1000))
    features = grid.features / np.maximum(1e-8, np.linalg.norm(grid.features, axis=1, keepdims=True))
    affinity = (features @ features[marks].T).max(axis=1)
    selected = affinity >= np.median(affinity)
    if len(lowest) and np.isfinite(geometric_plane).all():
        height = lowest[:, 2] - lowest[:, :2] @ geometric_plane[:2] - geometric_plane[2]
        elevated = np.setdiff1d(np.unique(lowest_patches[height > 3*GROUND_TOLERANCE]), marks)
        if len(elevated):
            prototype = features[elevated].mean(axis=0)
            prototype /= max(1e-8, np.linalg.norm(prototype))
            selected &= affinity > features @ prototype
    selected[marks] = True
    return selected


class PatchGroundEvidence(PatchEvidence):
    def __init__(self, frame, grid):
        super().__init__(frame, grid, semantic_ground=True)
        self.ground_used_h1 = False
        self.patch_fraction = None
        self.projected_cell_support = 0

    def scene(self, spec, size, mode):
        key = "dense-patch-ground", mode
        if key in self.geometry:
            return self.geometry[key]
        sample, geometric_plane = Evidence.scene(self, spec, size, mode)
        plane = None
        if len(sample) >= 12 and len(self.grid.marks):
            projected = self.g.project_model_points(sample, spec, size)
            visible = projected["in_image"]
            indices = self.grid.indices(projected["uv"][visible])

            # Use the same lowest 1-metre cells as the underlying terrain solver.
            cells = np.floor(sample[:, :2]).astype(int)
            order = np.lexsort((sample[:, 2], cells[:, 1], cells[:, 0]))
            bottom = order[np.r_[True, (np.diff(cells[order], axis=0) != 0).any(axis=1)]]
            visible_bottom = bottom[visible[bottom]]
            patch_ids = np.full(len(sample), -1, dtype=int)
            patch_ids[visible] = indices

            mask = patch_ground_mask(self.grid, sample[visible_bottom], patch_ids[visible_bottom], geometric_plane)
            weights = np.zeros(len(sample))
            weights[visible] = mask[indices]
            self.patch_fraction = float(mask.mean())
            self.projected_cell_support = int(weights[bottom].sum())
            plane = weighted_terrain(sample, weights)
        if plane is None:
            self.geometry[key] = super().scene(spec, size, mode)
        else:
            self.ground_used_h1 = True
            self.geometry[key] = sample, plane
        return self.geometry[key]
