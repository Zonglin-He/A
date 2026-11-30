"""Change camera return retention and evidence roles inside the registered F generator."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

STUDIES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIES/"3eed_lean_depth_fallback_20261130"))
from candidate_entry import pool as live_f
import matched

CONFIG = {
    "full": (None, "A"), "px1": (1, "A"), "px2": (2, "A"), "A": (4, "A"), "px8": (8, "A"),
    "B": (4, "B"), "C": (4, "C"), "D": (4, "D"),
}
NEW = tuple(a for a in CONFIG if a != "A")


def retained(g, uv, cloud, side):
    ids = np.arange(len(cloud))
    if side == 4:
        return g.z_buffer(uv, cloud, ids)[0]
    if side is None:
        return ids
    cells = (uv // side).astype(np.int64)
    order = np.lexsort((cloud[:, 2], cells[:, 1], cells[:, 0]))
    if not len(order):
        return order
    ordered = cells[order]
    return order[np.r_[True, (ordered[1:] != ordered[:-1]).any(1)]]


def masks(parts, mode):
    if mode == "A":
        return parts == 0, parts == 1, parts == 2
    if mode == "B":
        return parts == 0, parts != 0, np.zeros_like(parts, dtype=bool)
    if mode == "C":
        everything = np.ones_like(parts, dtype=bool)
        return everything, everything, np.zeros_like(parts, dtype=bool)
    shared = parts != 2
    return shared, shared, parts == 2


class Evidence:
    """Per-view cache. All geometry still uses the historical implementation."""
    def __init__(self, frame):
        from cray_simple import geometry as g

        self.g = g
        self.frame = frame
        self.raw = {}
        self.geometry = {}
        self.views = {}
        self.counts = {}

    def raw_data(self, spec, size):
        if not self.raw:
            uv, cloud = self.g.raw_returns(self.frame, spec, size)
            self.raw.update(uv=uv, cloud=cloud, cells=self.g.reserve((uv//4).astype(np.int64)),
                            transform=np.linalg.inv(self.g.model_to_camera_matrix(spec)))
        return self.raw["uv"], self.raw["cloud"]

    def scene(self, spec, size, mode):
        key = "A" if mode == "B" else mode
        if key not in self.geometry:
            owner = sys.modules[self.g.fit_sample.__module__]
            def withheld(points, specification, image_size):
                if key == "C":
                    return np.zeros(len(points), bool)
                proj = owner.project_model_points(points, specification, image_size)
                out = np.zeros(len(points), bool)
                visible = proj["in_image"]
                parts = self.g.reserve((proj["uv"][visible]//4).astype(np.int64))
                out[visible] = parts == 2
                return out
            if key == "A":
                sample, proof = self.g.fit_sample(self.frame, spec, size)
            else:
                with patch.object(owner,"held_mask",withheld):
                    sample, proof = self.g.fit_sample(self.frame, spec, size)
            assert proof["retained_withheld_raw"] == 0
            ground = self.g.regions.terrain(sample) if len(sample) >= 12 else np.full(3, np.nan)
            self.geometry[key] = sample, ground
        return self.geometry[key]

    def observations(self, spec, size, window, side, mode):
        key = side, mode
        if key in self.views:
            return self.views[key]
        uv, cloud = self.raw_data(spec, size)
        ids = retained(self.g, uv, cloud, side)
        fit, select, audit = masks(self.raw["cells"][ids], mode)
        inside = self.g.inside(uv[ids], window)
        central = fit & self.g.inside(uv[ids], window, .5)
        self.counts[key] = dict(projected=len(cloud), retained=len(ids), window=int(inside.sum()),
                                fit=int((fit&inside).sum()), selection=int((select&inside).sum()),
                                audit=int((audit&inside).sum()), shared=int((fit&select&inside).sum()))
        value = cloud, ids, fit, select, audit, inside, central
        self.views[key] = value
        return value

    def hierarchy(self, frame, spec, size, window, *, side, mode, audit):
        from cray_simple import MIN_RETURNS
        from hierarchy import ranked_tree

        cloud, ids, fit, select, held_mask, inside, central = self.observations(spec,size,window,side,mode)
        if np.count_nonzero(central) < MIN_RETURNS:
            return
        sample, ground = self.scene(spec,size,mode)
        if not np.isfinite(ground).all():
            return
        select = cloud[ids[inside & select]]
        held = cloud[ids[inside & held_mask]] if audit else cloud[:0]
        cast = self.raw["transform"]
        fit_returns = self.g.rigid_xyz(cloud[ids[np.r_[np.flatnonzero(fit),np.flatnonzero(central)]]], cast)
        held_returns = self.g.rigid_xyz(np.concatenate((select,held)), cast)
        for r in ranked_tree(sample,ground,None,fit_returns,inside[fit],held_returns):
            mask = r.selection
            yield r.points,r.ground,select[mask[:len(select)]],held[mask[len(select):]]

    def depth(self, frame, spec, size, window, span, *, side, mode, audit, minimum, ground_cut):
        from lean import depth_windows
        import binding

        cloud, ids, fit, select, held, inside, _ = self.observations(spec,size,window,side,mode)
        fit, select, held = (cloud[ids[inside & v]] for v in (fit,select,held))
        if len(fit)<minimum:
            return
        _, ground = self.scene(spec,size,mode)
        if not np.isfinite(ground).all():
            return
        xyz = self.g.rigid_xyz(fit,self.raw["transform"])
        foreground = xyz[:,2]-xyz[:,:2]@ground[:2]-ground[2]>ground_cut
        if not audit:
            held = held[:0]
        with patch.object(binding,"MIN_SUPPORT",minimum):
            for indices,start in depth_windows(fit[foreground,2],.8*span):
                def in_depth(rays):
                    return rays[(rays[:,2]>=start)&(rays[:,2]<=start+.8*span)]
                yield xyz[foreground][indices],ground,in_depth(select),in_depth(held)

    def pool(self,replies,key,*,audit=False):
        from functools import partial
        import spatial
        import param_calibration

        side,mode = CONFIG[key]
        with patch.object(spatial,"hierarchical_support",partial(self.hierarchy,side=side,mode=mode)), \
             patch.object(param_calibration,"support",partial(self.depth,side=side,mode=mode,audit=audit)):
            boxes,case,route,counts = live_f(self.frame,replies,depth_fallback=True,audit=audit)
        return boxes,case,route,counts,self.counts.get((side,mode),{})
