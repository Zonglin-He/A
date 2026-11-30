"""Lift only Qwen-marked LiDAR returns and recover ground height locally."""
from functools import cached_property
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from patch_geometry import PatchEvidence

NEIGHBORS = 5
MAX_RADIUS_M = 3.
TOLERANCE_M = .20


class GroundHeight:
    def __init__(self, ground_points, scene_sample, fit_plane):
        self.points = ground_points
        self.tree = cKDTree(ground_points[:, :2]) if len(ground_points) >= NEIGHBORS else None
        self.sample = scene_sample
        self.fit_plane = fit_plane
        self.plane_fits = 0

    @cached_property
    def plane(self):
        self.plane_fits += 1
        return self.fit_plane(self.sample) if len(self.sample) >= 12 else np.full(3, np.nan)

    def at(self, xy):
        """Return ground heights and a mask of sites using the local estimate."""
        xy = np.reshape(xy, (-1,2))
        z = np.empty(len(xy))
        local = np.zeros(len(xy), dtype=bool)
        if self.tree is not None and len(xy):
            distance, nearest = self.tree.query(xy,k=NEIGHBORS,distance_upper_bound=MAX_RADIUS_M)
            close = np.flatnonzero(np.isfinite(distance[:,-1]))
            heights = self.points[nearest[close],2]
            median = np.median(heights,axis=1)
            mad = np.median(abs(heights-median[:,None]),axis=1)
            reliable = mad <= TOLERANCE_M
            local[close[reliable]] = True
            z[close[reliable]] = median[reliable]
        if (~local).any():
            plane = self.plane
            z[~local] = xy[~local] @ plane[:2] + plane[2]
        return z,local


class SeedEvidence(PatchEvidence):
    """Change only the ground interface while keeping F6 support and box operators."""
    def __init__(self, frame, grid):
        super().__init__(frame,grid,semantic_ground=False)
        self.ground = None
        self.audit = dict(points=0,patches=0,hit_patches=0,local_fg_sites=0,fg_sites=0,local_anchors=0,anchors=0,plane_fits=0)

    def raw_data(self, spec, size):
        if not self.raw:
            uv,cloud = self.g.raw_returns(self.frame,spec,size)
            self.raw.update(uv=uv,cloud=cloud,transform=np.linalg.inv(self.g.model_to_camera_matrix(spec)))
        return self.raw["uv"],self.raw["cloud"]

    def ground_scene(self, spec, size):
        from region_depth import model_sample

        if self.ground is not None:
            return self.ground
        sample = model_sample(self.frame)
        uv,cloud = self.raw_data(spec,size)
        marked = np.unique(self.grid.indices(self.grid.marks*self.grid.size/1000))
        patch_ids = self.grid.indices(uv)
        select = np.isin(patch_ids,marked)
        points = self.g.rigid_xyz(cloud[select],self.raw["transform"])
        self.audit.update(points=len(points),patches=len(marked),hit_patches=len(np.unique(patch_ids[select])))
        self.ground = GroundHeight(points,sample,self.g.regions.terrain)
        return self.ground

    def foreground(self, xyz, ground, cut):
        heights,local = ground.at(xyz[:,:2])
        self.audit["local_fg_sites"] += int(local.sum())
        self.audit["fg_sites"] += len(local)
        return xyz[:,2]-heights > cut

    def hierarchy(self, frame, spec, size, window, *, side, mode, audit):
        from cray_simple import MIN_RETURNS
        from recovery_tree import ranked_tree

        assert side is None and mode == "C" and not audit
        uv,cloud = self.raw_data(spec,size)
        inside = self.g.inside(uv,window)
        central = self.g.inside(uv,window,.5)
        if central.sum() < MIN_RETURNS:
            return
        ground = self.ground_scene(spec,size)
        sample = ground.sample
        foreground = self.foreground(sample,ground,TOLERANCE_M)
        selection = cloud[inside]
        fit_returns = self.g.rigid_xyz(np.concatenate((cloud,cloud[central])),self.raw["transform"])
        held_returns = self.g.rigid_xyz(selection,self.raw["transform"])
        projected = self.g.project_model_points(sample,spec,size)
        visible = projected["in_image"]
        patch_ids = np.full(len(sample),-1,dtype=int)
        patch_ids[visible] = self.grid.indices(projected["uv"][visible])
        for region in ranked_tree(sample,ground,None,fit_returns,inside,held_returns,
                                  grid=self.grid,patch_ids=patch_ids,foreground_mask=foreground):
            yield region.points,region.ground,selection[region.selection],cloud[:0]

    def depth(self, frame, spec, size, window, span, *, side, mode, audit, minimum, ground_cut):
        import binding
        from lean import depth_windows

        assert side is None and mode == "C" and not audit
        uv,cloud = self.raw_data(spec,size)
        window_cloud = cloud[self.g.inside(uv,window)]
        if len(window_cloud) < minimum:
            return
        ground = self.ground_scene(spec,size)
        xyz = self.g.rigid_xyz(window_cloud,self.raw["transform"])
        foreground = self.foreground(xyz,ground,ground_cut)
        width = .8*span
        with patch.object(binding,"MIN_SUPPORT",minimum):
            for indices,start in depth_windows(window_cloud[foreground,2],width):
                selection = (window_cloud[:,2] >= start) & (window_cloud[:,2] <= start+width)
                yield xyz[foreground][indices],ground,window_cloud[selection],cloud[:0]

    def generate(self, reply, arm):
        import extent_core
        import lean

        heading, pose = extent_core.pca_heading,lean.pose_box
        def horizontal_heading(points, ground, prior):
            # In F6, the yaw and horizontal dimension ordering depend only on XY.
            return heading(points,np.full(3,np.nan),prior)

        def local_pose(points, ground, prior, yaw, eye):
            box = pose(points,None,prior,yaw,eye)
            z,local = ground.at(box[:2])
            if np.isfinite(z[0]):
                box[2] = min(points[:,2].min(),z[0])+box[5]/2
            self.audit["anchors"] += 1
            self.audit["local_anchors"] += int(local[0])
            return box

        with patch.object(extent_core,"pca_heading",horizontal_heading),patch.object(lean,"pose_box",local_pose):
            result = super().generate(reply,arm)
        if self.ground is not None:
            self.audit["plane_fits"] = self.ground.plane_fits
        return result
