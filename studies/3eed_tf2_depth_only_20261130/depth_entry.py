"""Use one prior-width depth window with the existing TF2 box operators."""
from dataclasses import replace

import numpy as np

from seed_ground import GroundHeight, SeedEvidence

UNKNOWN_PLANE = np.full(3,np.nan)
UNKNOWN_PLANE.setflags(write=False)


class LocalGroundHeight(GroundHeight):
    @property
    def plane(self):
        # The frozen ground reader leaves uncovered values unknown in this arm.
        return UNKNOWN_PLANE


class LocalEvidence(SeedEvidence):
    def ground_scene(self, spec, size):
        if self.ground is None:
            uv,cloud = self.raw_data(spec,size)
            marks = np.unique(self.grid.indices(self.grid.marks*self.grid.size/1000))
            selected = np.isin(self.grid.indices(uv),marks)
            points = self.g.rigid_xyz(cloud[selected],self.raw["transform"])
            self.audit["points"] = len(points)
            self.ground = LocalGroundHeight(points,np.empty((0,3)),None)
        return self.ground

    def foreground(self, xyz, ground, cut):
        height,local = ground.at(xyz[:,:2])
        self.audit["local_fg_sites"] += int(local.sum())
        self.audit["fg_sites"] += len(local)
        return ~local | (xyz[:,2]-height > cut)


def prepare(frame,replies,grid):
    """Build TF2's calibrated context before any object-binding operation."""
    from cray_simple import geometry as g
    from geometry import cook_rotation
    from live_2d import visible_rectangle
    from training_free_entry import Scene

    if replies is None or replies["3d"]["value"] is None:
        return None,None
    raw = np.asarray(replies["3d"]["value"],dtype=float)
    spec,size,transform = g.camera(frame)
    model_camera = g.model_to_camera_matrix(spec)
    inverse_camera = np.linalg.inv(model_camera)
    upright,rotation = g.to_sensor(raw,transform)
    vertical = int(abs(rotation[2]).argmax())
    prior = np.r_[np.sort(np.delete(raw[3:6],vertical))[::-1],raw[3+vertical]]
    yaw = float(upright[6])
    if frame["target"]=="waymo":
        yaw += np.deg2rad(g.WAYMO_ANGLES[frame["suffix"]])
    pixels = replies["2d"]["value"]
    window = None if pixels is None else visible_rectangle(np.asarray(pixels)*np.tile(size,2)/1000.,size)
    evidence = SeedEvidence(frame,grid)
    uv,rays = (np.empty((0,2)),np.empty((0,3))) if window is None else evidence.raw_data(spec,size)
    base = Scene(spec,size,transform,np.linalg.inv(transform)@model_camera,inverse_camera[:3,3],
                 prior,upright,yaw,evidence,"qwen_fallback",window,uv,rays,[])
    return base,abs(cook_rotation(raw)[2])@raw[3:6]


def fallback(box,route):
    return dict(box=box,candidate_count=int(box is not None),selected=0,readout=route,extent_corrected=False,
                ground_fits=0,checked_sites=0,local_sites=0,local_anchors=0,support=0)


def choose(scene,span):
    from training_free_entry import depth_regions,fit_region

    if scene.window is None:
        return fallback(scene.fallback[0],scene.route)
    evidence = scene.evidence
    regions = depth_regions(evidence,scene.spec,scene.size,scene.window,span,1)
    if regions:
        region, = regions
        fit = fit_region(scene,region)
        result = dict(box=fit["box"],candidate_count=fit["candidates"],selected=fit["selected"],readout="depth_only",
                      extent_corrected=fit["box"]!=fit["reference"],local_anchors=fit["local_anchors"],
                      support=len(region.associated))
    else:
        result = fallback(scene.fallback[0],scene.route)
    result.update(ground_fits=evidence.ground.plane_fits if evidence.ground is not None else 0,
                  checked_sites=evidence.audit["fg_sites"],local_sites=evidence.audit["local_fg_sites"])
    return result


def predict_pair(frame,replies,grid):
    scene,span = prepare(frame,replies,grid)
    if scene is None:
        return {arm:fallback(None,"missing_3d") for arm in ("D1","D2")}
    local = LocalEvidence(frame,grid)
    local.raw = scene.evidence.raw
    results = {"D1":choose(scene,span),"D2":choose(replace(scene,evidence=local),span)}
    assert results["D2"]["ground_fits"]==0
    return results
