"""Two frozen-generator ablations with one interval per region and heading."""
from dataclasses import dataclass
from math import pi

import numpy as np

from cray_simple import FOUR_SCALES, MIN_RETURNS, a_box, complete_h, geometry as g, pose_box
from extent_attention_entry import first_hits_match, sample_rows
from extent_core import box_key, pca_heading
from hierarchy import ranked_tree
from live_2d import live, visible_rectangle
from physical_readout import anchored
from unified import project


@dataclass
class Scan:
    frame: dict
    spec: object
    size: tuple
    transform: np.ndarray
    camera: np.ndarray
    window: np.ndarray
    rectangle: np.ndarray | None
    uv: np.ndarray
    returns: np.ndarray
    central: np.ndarray
    picks: np.ndarray
    selected: np.ndarray
    held: np.ndarray
    fit_xyz: np.ndarray
    fit_window: np.ndarray
    ray_xyz: np.ndarray

    @property
    def inverse(self):
        return np.linalg.inv(self.transform)

    def support(self, points):
        return g.rigid_xyz(points,self.inverse@self.camera)


def observe(frame,spec,size,transform,pixels):
    uv,returns=g.raw_returns(frame,spec,size)
    window=np.asarray(pixels,float)*np.tile(size,2)/1000.
    central,cells=g.z_buffer(uv,returns,np.flatnonzero(g.inside(uv,window,.5)))
    central=central[g.reserve(cells)==0]
    picks,cells=g.z_buffer(uv,returns,np.arange(len(uv)))
    parts=g.reserve(cells)
    inside=g.inside(uv[picks],window)
    selected,held=(picks[(parts==p)&inside] for p in (1,2))
    camera=g.model_to_camera_matrix(spec)
    ids=picks[parts==0]
    return Scan(frame,spec,size,transform,camera,window,visible_rectangle(window,size),
                uv,returns,central,picks,selected,held,
                g.rigid_xyz(returns[np.r_[ids,central]],np.linalg.inv(camera)),
                inside[parts==0],g.rigid_xyz(returns[np.r_[selected,held]],np.linalg.inv(camera)))


def bind(scan, *, isolated):
    if len(scan.central)<MIN_RETURNS:
        return []
    if isolated:
        sample,_=g.fit_sample(scan.frame,scan.spec,scan.size)
        rays=scan.ray_xyz
    else:
        sample=g.model_sample(scan.frame)
        rays=None
    if len(sample)<9:
        return []
    terrain=g.regions.terrain(sample)
    return ranked_tree(sample,terrain,FOUR_SCALES,scan.fit_xyz,scan.fit_window,rays)


def partition_for(scan,region):
    k=len(scan.selected)
    mask=region.selection
    return scan.returns[scan.selected[mask[:k]]],scan.returns[scan.held[mask[k:]]]


def fallback_rays(scan,captured,dimensions):
    empty=np.empty((0,3))
    measured=empty if captured is None else scan.support(captured)
    idx,cells=g.z_buffer(scan.uv,scan.returns,np.flatnonzero(g.inside(scan.uv,scan.rectangle)))
    split=g.reserve(cells)
    if len(measured):
        depth=g.rigid_xyz(measured,scan.transform)[:,2]
    else:
        center=scan.returns[idx[g.inside(scan.uv[idx],scan.rectangle,.55)&(split==0)],2]
        depth=center if len(center) else scan.returns[idx,2]
    if not len(depth):
        return measured,empty
    close=abs(scan.returns[idx,2]-np.median(depth))<=max(.4,float(dimensions.max())*.75)
    if not len(measured):
        measured=g.rigid_xyz(scan.returns[idx[close&(split==0)]],scan.inverse)
    selected=sample_rows(scan.returns[idx[close&(split==1)]],128)
    return measured,selected


def construction_slots(scan, replies, raw, upright, dimensions, arm):
    if arm=="evidence":
        regions=bind(scan,isolated=True)
        if not regions:
            box=a_box(raw,scan.window,scan.central,scan.returns,scan.spec,scan.transform) if (
                len(scan.central)>=MIN_RETURNS) else upright
            return list(regions),box,[],("depth_only" if len(scan.central)>=MIN_RETURNS else "qwen_only")
        support=[(scan.support(r.points),*partition_for(scan,r)) for r in regions]
        return regions,None,support,"physical"

    regions, captured = [], None
    if live.vehicle_reply(replies["2d"]):
        tentative=bind(scan,isolated=True)
        if tentative:
            primary=tentative[0]
            captured=primary.points
            selected,held=partition_for(scan,primary)
            if len(selected)>=MIN_RETURNS:
                support=[(scan.support(primary.points),selected,held)]
                return tentative,None,support,"C_ray"
    regions=bind(scan,isolated=False)
    if regions:
        primary=regions[0]
        captured=primary.points
        init=g.sensor_frame_box(complete_h(primary.points,primary.ground,upright[3:6]),
                                scan.frame["target"],scan.frame["suffix"])
    else:
        init=a_box(raw,scan.window,scan.central,scan.returns,scan.spec,scan.transform)
    route="H" if regions else "A"
    if scan.rectangle is None:
        return regions,init,[],route
    measured,selected=fallback_rays(scan,captured,dimensions)
    return regions,init,[(sample_rows(measured,320),selected,np.empty((0,3)))],route


def metric_case(scan,measured,rays,dimensions,yaw):
    K,_,distortion,_=scan.spec.validated()
    return dict(transform=scan.transform,measured=measured,selection=rays,prior=dimensions,
                yaw=float(yaw),window=scan.rectangle,first_window=True,K=K,dist=distortion,size=scan.size)


def pool(frame,replies,*,arm,audit=False):
    assert arm in ("extent","evidence")
    stats=dict(intervals=0,ray_casts=0,selection_checks=0,rollbacks=0,
               audit_rays=0,audit_changes=0,audit_pairs=0)
    raw,pixels=(replies[k]["value"] for k in ("3d","2d"))
    if raw is None:
        return [None],None,{"readout":"missing_3d"},stats
    spec,size,transform=g.camera(frame)
    raw=np.asarray(raw,float)
    upright,rotation=g.to_sensor(raw,transform)
    if pixels is None:
        return [upright.tolist()],None,{"readout":"qwen_only"},stats
    vertical=int(np.argmax(np.abs(rotation[2])))
    dimensions=np.r_[np.sort(np.delete(raw[3:6],vertical))[::-1],raw[3+vertical]]
    scan=observe(frame,spec,size,transform,pixels)
    regions,initial,prepared,route=construction_slots(scan,replies,raw,upright,dimensions,arm)
    meta={"readout":route}
    if not prepared or (not regions and len(prepared[0][0])<3):
        assert initial is not None
        return [initial.tolist()],None,meta,stats
    primary=regions[0] if regions else None
    measured,rays,held=prepared[0]
    span=upright[3:6] if primary is not None else dimensions
    qwen=upright[6]
    target,suffix=frame["target"],frame["suffix"]
    if primary is not None:
        pca=pca_heading(primary.points,primary.ground,span)
        if target=="waymo":
            qwen+=np.deg2rad(g.WAYMO_ANGLES[suffix])
    else:
        q=measured[:,:2]-measured[:,:2].mean(0)
        _,vectors=np.linalg.eigh(q.T@q)
        pca=np.arctan2(vectors[1,-1],vectors[0,-1])
    eye=np.linalg.inv(scan.camera)[:3,3]
    seen={}
    audit_pairs=[]

    def add(box):
        seen.setdefault(box_key(box),box.tolist())

    def construct(region,yaw,observations,components):
        if region is None:
            ref=anchored(measured,scan.inverse[:3,3],initial[:3],span,yaw,0.)
        else:
            ref=g.sensor_frame_box(pose_box(region.points,region.ground,span,yaw,eye),target,suffix)
        if not components:
            add(ref)
            return
        cloud,selection,independent=observations
        interval=project(ref,cloud,selection,scan.transform,stats) if len(selection) else None
        if interval is None or interval.interval is None:
            add(ref)
            return
        stats["intervals"]+=1
        for extent in components:
            if extent == "reference":
                add(ref)
                continue
            box=interval.project(dimensions if extent=="prior" else np.zeros(3))
            if min(box[3:6])<=1.e-6:
                if extent=="prior":
                    add(ref)
                continue
            if not np.array_equal(box,ref):
                stats["ray_casts"]+=1
                stats["selection_checks"]+=1
                if not first_hits_match(interval.depth,live.first_depth(box,selection,transform)):
                    stats["rollbacks"]+=1
                    if extent=="prior":
                        add(ref)
                    continue
                if audit and len(independent):
                    audit_pairs.append((ref,box,independent))
            add(box)

    if initial is not None:
        add(initial)
    if scan.rectangle is None:
        if initial is None:
            construct(primary,pca,prepared[0],("prior",))
        return [next(iter(seen.values()))],None,meta,stats

    for yaw in (pca,qwen):
        construct(primary,yaw,prepared[0],("prior","minimum","reference"))
        construct(primary,yaw+pi/2,prepared[0],("prior",))
    for i,region in enumerate(regions[1:],1):
        alt=prepared[i] if arm=="evidence" else None
        for yaw in (pca_heading(region.points,region.ground,span),qwen):
            construct(region,yaw,alt,("prior",) if alt is not None else ())
    # The held-out pixels are read only for diagnostics after the candidate list is fixed.
    for ref,box,independent in audit_pairs:
        a=live.first_depth(ref,independent,transform)
        b=live.first_depth(box,independent,transform)
        h,k=a>0,b>0
        changed=(h!=k)|(h&k&(abs(a-b)>1.e-8))
        stats["audit_pairs"]+=1
        stats["audit_rays"]+=len(a)
        stats["audit_changes"]+=int(changed.sum())
    if regions:
        measured=scan.support(np.unique(np.concatenate([r.points for r in regions]),axis=0))
    return list(seen.values()),metric_case(scan,measured,rays,dimensions,upright[6]),meta,stats
