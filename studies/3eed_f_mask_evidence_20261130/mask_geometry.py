"""Lift predicted masks, or an isolated oracle point membership, onto real LiDAR."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_f_patch_evidence_20261130"))
import patch_study as patch_study
from panel import OUT as PATCH_OUT,PLATFORMS,TABLE,fixed,digest,read,write
from patch_geometry import PatchEvidence,weighted_terrain

OUT=TABLE.parent/"3eed-f-mask-evidence-20261130"
ARM_POOLS=("G2","G3","G4")


def pixels(mask,uv,size):
    if mask is None:
        return np.zeros(len(uv),bool)
    assert tuple(mask.shape)==tuple(size[::-1])
    x,y=np.clip(np.floor(uv).astype(int),[0,0],np.asarray(size)-1).T
    return mask[y,x]


class MaskEvidence(PatchEvidence):
    def __init__(self,frame,grid,arm,*,target=None,ground=None,oracle_membership=None,shift=0.):
        super().__init__(frame,grid,semantic_ground=True,shift=shift)
        self.arm=arm
        self.target=target
        self.ground_mask=ground
        self.oracle_membership=oracle_membership
        self.mask_ground_used=False
        self.associated=0

    def scene(self,spec,size,mode):
        parent=super().scene(spec,size,mode)
        key="mask-ground",mode
        if self.ground_mask is None:return parent
        if key in self.geometry:return self.geometry[key]
        sample,plane=parent
        proj=self.g.project_model_points(sample,spec,size)
        valid=proj["in_image"]
        selection=valid.copy()
        selection[valid]=pixels(self.ground_mask,proj["uv"][valid],size)
        fitted=weighted_terrain(sample,selection.astype(float))
        if fitted is not None:
            self.mask_ground_used=True
            fitted[2]+=self.shift
        self.geometry[key]=(sample,plane if fitted is None else fitted)
        return self.geometry[key]

    def hierarchy(self,frame,spec,size,window,*,side,mode,audit):
        if self.arm=="G3":
            yield from super().hierarchy(frame,spec,size,window,side=side,mode=mode,audit=audit)
            return
        import visual_tree

        uv,cloud=self.raw_data(spec,size)
        if self.oracle_membership is not None:
            _,_,transform=self.g.camera(frame)
            mask=self.oracle_membership(self.g.rigid_xyz(cloud,np.linalg.inv(transform)))
        else:
            mask=pixels(self.target,uv,size)
        self.associated=int(mask.sum())
        if self.associated<5:return
        sample,plane=self.scene(spec,size,mode)
        if not np.isfinite(plane).all():return
        camera=cloud[mask]
        points=self.g.rigid_xyz(camera,self.raw["transform"])
        if self.oracle_membership is not None:
            item=(points,plane,camera,cloud[:0]);self.records.append(points);yield item
            return
        if self.arm=="G2":
            valid=points[:,2]-points[:,:2]@plane[:2]-plane[2]>.20
            if valid.sum()<5:return
            self.records.append(points[valid]);yield points[valid],plane,camera[valid],cloud[:0]
            return
        proj=self.g.project_model_points(sample,spec,size)
        take=proj["in_image"].copy()
        take[take]=pixels(self.target,proj["uv"][take],size)
        chosen=sample[take]
        if len(chosen)<9:return
        patch_ids=self.grid.indices(proj["uv"][take])
        central_lidar=np.ones(len(points),bool)  # The referring mask is the active support window.
        mapped=visual_tree.ranked_tree(chosen,plane,None,np.concatenate((points,points)),central_lidar,points,
                                      grid=self.grid,patch_ids=patch_ids)
        for region in mapped:
            self.records.append(region.points)
            yield region.points,region.ground,camera[region.selection],cloud[:0]

    def depth(self,*args,**kwargs):
        if self.arm=="G3":yield from super().depth(*args,**kwargs)

    def hypothesis(self,reply):
        return self.generate(reply,"F5")


def model_mask(meta,role):
    spec=meta.get(role)
    if not spec or spec["status"]!="ok":return None
    path=OUT/"masks"/spec["file"]
    assert digest(path)==spec["sha"]
    with np.load(path,allow_pickle=False) as chunk:
        bits=chunk["bits"]
        shape=tuple(chunk["shape"].tolist())
    return np.unpackbits(bits,count=int(np.prod(shape))).reshape(shape).astype(bool)
