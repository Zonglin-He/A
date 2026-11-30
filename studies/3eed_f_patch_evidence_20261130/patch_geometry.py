"""Patch correspondence, ground seed lifting and geometry/appearance integration."""
from contextlib import ExitStack
from functools import lru_cache
from unittest.mock import patch

import cv2
import numpy as np

from panel import OUT,digest,read
from evidence_pool import Evidence


class Grid:
    def __init__(self,features,meta):
        self.features=features.astype(np.float32).reshape(-1,1024)
        self.h,self.w=meta["grid"]
        self.size=np.asarray(meta["size"])
        self.marks=np.asarray(meta["ground_points"],float).reshape(-1,2)
        yy,xx=np.mgrid[:self.h,:self.w]
        self.centers=np.stack(((xx+.5)/self.w,(yy+.5)/self.h),-1).reshape(-1,2)

    def indices(self,uv):
        codes=np.floor(uv/self.size*np.array([self.w,self.h])).astype(int)
        x,y=np.clip(codes,[0,0],[self.w-1,self.h-1]).T
        return y*self.w+x

    def edge_multiplier(self,first,second):
        valid=(first>=0)&(second>=0)&(first!=second)
        values=np.ones(len(first))
        if valid.any():
            pairs=np.sort(np.stack((first[valid],second[valid]),1),axis=1)
            unique,index=np.unique(pairs,axis=0,return_inverse=True)
            dots=np.empty(len(unique),np.float32)
            for start in range(0,len(unique),1024):
                u,v=unique[start:start+1024].T
                dots[start:start+len(u)]=np.einsum('ij,ij->i',self.features[u],self.features[v])
            values[valid]=1.+.5*(1.-np.clip(dots[index],-1.,1.))
        return values

    def ground_weights(self):
        ids=np.unique(self.indices(self.marks*self.size/1000))
        if len(ids)<3:
            return None
        proto=self.features[ids].mean(0)
        proto/=max(1e-8,np.linalg.norm(proto))
        affinity=np.einsum('ij,j->i',self.features,proto)
        distance=np.linalg.norm(self.centers[:,None,:]-self.marks[None,:,:]/1000.,axis=2).min(1)
        return 1/(1+np.exp(-8*(affinity-.1)))*np.exp(-3*distance)

    def target_field(self,window):
        win=np.asarray(window,float)/np.tile(self.size,2)
        midpoint=(win[:2]+win[2:])/2
        span=(win[2:]-win[:2])/2
        relative=(abs(self.centers-midpoint)/span).max(1)
        center=relative<=.6
        if not center.any():center[np.argmin(relative)]=True
        outside=(relative>1)&(relative<=1.75)
        if not outside.any():outside=relative>1
        if not outside.any():return np.zeros(len(relative),np.float32)
        foreground=self.features[center].mean(0)
        background=self.features[outside].mean(0)
        direction=foreground/max(1e-8,np.linalg.norm(foreground))-background/max(1e-8,np.linalg.norm(background))
        prob=1/(1+np.exp(-6*np.einsum('ij,j->i',self.features,direction)))
        return prob*(relative<=1.50)

    def descriptors(self,case,boxes):
        from physical_readout import silhouette_polygon

        output=np.zeros((18,3),np.float32)
        if case is None or boxes[0] is None or case["window"] is None:
            return output
        prob=self.target_field(case["window"])
        for i,box in enumerate(boxes):
            hull=silhouette_polygon(np.asarray(box),case)
            if hull is None or len(hull)<3:
                continue
            patch_coords=np.round(hull/self.size*np.array([self.w,self.h])-.5).astype(np.int32)
            support=np.zeros((self.h,self.w),np.uint8)
            cv2.fillConvexPoly(support,patch_coords,1)
            use=support.ravel()>0
            if use.any():
                hit=prob[use].sum()
                output[i]=hit/use.sum(),hit/max(1e-8,prob.sum()),hit/max(1e-8,prob.sum()+use.sum()-hit)
        return output


@lru_cache(maxsize=2)
def grid_for(key,info):
    path=OUT/"vision"/(key+".npy")
    assert digest(path)==info[0]
    features=np.load(path,allow_pickle=False)
    assert features.shape==(*info[2],1024)
    return Grid(features,dict(size=info[1],grid=info[2],ground_points=info[3]))


def visual_manifest():
    folder=OUT/"vision"
    seal=read(folder/"seal.json")
    assert seal["pins"]["panel"]==digest(OUT/"panel-seal.json")
    output={}
    for f,h in seal["stamps"].items():
        path=folder/f
        assert digest(path)==h
        record=read(path)
        assert record["pins"]==seal["pins"]
        for k,item in record["members"].items():
            assert k not in output and k==item["image_sha"]
            output[k]=(item["sha"],tuple(item["size"]),tuple(item["grid"]),tuple(map(tuple,item["ground_points"])))
    assert len(output)==seal["images"]
    return output


def weighted_terrain(sample,weights):
    """Ground RANSAC samples/weights from lifted patch logits, followed by robust WLS."""
    cell=np.floor(sample[:,:2]).astype(int)
    order=np.lexsort((sample[:,2],cell[:,1],cell[:,0]))
    if not len(order):return None
    keep=order[np.r_[True,(np.diff(cell[order],axis=0)!=0).any(1)]]
    x=sample[keep]
    weight=weights[keep]
    if len(x)<12 or np.count_nonzero(weight>.08)<12:
        return None
    design=np.c_[x[:,:2],np.ones(len(x))]
    probability=weight/weight.sum()
    rng=np.random.default_rng(5927)
    slope=np.tan(np.deg2rad(25.))
    best=-1.
    model=None
    for _ in range(96):
        idx=rng.choice(len(x),3,replace=False,p=probability)
        try:v=np.linalg.solve(design[idx],x[idx,2])
        except np.linalg.LinAlgError:continue
        if np.linalg.norm(v[:2])>slope:continue
        error=abs(x[:,2]-design@v)
        inliers=(error<=.20)&(weight>.01)
        strength=weight[inliers].sum()
        if inliers.sum()>=12 and strength>best:
            best,model=strength,v
    if model is None:return None
    for _ in range(3):
        error=abs(x[:,2]-design@model)
        trust=np.sqrt(weight*np.minimum(1.,.12/np.maximum(error,1e-8))*(error<=.30))
        model,_,rank,_=np.linalg.lstsq(design*trust[:,None],x[:,2]*trust,rcond=None)
        if rank!=3 or np.linalg.norm(model[:2])>slope or not np.isfinite(model).all():return None
    return model


class PatchEvidence(Evidence):
    def __init__(self,frame,grid,*,semantic_ground,shift=0.):
        super().__init__(frame)
        self.grid=grid
        self.semantic_ground=semantic_ground
        self.shift=shift
        self.records=[]
        self.ground_used=False
        self.edges=False

    def scene(self,spec,size,mode):
        key="patch",mode
        if self.semantic_ground and key in self.geometry:
            return self.geometry[key]
        scene,plane=super().scene(spec,size,mode)
        if not self.semantic_ground:
            return scene,plane
        weights=self.grid.ground_weights()
        found=None
        if weights is not None and len(scene)>=12:
            proj=self.g.project_model_points(scene,spec,size)
            visible=proj["in_image"]
            per_point=np.zeros(len(scene))
            per_point[visible]=weights[self.grid.indices(proj["uv"][visible])]
            found=weighted_terrain(scene,per_point)
        if found is not None:
            self.ground_used=True
            found[2]+=self.shift
        self.geometry[key]=(scene,plane if found is None else found)
        return self.geometry[key]

    def hierarchy(self,frame,spec,size,window,*,side,mode,audit):
        import hierarchy
        import visual_tree

        def ranked(sample,*args):
            proj=self.g.project_model_points(sample,spec,size)
            visible=proj["in_image"]
            indices=np.full(len(sample),-1,int)
            indices[visible]=self.grid.indices(proj["uv"][visible])
            return visual_tree.ranked_tree(sample,*args,grid=self.grid,patch_ids=indices)
        with ExitStack() as stack:
            if self.edges:stack.enter_context(patch.object(hierarchy,"ranked_tree",ranked))
            for item in super().hierarchy(frame,spec,size,window,side=side,mode=mode,audit=audit):
                self.records.append(item[0])
                yield item

    def depth(self, *args, **kwargs):
        for item in super().depth(*args,**kwargs):
            self.records.append(item[0])
            yield item

    def project_regions(self):
        if not self.records:return []
        spec,_,transform=self.g.camera(self.frame)
        mat=np.linalg.inv(transform)@self.g.model_to_camera_matrix(spec)
        return [self.g.rigid_xyz(x,mat).astype(np.float32) for x in self.records]

    def generate(self,reply,arm):
        import evidence_pool

        self.records=[]
        self.edges=arm=="F5"
        name={"F0":"A","F1":"full","F2":"shared","F4":"shared","F5":"shared"}[arm]
        with patch.dict(evidence_pool.CONFIG,{"shared":(None,"C")}):
            return self.pool(reply,name)
