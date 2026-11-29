"""The released 3EED evaluator and an exact oriented-box supplement."""
from itertools import product
import sys

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
import torch

from common import UPSTREAM, VIEWS

SIGNS = np.asarray(list(product((-.5,.5),repeat=3)))
EDGES = np.array([(i,j) for i,s in enumerate(SIGNS) for j,t in enumerate(SIGNS) if i<j and (s!=t).sum()==1])


def init_evaluator():
    from common import WORK

    sys.path[:0] = [str(UPSTREAM/"utils"), str(UPSTREAM), str(WORK/"assets/3eed-native-deps")]
    import eval_det
    assert __import__("pathlib").Path(eval_det.__file__).resolve() == (UPSTREAM/"utils/eval_det.py").resolve()
    return eval_det.iou3d_rotated_vs_aligned


def box_geometry(box):
    box = np.asarray(box,float)
    angles = np.r_[box[6:],np.zeros(9-len(box))]
    matrix = Rotation.from_euler("ZYX",angles).as_matrix()
    vertices = (SIGNS*box[3:6])@matrix.T+box[:3]
    return box[:3], box[3:6]/2, matrix, vertices


def restrict_edges(vertices, others):
    center, half, axis, _ = others
    a,b = (vertices-center)@axis, vertices[EDGES]
    joints = a[EDGES]
    start = joints[:,0]
    direction = joints[:,1]-start
    parallel = abs(direction)<1.e-12
    with np.errstate(divide="ignore",invalid="ignore"):
        lo = np.divide(-half-start,direction,out=np.zeros_like(start),where=~parallel)
        hi = np.divide(half-start,direction,out=np.zeros_like(start),where=~parallel)
    lower = np.maximum(0.,np.where(parallel,-np.inf,np.minimum(lo,hi)).max(1))
    upper = np.minimum(1.,np.where(parallel,np.inf,np.maximum(lo,hi)).min(1))
    use = (lower<=upper+1.e-10)&~(parallel&(abs(start)>half+1.e-10)).any(1)
    s,v = b[use,0], b[use,1]-b[use,0]
    return np.r_[s+lower[use,None]*v,s+upper[use,None]*v]


def oriented_iou(a,b):
    va,vb = a[3],b[3]
    if (np.minimum(va.max(0),vb.max(0))<=np.maximum(va.min(0),vb.min(0))).any():
        return 0.
    vertices = np.unique(np.r_[restrict_edges(va,b),restrict_edges(vb,a)].round(10),axis=0)
    if len(vertices)<4:
        return 0.
    try:
        iv = ConvexHull(vertices).volume
    except QhullError:
        return 0.
    aa,bb = np.prod(a[1]*2),np.prod(b[1]*2)
    iv = min(iv,aa,bb)
    return float(iv/(aa+bb-iv))


def official_inputs(gt, vertices, platform, suffix):
    from utils.transform_waymo import transform_to_front_view

    target = np.asarray(gt[:7],np.float64)[None]
    if platform=="waymo":
        vertices,target = transform_to_front_view(vertices,target,VIEWS[suffix])
    if platform=="drone":
        target[0,2] += 1.8
        vertices = vertices+np.array([0.,0.,1.8])
    lower,upper = vertices.min(1),vertices.max(1)
    aabb = np.hstack(((upper+lower)/2,upper-lower))
    return torch.as_tensor(target,dtype=torch.float32),torch.as_tensor(aabb,dtype=torch.float32)


def ious(gt, outputs, platform, suffix, evaluate):
    names = [k for k,b in outputs.items() if b is not None]
    official,oriented=dict.fromkeys(outputs,0.),dict.fromkeys(outputs,0.)
    if names:
        geometry = [box_geometry(outputs[k]) for k in names]
        # The released single-target loader defines geometry with the first seven
        # fields. In the 9-field Drone/Quad records the last field is class-coded.
        target=box_geometry(gt[:7])
        a,b = official_inputs(gt, np.asarray([g[3] for g in geometry]),platform,suffix)
        o,_=evaluate(a,b)
        official.update(zip(names,map(float,o[0]),strict=True))
        oriented.update(zip(names,(oriented_iou(target,g) for g in geometry),strict=True))
    return dict(official=official,oriented=oriented)
