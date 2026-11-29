"""Live inference for the registered D candidate and the depth-fallback control."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
FACTORIAL = HERE.parent/"3eed_lean_spatial_factorial_20261130"
sys.path.insert(0,str(FACTORIAL))
from screen import configure_features
from spatial import pool as pool_spatial


def pool(frame, replies, *, depth_fallback=False, audit=False):
    boxes, case, route, counts = pool_spatial(frame,replies,"D",audit=audit)
    if depth_fallback and route=="qwen_fallback":
        other, context, source, audit_counts = pool_spatial(frame,replies,"C",audit=audit)
        if source=="physical":
            return other, context, "depth_recovery", audit_counts
        assert source==route and other==boxes
    return boxes,case,route,counts


@lru_cache(maxsize=2)
def load_verifier(checkpoint):
    configure_features(False)
    from extent_core import ExtentRanker

    torch.set_float32_matmul_precision("high")
    m=ExtentRanker().eval().cuda()
    m.load_state_dict(load_file(checkpoint),strict=True)
    assert sum(p.numel() for p in m.parameters())==160705
    return m


@torch.inference_mode()
def predict(frame,replies,checkpoint,*,baseline=None,depth_fallback=False):
    model=load_verifier(checkpoint)
    from extent_core import describe_pool

    if frame["target"]=="waymo" and "waymo_view" not in frame:
        frame=dict(frame,waymo_view=("F","FL","FR","SL","SR")[frame["suffix"]])
    boxes, case, route, _ = pool(frame,replies,depth_fallback=depth_fallback)
    index=0
    if len(boxes)>1:
        x,e=describe_pool(case,boxes,False)
        nodes=np.zeros((1,18,14),np.float32)
        edges=np.zeros((1,18,18,8),np.float32)
        n=len(boxes)
        nodes[0,:n],edges[0,:n,:n]=x,e
        tensors=[torch.as_tensor(a,device="cuda") for a in (nodes,edges,(np.arange(18)<n)[None])]
        index=int(model(*tensors).masked_fill(~tensors[2],-torch.inf).argmax(1).item())
    return dict(box=boxes[index],candidate_count=len(boxes),selected=index,readout=route)
