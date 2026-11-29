"""Locked Lean Shared Extent inference for the paper entry."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"3eed_lean_core_ablation_20261129"))
import core_run as base


@lru_cache(maxsize=2)
def verifier(checkpoint):
    base.configure_features(False)
    from extent_core import ExtentRanker

    torch.set_float32_matmul_precision("high")
    net=ExtentRanker().eval().cuda()
    net.load_state_dict(load_file(checkpoint))
    assert sum(p.numel() for p in net.parameters())==160705
    return net


@torch.inference_mode()
def predict(frame,replies,checkpoint,*,baseline=None):
    net=verifier(checkpoint)
    from extent_core import describe_pool
    from param_calibration import pool

    if frame["target"]=="waymo" and "waymo_view" not in frame:
        frame=dict(frame,waymo_view=("F","FL","FR","SL","SR")[frame["suffix"]])
    options,case,meta,_=pool(frame,replies,base.KEY)
    index=0
    if len(options)>1:
        n=len(options)
        nodes=np.zeros((1,base.CAP,14),np.float32)
        edges=np.zeros((1,base.CAP,base.CAP,8),np.float32)
        nodes[0,:n],edges[0,:n,:n]=describe_pool(case,options,False)
        x,e,m=(torch.as_tensor(v,device="cuda") for v in (nodes,edges,(np.arange(base.CAP)<n)[None]))
        index=int(net(x,e,m).masked_fill(~m,-torch.inf).argmax(1).item())
    return dict(box=options[index],candidate_count=len(options),selected=index,**meta)
