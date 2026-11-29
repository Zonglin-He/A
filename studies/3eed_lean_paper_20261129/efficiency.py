"""Measure warm resident end-to-end inference with the two original Qwen prompts."""
import hashlib
import resource
from collections import Counter
from time import perf_counter
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from verifier_trials import base, RUN, PLATFORMS, read, write


def stats(v):
    return dict(n=len(v),mean=float(np.mean(v)),median=float(np.median(v)),p90=float(np.quantile(v,.90)))


def run():
    sys.addaudithook(base.blind)
    base.configure_features(False)
    from common import MODEL, REVISION
    from run_full_qwen import load_model, batch_read
    from param_calibration import pool
    from extent_core import ExtentRanker, describe_pool

    torch.set_float32_matmul_precision("high")
    start=perf_counter()
    processor,qwen,limit=load_model(MODEL)
    load=perf_counter()-start
    rank=ExtentRanker().cuda().eval()
    f,_=base.learned_checkpoints(base.lock())["equivalent_attention"]["union"]
    rank.load_state_dict(load_file(f))
    groups={}
    for p in PLATFORMS:
        rows=[r for r in read(base.TABLE/"inputs"/f"{p}-val.json") if not r["missing"]]
        groups[p]=sorted(rows,key=lambda r:hashlib.sha256(("lean-efficiency|"+r["uid"]).encode()).digest())[:13]

    def stamp():
        torch.cuda.synchronize()
        return perf_counter()

    def predict(row, ours):
        frame=row["frame"]
        start=stamp()
        a=batch_read(processor,qwen,limit,[frame],"3d",Counter())[0]
        after3=stamp()
        record=dict(qwen_3d_ms=1000*(after3-start),gpu_allocated=torch.cuda.max_memory_allocated())
        if not ours:
            return dict(record,e2e_ms=1000*(after3-start))
        b=batch_read(processor,qwen,limit,[frame],"2d",Counter())[0]
        after2=stamp()
        options,case,_,_=pool(frame,{"3d":a,"2d":b},base.KEY)
        after_geometry=stamp()
        if len(options)>1:
            nodes,edges=describe_pool(case,options,False)
            x,e=(torch.as_tensor(t[None],device="cuda") for t in (nodes,edges))
            mask=torch.ones((1,len(options)),dtype=torch.bool,device="cuda")
            after_features=stamp()
            _=int(rank(x,e,mask).argmax().item())
        else:
            after_features=stamp()
        end=stamp()
        return dict(record,qwen_2d_ms=1000*(after2-after3),geometry_ms=1000*(after_geometry-after2),
                    feature_ms=1000*(after_features-after_geometry),rank_ms=1000*(end-after_features),
                    e2e_ms=1000*(end-start),gpu_allocated=torch.cuda.max_memory_allocated(),candidates=len(options))

    plans={}
    with torch.inference_mode():
        for p,rows in groups.items():
            for ours in (False,True):
                predict(rows[0],ours)
                torch.cuda.reset_peak_memory_stats()
                values=[predict(r,ours) for r in rows[1:]]
                plans.setdefault(p,{})["ours" if ours else "frozen"]={k:stats([r[k] for r in values]) for k in values[0]}
    counts=dict(qwen=sum(p.numel() for p in qwen.parameters()),extra=sum(p.numel() for p in rank.parameters()))
    training={}
    for name,settings in base.learned_checkpoints(base.lock()).items():
        for s,(f,_) in settings.items():
            r=read(f.with_name("seal.json"))
            training[f"{name}/{s}"]=r["seconds"]
    write(RUN/"efficiency.json",dict(predictions=plans,scope="resident batch=1, 12 hash-selected per platform and 1 warm-up per platform per method",
               params=counts,training_seconds=training,model_load_verification_seconds=load,rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=torch.__version__,revision=REVISION))


if __name__=="__main__":
    run()
