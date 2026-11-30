"""Measure extra frozen vision computation at batch one on the diagnostic panel."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from panel import OUT, PLATFORMS, digest, fixed, order, write
from evidence_run import blind,configure_features
from read_vision import one_batch


def vit_only(processor,model,key,path):
    assert digest(Path(path))==key
    with Image.open(path) as img:
        images=[img.convert("RGB")]
    request=processor.image_processor(images=images,return_tensors="pt").to("cuda")
    vision=model.model.visual
    captured=[]
    hook=vision.blocks[-1].register_forward_hook(lambda _,_args,x:captured.append(x))
    try:
        vision(request.pixel_values.to(vision.dtype),grid_thw=request.image_grid_thw)
    finally:
        hook.remove()
    features=captured[0].float()
    torch.nn.functional.normalize(features-features.mean(0,keepdim=True),dim=-1).half().cpu()


@torch.inference_mode()
def main():
    panel,_=fixed()
    sys.addaudithook(blind)
    configure_features(False)
    from common import MODEL
    from run_full_qwen import load_model

    processor,model,_=load_model(MODEL)
    w=panel["waymo"]["val"][0]["frame"]
    warm=w["rgb_sha"],w["rgb"]
    vit_only(processor,model,*warm)
    one_batch(processor,model,[warm])
    proof={}
    for p in PLATFORMS:
        times={"patch_only":[],"patch_and_ground_prompt":[]}
        rows=sorted(panel[p]["val"],key=lambda r:order("gpu-latency|"+r["uid"]))[:8]
        for i,r in enumerate(rows):
            f=r["frame"]; key,path=f["rgb_sha"],f["rgb"]
            funcs=tuple(times)
            for k in funcs[i%2:]+funcs[:i%2]:
                torch.cuda.synchronize()
                t=perf_counter()
                if k=="patch_only":vit_only(processor,model,key,path)
                else:one_batch(processor,model,[(key,path)])
                torch.cuda.synchronize()
                times[k].append(1000*(perf_counter()-t))
        proof[p]={k:dict(n=len(v),median_ms=float(np.median(v)),p90_ms=float(np.quantile(v,.90))) for k,v in times.items()}
    write(OUT/"vision-timing.json",dict(panel=digest(OUT/"panel-seal.json"),code=digest(Path(__file__)),cost=proof))


if __name__=="__main__":
    main()
