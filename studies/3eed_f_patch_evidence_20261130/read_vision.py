"""Freeze actual premerge Qwen vision grids and sparse ground prompt reads per image."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from panel import OUT, PLATFORMS, digest, fixed, read, write
from evidence_run import blind,configure_features

PROMPT=('Mark at most five points on visible ground supporting objects, such as road, sidewalk, gravel or soil. '
        'Spread the marks across different visible ground areas. Exclude vehicles, roofs, people and walls. '
        'Give absolute normalized image coordinates from 0 to 1000. Reply only JSON like '
        '{"ground_points":[[120,820],[800,900]]}. If no ground is clearly visible return an empty list.')
BATCH=8
LIMIT=72


def points(text):
    value=re.search(r'"ground_points"\s*:\s*(\[(?:\s*\[[^\[\]]+\]\s*,?)*\s*\])',text)
    if value is None:
        return [],"parse_failed"
    try:
        raw=np.asarray(json.loads(value.group(1)),float)
    except (TypeError,ValueError):
        return [],"parse_failed"
    if len(raw)==0:
        return [],"empty"
    if raw.ndim!=2 or raw.shape[1]!=2 or not np.isfinite(raw).all() or (raw<0).any() or (raw>1000).any():
        return [],"invalid"
    return raw[:5].tolist(),"ok"


def images_from(roster):
    inputs={}
    for tasks in roster.values():
        for rows in tasks.values():
            for r in rows:
                f=r["frame"]
                inputs.setdefault(f["rgb_sha"],f["rgb"])
    return list(inputs.items())


def one_batch(processor,model,block):
    photos=[]
    for key,name in block:
        assert digest(Path(name))==key
        with Image.open(name) as img:
            photos.append(img.convert("RGB"))
    prompt=processor.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT}]}],
                                         tokenize=False,add_generation_prompt=True)
    request=processor(text=[prompt]*len(photos),images=photos,padding=True,return_tensors="pt").to("cuda")
    vision=model.model.visual
    captured=[]
    hook=vision.blocks[-1].register_forward_hook(lambda _,_args,x:captured.append(x))
    try:
        result=model.generate(**request,max_new_tokens=LIMIT,do_sample=False)
        torch.cuda.synchronize()
    finally:
        hook.remove()
    raw=processor.batch_decode(result[:,request.input_ids.shape[1]:],skip_special_tokens=True)
    assert len(captured)==1 and vision.spatial_merge_size==2
    grids=request.image_grid_thw.tolist()
    feats=captured[0].split([h*w for t,h,w in grids])
    payload=[]
    for (k,_),r,img,feat,(t,h,w) in zip(block,raw,photos,feats,grids,strict=True):
        assert t==1 and h%2==w%2==0 and feat.shape[-1]==1024
        values=feat.reshape(h//2,w//2,2,2,-1).permute(0,2,1,3,4).reshape(h,w,1024).float()
        values=torch.nn.functional.normalize(values-values.mean((0,1),keepdim=True),dim=-1).half().cpu().numpy()
        mark,status=points(r)
        payload.append((values,dict(image_sha=k,size=list(img.size),grid=[h,w],ground_points=mark,status=status,raw=r)))
    return payload


@torch.inference_mode()
def run(limit):
    roster,proof=fixed()
    sys.addaudithook(blind)
    configure_features(False)
    from common import MODEL
    from run_full_qwen import load_model

    folder=OUT/("vision-smoke" if limit else "vision")
    folder.mkdir(exist_ok=True)
    config=read(MODEL/"config.json")["vision_config"]
    assert (config["patch_size"],config["spatial_merge_size"],config["hidden_size"],config["depth"])==(16,2,1024,24)
    pins=dict(panel=digest(OUT/"panel-seal.json"),code=digest(Path(__file__)),config=digest(MODEL/"config.json"),
              processor=digest(MODEL/"preprocessor_config.json"),revision=proof["pins"]["vision_revision"])
    sequence=images_from(roster)
    if limit:sequence=sequence[:limit]
    stats=Counter(); seconds=0.; stamps={}
    processor=model=None
    for start in range(0,len(sequence),BATCH):
        block=sequence[start:start+BATCH]
        stamp=folder/f"{start:05d}.json"
        if not stamp.exists():
            if model is None:
                processor,model,_=load_model(MODEL)
            tick=perf_counter()
            outputs=one_batch(processor,model,block)
            elapsed=perf_counter()-tick
            members={}
            for features,meta in outputs:
                path=folder/(meta["image_sha"]+".npy")
                with path.with_suffix(".tmp").open("wb") as file:
                    np.save(file,features,allow_pickle=False)
                path.with_suffix(".tmp").replace(path)
                members[meta["image_sha"]]=dict(meta,sha=digest(path))
            write(stamp,dict(pins=pins,members=members,seconds=elapsed))
        rec=read(stamp)
        assert rec["pins"]==pins and list(rec["members"])==[x[0] for x in block]
        for pattern,value in rec["members"].items():
            assert digest(folder/(pattern+".npy"))==value["sha"]
            stats[value["status"]]+=1
        seconds+=rec["seconds"]
        stamps[stamp.name]=digest(stamp)
        if not start%(10*BATCH) or start+BATCH>=len(sequence):
            print("Vision and ground marks",min(start+BATCH,len(sequence)),len(sequence),dict(stats),round(seconds,2),flush=True)
    write(folder/"seal.json",dict(pins=pins,images=len(sequence),statuses=dict(stats),batch_seconds=seconds,stamps=stamps))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",type=int,default=0)
    run(parser.parse_args().smoke)
