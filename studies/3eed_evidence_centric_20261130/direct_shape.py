"""Directly ask Qwen for ratios on the unchanged car visibility diagnostic panel."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

from panels import PLATFORMS, REVISION, RUN, install_scoring_geometry, read_inputs, targets
from reconstruct import HERE, base
from visibility import OUT as ROSTER

OUT=RUN/"direct-shape"
PROMPT=(
    "Find the single car described in this image. Estimate the physical shape proportions of the "
    "complete object, including hidden parts. Let H be its total height, L its longest horizontal extent, "
    "and W its other horizontal extent. Return exactly one JSON array of two positive numbers [L/H, W/H]. "
    "Do not predict absolute dimensions. Description: "
)


def parse(text):
    clean = re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$","",text.strip(),flags=re.I)
    try:
        x=np.asarray(json.loads(clean),float)
    except (TypeError,ValueError,OverflowError):
        return None
    return x.tolist() if x.shape==(2,) and np.isfinite(x).all() and x[0]>=x[1]>0 else None


def infer():
    from PIL import Image
    import os
    import torch

    def guard(event,args):
        if event=="open" and isinstance(args[0],(Path,bytes,str)):
            path=Path(os.fsdecode(args[0]))
            if path.name in {"joins.json","data_object_label_2.zip","meta_info.json","val_commands.json"}:
                raise PermissionError("Geometry annotations are unavailable to the ratio readout.")
    sys.addaudithook(guard)
    sys.addaudithook(base.blind)
    base.tf.configure()
    sys.path.insert(0,str(HERE.parent/"3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION as actual
    from run_full_qwen import load_model

    assert actual==REVISION
    pin=base.read(ROSTER/"input-seal.json")
    assert pin["inputs"]==base.digest(ROSTER/"inputs.json")
    frames=base.read(ROSTER/"inputs.json")
    assert all(f["rgb_sha"]==base.digest(Path(f["rgb"])) for f in frames)
    processor,model,_=load_model(MODEL)
    rows=[]
    for offset in range(0,len(frames),8):
        pack=frames[offset:offset+8]
        images,texts=[],[]
        for f in pack:
            with Image.open(f["rgb"]) as image:
                images.append(image.convert("RGB"))
            message=[{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT+f["text"]}]}]
            texts.append(processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True))
        x=processor(text=texts,images=images,padding=True,return_tensors="pt").to("cuda")
        with torch.inference_mode():
            y=model.generate(**x,do_sample=False,max_new_tokens=64)
        texts=processor.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        rows.extend(dict(uid=f["uid"],value=parse(t),raw=t) for f,t in zip(pack,texts,strict=True))
        print("Direct shape",len(rows),"/",len(frames),flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    base.write(OUT/"replies.json",rows)
    base.write(OUT/"reply-seal.json",dict(code=base.digest(Path(__file__)),
                panel=base.digest(ROSTER/"input-seal.json"),payload=base.digest(OUT/"replies.json"),
                revision=REVISION,calls=len(rows),labels_read=False))


def record_metrics(rows):
    if not rows:
        return dict(n=0)
    out=dict(n=len(rows))
    for k in ("direct","derived"):
        v=np.asarray([r[k] for r in rows],float)
        out[k]=dict(
            median_heldout_mae_pct=100*float(np.median(abs(v-1.).mean(1))),
            median_absolute_log_pct=(100*np.median(abs(np.log(v)),axis=0)).tolist(),
            median_signed_pct=(100*np.median(v-1.,axis=0)).tolist())
    return out


def score():
    from collections import defaultdict

    install_scoring_geometry()
    from geometry import camera, cook_rotation

    seal=base.read(OUT/"reply-seal.json")
    assert seal["payload"]==base.digest(OUT/"replies.json") and not seal["labels_read"]
    assert seal["panel"]==base.digest(ROSTER/"input-seal.json") and seal["code"]==base.digest(Path(__file__))
    assert base.read(ROSTER/"input-seal.json")["joins"]==base.digest(ROSTER/"joins.json")
    joins,replies=(base.read(p) for p in (ROSTER/"joins.json",OUT/"replies.json"))
    query=defaultdict(list)
    for j,a in zip(joins,replies,strict=True):
        assert j["uid"]==a["uid"]
        query[j["panel"]].append((j,a))
    all_inputs,_=read_inputs(all_core=True,rgb_only=True)
    result=dict(seal=base.digest(OUT/"reply-seal.json"),prompt=PROMPT,panels={})
    for p,group in query.items():
        ids={j["item_uid"] for j,_ in group}
        data={x["uid"]:x for x in all_inputs[p] if x["uid"] in ids}
        gt=targets(p,list(data.values()))
        measured=[]
        for j,a in group:
            uid=j["item_uid"]
            frame=data[uid]
            d=frame["answers"]["3d"]["value"] if frame["answers"] is not None else None
            if d is None or a["value"] is None:
                continue
            t=gt[uid]
            if p=="talk-rgb":
                up=np.asarray(t["camera_axes"])[:,2]
            else:
                up=camera(frame["frame"])[2][:3,2]
            v=int(np.argmax(abs(cook_rotation(d).T@up)))
            dims=np.asarray(d[3:6],float)
            raw=np.asarray(sorted(np.delete(dims,v),reverse=True))/dims[v]
            actual=np.asarray(sorted(t["dims"][:2],reverse=True))/t["dims"][2]
            measured.append(dict(direct=np.asarray(a["value"])/actual,derived=raw/actual))
        result["panels"][p]=dict(queries=len(group),direct_valid=sum(a["value"] is not None for _,a in group),
                                  matched=record_metrics(measured))
    base.write(HERE/"direct-shape-results.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("infer","score"))
    {"infer":infer,"score":score}[p.parse_args().phase]()
