"""Read nine constrained binary judgments on the already frozen face panel."""
import argparse
from collections import defaultdict
from pathlib import Path
import os
import sys

from panels import PLATFORMS, REVISION, RUN, install_scoring_geometry, read_inputs, targets
from reconstruct import HERE, base
from visibility import AXES, FACES, OUT as ORIGINAL, binary_rows, geometry_reference

OUT=RUN/"visibility-binary"
PROMPT=(
    "Find the vehicle in the description. Judge direct visibility in the image, even if partially occluded. "
    "Use 1 for yes, 0 for no. Answer these nine questions in order. "
    "1 Is the nearer end along the long axis (front or rear) visible? "
    "2 Is the opposite end along the long axis visible? "
    "3 Is the nearer side along the width axis visible? "
    "4 Is the opposite side along the width axis visible? "
    "5 Is the top surface visible? 6 Is the underside visible? "
    "7 Can you see the two image boundaries defining its full length? "
    "8 Can you see the two image boundaries defining its full width? "
    "9 Can you see the two image boundaries defining its full height? "
    "Return exactly nine digits of 0 or 1 consecutively, one per question, with no other text. Description: "
)


def infer():
    from PIL import Image
    import torch

    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes,Path)):
            filename=Path(os.fsdecode(args[0])).name
            if filename in {"joins.json","meta_info.json","val_commands.json","data_object_label_2.zip"}:
                raise PermissionError("Only selected images and text are available.")
    sys.addaudithook(guard)
    sys.addaudithook(base.blind)
    base.tf.configure()
    sys.path.insert(0,str(HERE.parent/"3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION as actual
    from run_full_qwen import load_model

    assert actual==REVISION
    source=ORIGINAL/"inputs.json"
    seal=base.read(ORIGINAL/"input-seal.json")
    assert seal["inputs"]==base.digest(source)
    frames=base.read(source)
    assert all(f["rgb_sha"]==base.digest(Path(f["rgb"])) for f in frames)
    processor,model,_=load_model(MODEL)
    digits=[processor.tokenizer.encode(k,add_special_tokens=False) for k in ("0","1")]
    assert all(len(v)==1 for v in digits)
    allowed=[v[0] for v in digits]
    row=[]
    for start in range(0,len(frames),8):
        part=frames[start:start+8]
        images,texts=[],[]
        for frame in part:
            with Image.open(frame["rgb"]) as image:
                images.append(image.convert("RGB"))
            message=[{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT+frame["text"]}]}]
            texts.append(processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True))
        x=processor(text=texts,images=images,padding=True,return_tensors="pt").to("cuda")
        with torch.inference_mode():
            y=model.generate(**x,do_sample=False,max_new_tokens=9,prefix_allowed_tokens_fn=lambda _,ids:allowed)
        for f,seq in zip(part,y[:,x.input_ids.shape[1]:].tolist(),strict=True):
            assert len(seq)==9 and set(seq)<=set(allowed)
            value=[s==allowed[1] for s in seq]
            row.append(dict(uid=f["uid"],value={"faces":value[:6],"axes":value[6:]}))
        print("Constrained face readout",len(row),"/",len(frames),flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    base.write(OUT/"replies.json",row)
    base.write(OUT/"reply-seal.json",dict(code=base.digest(Path(__file__)),prompt=PROMPT,
                roster=base.digest(ORIGINAL/"input-seal.json"),payload=base.digest(OUT/"replies.json"),
                revision=REVISION,queries=len(row),labels_read=False))


def evaluate():
    install_scoring_geometry()
    sources,_=read_inputs(all_core=True,rgb_only=True)
    receipt=base.read(OUT/"reply-seal.json")
    plan=base.read(ORIGINAL/"input-seal.json")
    assert receipt["code"]==base.digest(Path(__file__)) and not receipt["labels_read"]
    assert receipt["payload"]==base.digest(OUT/"replies.json")
    assert receipt["roster"]==base.digest(ORIGINAL/"input-seal.json")
    assert plan["joins"]==base.digest(ORIGINAL/"joins.json")
    joins,answers=(base.read(x) for x in (ORIGINAL/"joins.json",OUT/"replies.json"))
    jobs=defaultdict(list)
    for link,answer in zip(joins,answers,strict=True):
        assert link["uid"]==answer["uid"]
        jobs[link["panel"]].append((link,answer))
    stages={}
    for p,rows in jobs.items():
        uids={link["item_uid"] for link,_ in rows}
        items=[f for f in sources[p] if f["uid"] in uids]
        labels=targets(p,items)
        cache={f["uid"]:f for f in items}
        stages[p]=[]
        for link,r in rows:
            uid=link["item_uid"]
            facing,margin,f,a,n=geometry_reference(labels[uid],cache[uid])
            stages[p].append(dict(
                prediction=r["value"],faces_geometry=facing.tolist(),usable=margin.tolist(),
                faces_lidar=None if f is None else f.tolist(),lidar_axes=None if a is None else a.tolist(),
                target_returns=n,recording=link["recording"]))
    stages["3EED"]=[q for p in PLATFORMS for q in stages[p]]
    result=dict(seal=base.digest(OUT/"reply-seal.json"),scope="Same 180 queries as unconstrained readout",panels={})
    for p,rows in stages.items():
        template=[r|{"prediction":{"faces":[True,False,True,False,True,False],"axes":[False]*3}} for r in rows]
        result["panels"][p]=dict(
            recordings=len({r["recording"] for r in rows}),
            geometry=binary_rows(rows,"faces_geometry",FACES),
            empirical_lidar_face=binary_rows(rows,"faces_lidar",FACES),
            empirical_lidar_extent=binary_rows(rows,"lidar_axes",AXES),
            generic_visible_faces= binary_rows(template,"faces_geometry",FACES))
    base.write(HERE/"visibility-binary-results.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("infer","score"))
    {"infer":infer,"score":evaluate}[p.parse_args().phase]()
