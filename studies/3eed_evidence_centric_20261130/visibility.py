"""Blind Qwen face readout and scoring against geometry and target LiDAR proxies."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

from panels import NU, PLATFORMS, REVISION, RUN, read_inputs, targets, install_scoring_geometry
from reconstruct import HERE, base

OUT = RUN/"visibility"
FACES = ("near_length","far_length","near_width","far_width","top","bottom")
AXES = ("length","width","height")
PROMPT = (
    "Find the single vehicle referred to in this RGB image. Use only the image and description. "
    "Report which exterior surfaces of that vehicle are directly visible (not just guessed from its shape). "
    "The two end surfaces perpendicular to the longest horizontal axis are near_length and far_length. "
    "The two side surfaces perpendicular to the shorter horizontal axis are near_width and far_width. "
    "'near' means the member of that pair closer to the camera. Also use top and bottom. "
    "Separately say for which dimensions you can see both extremal boundaries well enough to judge the full extent, "
    "even if you only see a silhouette edge: length, width, height. "
    'Return only JSON using {"faces":[...],"axes":[...]}. Use empty arrays for anything uncertain. Description: '
)
BUDGET = {"waymo":32,"drone":32,"quad":32,"mono-test":32,"kitti":20,"talk-rgb":32,"talk-mini":32}


def rank(value):
    return sha256(("frozen-face-study-20261130|"+str(value)).encode()).hexdigest()


def panel_inputs(nuscenes=False):
    install_scoring_geometry()
    sources,_ = read_inputs(all_core=True,rgb_only=True,nuscenes=nuscenes)
    jobs,joins = [],[]
    for p,cases in sources.items():
        if p not in BUDGET:
            continue
        annotations = targets(p,cases)
        rec = defaultdict(list)
        for item in cases:
            label = annotations[item["uid"]]
            if label["category"]=="car":
                rec[label["recording"]].append(item)
        blocks = [sorted(x,key=lambda r:rank(r["uid"])) for _,x in sorted(rec.items(),key=lambda t:rank(t[0]))]
        used = 0
        for pos in range(max(map(len,blocks),default=0)):
            for block in blocks:
                if pos>=len(block) or used>=BUDGET[p]:
                    continue
                item = block[pos]
                label = annotations[item["uid"]]
                frame = item["frame"]
                uid = p+"/"+item["uid"]
                jobs.append(dict(uid=uid,rgb=frame["rgb"],rgb_sha=base.digest(Path(frame["rgb"])),text=frame["text"]))
                joins.append(dict(uid=uid,panel=p,item_uid=item["uid"],recording=label["recording"]))
                used += 1
    OUT.mkdir(parents=True,exist_ok=True)
    base.write(OUT/"inputs.json",jobs)
    base.write(OUT/"joins.json",joins)
    base.write(OUT/"input-seal.json",dict(inputs=base.digest(OUT/"inputs.json"),joins=base.digest(OUT/"joins.json"),
                                         prompt=PROMPT,code=base.digest(Path(__file__)),protocol=BUDGET))
    print("Visibility panel",Counter(row["panel"] for row in joins),flush=True)


def decode(raw):
    clean = re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$","",raw.strip(),flags=re.I)
    try:
        parsed = json.loads(clean)
    except (ValueError,TypeError):
        return None
    if not isinstance(parsed,dict):
        return None
    for k,names in (("faces",FACES),("axes",AXES)):
        v=parsed.get(k)
        if not isinstance(v,list) or not all(isinstance(x,str) and x in names for x in v):
            return None
    return {k:[n in parsed[k] for n in names] for k,names in (("faces",FACES),("axes",AXES))}


def infer():
    from PIL import Image
    import os
    import torch

    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes,Path)):
            filename = Path(os.fsdecode(args[0]))
            if filename.name in {"joins.json","meta_info.json","val_commands.json","data_object_label_2.zip"}:
                raise PermissionError("Only selected RGB and text are available during face inference.")
    sys.addaudithook(guard)
    sys.addaudithook(base.blind)
    base.tf.configure()
    sys.path.insert(0,str(HERE.parent/"3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL,REVISION as actual
    from run_full_qwen import load_model

    assert actual==REVISION
    seal = base.read(OUT/"input-seal.json")
    assert seal["inputs"]==base.digest(OUT/"inputs.json") and seal["prompt"]==PROMPT
    frames = base.read(OUT/"inputs.json")
    assert all(f["rgb_sha"]==base.digest(Path(f["rgb"])) for f in frames)
    processor,model,_ = load_model(MODEL)
    rows = []
    for start in range(0,len(frames),8):
        current = frames[start:start+8]
        images,texts = [],[]
        for frame in current:
            with Image.open(frame["rgb"]) as image:
                images.append(image.convert("RGB"))
            message=[{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT+frame["text"]}]}]
            texts.append(processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True))
        x = processor(text=texts,images=images,padding=True,return_tensors="pt").to("cuda")
        with torch.inference_mode():
            y=model.generate(**x,do_sample=False,max_new_tokens=96)
        replies=processor.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        rows.extend(dict(uid=f["uid"],raw=r,value=decode(r)) for f,r in zip(current,replies,strict=True))
        print("Face readout",len(rows),"/",len(frames),flush=True)
    base.write(OUT/"replies.json",rows)
    base.write(OUT/"reply-seal.json",dict(inputs=base.digest(OUT/"input-seal.json"),
                                         payload=base.digest(OUT/"replies.json"),revision=REVISION,
                                         calls=len(rows),ground_truth_available=False))


def geometry_reference(label,item):
    from geometry import camera, raw_returns, rigid_xyz
    from metrics import box_geometry

    frame = item["frame"]
    if label["box"] is None:
        dims=np.asarray(label["dims"],float)
        eye = -np.asarray(label["camera_center"])@np.asarray(label["camera_axes"])
        points = None
    else:
        spec,size,transform = camera(frame)
        inverse = np.linalg.inv(transform)
        center,half,axes,_ = box_geometry(label["box"][:7])
        eye = (inverse[:3,3]-center)@axes
        dims = half*2
        _,rays = raw_returns(frame,spec,size)
        local = (rigid_xyz(rays,inverse)-center)@axes
        points = local[(abs(local)<=half+1e-8).all(1)]
    order = [1,0,2] if dims[1]>dims[0] else [0,1,2]
    eye,dims = eye[order],dims[order]
    horizontal = np.sign(eye[:2])
    facing = [abs(eye[0])>dims[0]/2,False,abs(eye[1])>dims[1]/2,False,
              eye[2]>dims[2]/2,eye[2]<-dims[2]/2]
    # Filter ambiguous grazing near/far and vertical-facing labels using 5% of that dimension.
    margin = abs(abs(eye)/dims-.5)
    usable = np.asarray([margin[0]>.05,True,margin[1]>.05,True,margin[2]>.05,margin[2]>.05])
    if points is None or len(points)<5:
        return np.asarray(facing),usable,None,None,0 if points is None else len(points)
    points = points[:,order]
    oriented = np.c_[points[:,:2]*horizontal,points[:,2]]/dims
    outer = []
    for j in range(3):
        q = oriented[:,j]
        outer.extend((int((q>=.4).sum())>=3,int((q<=-.4).sum())>=3))
    intervals = np.quantile(points,[.05,.95],axis=0)
    support_axes = (intervals[1]-intervals[0])/dims>=.8
    return np.asarray(facing),usable,np.asarray(outer),support_axes,len(points)


def binary_rows(samples,key,names):
    data = [r for r in samples if r[key] is not None]
    if not data:
        return None
    gt = np.asarray([r[key] for r in data],bool)
    prediction_field = "axes" if key=="lidar_axes" else "faces"
    available = np.asarray([r["prediction"] is not None for r in data])
    preds = np.asarray([np.zeros(len(names),bool) if r["prediction"] is None else
                        r["prediction"][prediction_field] for r in data],bool)
    mask = np.asarray([r["usable"] if key=="faces_geometry" else [True]*len(names) for r in data],bool)
    answered = mask&available[:,None]
    tp = (gt&preds&answered).sum(0)
    tn = (~gt&~preds&answered).sum(0)
    positive = (gt&mask).sum(0)
    negative = (~gt&mask).sum(0)
    count = positive+negative
    call_pos = (preds&answered).sum(0)
    one = dict(queries=len(data),parsed=int(available.sum()),acc=100*float((tp+tn).sum()/count.sum()),
               zero_baseline_acc=100*float(negative.sum()/count.sum()),
               balanced_acc=50*float(tp.sum()/max(1,positive.sum())+tn.sum()/max(1,negative.sum())),
               precision=100*float(tp.sum()/max(1,call_pos.sum())),
               recall=100*float(tp.sum()/max(1,positive.sum())),n_labels=int(count.sum()))
    if answered.sum():
        one["acc_on_valid"] = 100*float((tp+tn).sum()/answered.sum())
    one["labels"] = {name:dict(positives=int(positive[i]),negatives=int(negative[i]),
                                tp=int(tp[i]),tn=int(tn[i]),predicted_positive=int(call_pos[i]))
                     for i,name in enumerate(names)}
    return one


def evaluate(nuscenes=False):
    import os
    install_scoring_geometry()
    sources,_ = read_inputs(all_core=True,rgb_only=True,nuscenes=nuscenes)
    seal = base.read(OUT/"input-seal.json")
    receipt = base.read(OUT/"reply-seal.json")
    assert receipt["inputs"]==base.digest(OUT/"input-seal.json") and receipt["revision"]==REVISION
    assert receipt["payload"]==base.digest(OUT/"replies.json") and not receipt["ground_truth_available"]
    assert seal["joins"]==base.digest(OUT/"joins.json")
    keys,raw = (base.read(OUT/f) for f in ("joins.json","replies.json"))
    groups = defaultdict(list)
    for k,r in zip(keys,raw,strict=True):
        assert k["uid"]==r["uid"]
        groups[k["panel"]].append((k,r))
    rows = {}
    for p,sets in groups.items():
        identifiers = {j["item_uid"] for j,_ in sets}
        xs = [q for q in sources[p] if q["uid"] in identifiers]
        ann = targets(p,xs)
        item = {q["uid"]:q for q in xs}
        out = []
        for k,r in sets:
            uid = k["item_uid"]
            facing,usable,faces,axes,n = geometry_reference(ann[uid],item[uid])
            out.append(dict(prediction=r["value"],faces_geometry=facing.tolist(),usable=usable.tolist(),
                            faces_lidar=None if faces is None else faces.tolist(),
                            lidar_axes=None if axes is None else axes.tolist(),target_returns=n,
                            recording=k["recording"]))
        rows[p] = out
    rows["3EED"] = [r for p in PLATFORMS if p in rows for r in rows[p]]
    result = dict(code=base.digest(Path(__file__)),seal=base.digest(OUT/"reply-seal.json"),
                  prompt=PROMPT,calls=receipt["calls"],thresholds=dict(min_target_returns=5,min_face_returns=3,
                          surface_band=.10,span_fraction=.80,face_margin=.05),panels={})
    for p,cases in rows.items():
        result["panels"][p] = dict(recordings=len({r["recording"] for r in cases}),
            geometry=binary_rows(cases,"faces_geometry",FACES),
            empirical_lidar_face=binary_rows(cases,"faces_lidar",FACES),
            empirical_lidar_extent=binary_rows(cases,"lidar_axes",AXES))
    base.write(HERE/"visibility-results.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","infer","score"))
    p.add_argument("--talk-mini",action="store_true")
    a=p.parse_args()
    if a.phase=="infer":
        infer()
    else:
        (panel_inputs if a.phase=="prepare" else evaluate)(a.talk_mini)
