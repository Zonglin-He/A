"""Evaluate frozen C3 on the remaining project-unused Mono/KITTI recordings."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from c3_predict import HERE, base, load_study, local, predict_all
from mechanism_inputs import REG

old = load_study("c3_prior_mono_transfer","3eed_d4_physical_evidence_20261130/transfer.py")
RUN = base.WORK/"runs/3eed-d4-c3-candidate-20261130"
REGISTER = HERE.parents[1]/"QWEN_C3_CANDIDATE.json"
LABEL_HASH = "4efc76220d867e1c31bb980bbf8cbc02599f02a9cb4350effa98dbb04aaed880"
ARMS = (*local.ARMS,"frozen_qwen")


def stable(value):
    return sha256(("c3-recording-holdout-20261130|"+str(value)).encode()).hexdigest()


def exposure():
    lookup,old_drives,pins=old.exposure()
    previous = old.OUT/"input-seal.json"
    parent = base.read(previous)
    assert parent["plan"]==base.digest(old.OUT/"panel.json") and not parent["labels_read"]
    joins = old.OUT/"joins-private.json"
    assert parent["payloads"][joins.name]==base.digest(joins)
    old_drives["Prior 32-recording transfer"] = {r["recording"] for r in base.read(joins)}
    assert len(old_drives["Prior 32-recording transfer"])==32
    previous_pred=base.read(old.OUT/"prediction-seal.json")
    assert previous_pred["inputs"]==base.digest(previous) and not previous_pred["labels_read"]
    pins.update(prior_transfer_inputs=base.digest(previous),prior_transfer_predictions=base.digest(old.OUT/"prediction-seal.json"))
    return lookup,old_drives,pins


def prepare():
    lookup, groups, pins=exposure()
    denied=set.union(*groups.values())
    meta=old.read_mono(["info","calib"])
    eligible=[]
    for row in meta:
        info=row["info"]
        image=int(info["img_id"][0])
        recording,frame_number=lookup[image]
        if recording in denied:
            continue
        candidates=old.archive.questions(info,image)
        if candidates:
            eligible.append((image,recording,frame_number,candidates[0],row))
    assert eligible
    rgb,lidar,camera=(old.archive.index_archive(k) for k in
                     ("data_object_image_2","data_object_velodyne","data_object_calib"))
    recordings={rec for _,rec,*_ in eligible}
    manifest=dict(code=base.digest(Path(__file__)),reader=base.digest(Path(old.__file__)),
                  mono_revision=old.MONO_REV,mono_source=old.PARQUET_HASH,
                  audit_pins=pins,excluded_n=len(denied),excluded_by={k:len(v) for k,v in groups.items()},
                  metadata_images=len(meta),recordings=len(recordings),queries=len(eligible),
                  rule="All remaining annotated image frames, one existing hash-first expression per image",
                  membership_sha=stable(sorted((r,f,i) for i,r,f,_,_ in eligible)),
                  labels_read=False)

    def sensors(item):
        image,recording,frame_number,query,row=item
        key=f"{image:06d}"
        target=RUN/"sensors"/key
        target.mkdir(exist_ok=True,parents=True)
        picture,points,calibration,params=(target/k for k in ("rgb.png","returns.bin","calib.txt","calib.json"))
        for asset, channel, file in ((rgb,"image_2",picture),(lidar,"velodyne",points),(camera,"calib",calibration)):
            url,index=asset
            old.save_member(url,index[f"training/{channel}/{key}{file.suffix}"],file)
        spec,transform,checks=old.archive.calibration(calibration.read_text())
        for name,expected in zip(("P2","R0","Tr_velo2cam"),checks,strict=True):
            np.testing.assert_allclose(row["calib"][name],expected,rtol=2e-7,atol=2e-7)
        with Image.open(picture) as im:
            assert all(tuple(s) in (im.size,im.size[::-1]) for s in row["info"]["img_size"])
        base.write(params,spec)
        uid=stable(query["uid"])[:24]
        data=dict(uid=uid,target="waymo",suffix=0,waymo_view="F",text=query["text"],
                  rgb=str(picture),points=str(points),calibration=str(params),seed=int(uid[:12],16))
        join=dict(uid=uid,image=image,recording=recording,frame_number=frame_number,
                  slot=query["slot"],instance=query["instance"],transform=transform)
        digests = {str(f):base.digest(f) for f in (picture,points,params)}
        return data,join,digests

    with ThreadPoolExecutor(8) as pool:
        parts=list(pool.map(sensors,sorted(eligible,key=lambda r:r[0])))
    data,join,digests=zip(*parts,strict=True)
    sensors_by_file={f:h for part in digests for f,h in part.items()}
    contents={"inputs.json":data,"joins-private.json":join,"sensors.json":sensors_by_file}
    if (RUN/"panel.json").is_file():
        assert base.read(RUN/"panel.json")==manifest
    else:
        base.write(RUN/"panel.json",manifest)
    for f,v in contents.items():
        base.write(RUN/f,v)
    base.write(RUN/"input-seal.json",dict(panel=base.digest(RUN/"panel.json"),
                payloads={f:base.digest(RUN/f) for f in contents},labels_read=False))
    print("External",len(data),"queries from",len(recordings),"new recordings",flush=True)


def verify_panel():
    path=RUN/"input-seal.json"
    seal=base.read(path)
    assert not seal["labels_read"] and seal["panel"]==base.digest(RUN/"panel.json")
    panel=base.read(RUN/"panel.json")
    assert panel["code"]==base.digest(Path(__file__))
    assert panel["reader"]==base.digest(Path(old.__file__))
    for f in ("inputs.json","sensors.json"):
        assert seal["payloads"][f]==base.digest(RUN/f)
    return seal,panel


def infer():
    import torch

    def guard(event,args):
        if event=="open" and isinstance(args[0],(bytes,str,Path)):
            path = Path(os.fsdecode(args[0]))
            if path.name in {"joins-private.json","data_object_label_2.zip"} or path.suffix==".parquet":
                raise PermissionError("External labels are not available to inference.")
    sys.addaudithook(guard)
    sys.addaudithook(base.blind)
    _,panel=verify_panel()
    registration=base.read(REGISTER)
    assert registration["d4"]["sha256"]==base.digest(REG)
    assert registration["entry"]["sha256"]==base.digest(HERE/"c3_predict.py")
    assert registration["alignment"]["sha256"]==base.digest(local.HERE/"study.py")
    assert registration["alpha_m"]==list(local.STEPS)
    assert registration["external"]["panel_sha256"]==base.digest(RUN/"panel.json")
    assert all(base.digest(Path(f))==h for f,h in base.read(RUN/"sensors.json").items())
    base.tf.configure()
    sys.path.insert(0,str(HERE.parent/"3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL,REVISION
    from run_full_qwen import batch_read,load_model
    from cray_simple import geometry as g

    assert REVISION==registration["qwen_revision"]
    frames=base.read(RUN/"inputs.json")
    assert len(frames)==panel["queries"]
    processor,model,limit=load_model(MODEL)
    output=[]
    started=0
    for offset in range(0,len(frames),8):
        f=frames[offset:offset+8]
        with torch.inference_mode():
            estimate={task:batch_read(processor,model,limit,f,task,Counter()) for task in ("2d","3d")}
        for s,b2,b3 in zip(f,estimate["2d"],estimate["3d"],strict=True):
            answers={"2d":b2,"3d":b3}
            row=predict_all(s,answers)
            raw=b3["value"]
            row["boxes"]["frozen_qwen"]=None if raw is None else g.to_sensor(np.asarray(raw),g.camera(s)[2])[0].tolist()
            output.append(row)
            started+=2
        print("External predictions",len(output),"/",len(frames),flush=True)
    p=RUN/"predictions.json"
    base.write(p,output)
    base.write(RUN/"prediction-seal.json",dict(payload=base.digest(p),inputs=base.digest(RUN/"input-seal.json"),
               registry=base.digest(REGISTER),revision=REVISION,model_calls=started,labels_read=False))


def score():
    base.tf.configure()
    from metrics import box_geometry, oriented_iou
    from score_table import summary
    from urllib.request import urlopen

    seal,panel=verify_panel()
    receipt=base.read(RUN/"prediction-seal.json")
    path=RUN/"predictions.json"
    assert not receipt["labels_read"] and receipt["payload"]==base.digest(path)
    assert receipt["inputs"]==base.digest(RUN/"input-seal.json") and receipt["registry"]==base.digest(REGISTER)
    join_path=RUN/"joins-private.json"
    assert seal["payloads"][join_path.name]==base.digest(join_path)
    joins=base.read(join_path)
    lookup,prior,_=exposure()
    assert len({r["recording"] for r in joins})==panel["recordings"]
    assert not ({r["recording"] for r in joins} & set.union(*prior.values()))
    raw={int(r["info"]["img_id"][0]):r for r in old.read_mono(["info","objects"])}
    label_file=old.OUT/"data_object_label_2.zip"
    assert base.digest(label_file)==LABEL_HASH
    rows=base.read(path)
    data={a:[] for a in ARMS}
    with ZipFile(label_file) as official:
        for prediction,link in zip(rows,joins,strict=True):
            i,slot,recording,frame=(link[k] for k in ("image","slot","recording","frame_number"))
            assert prediction["uid"]==link["uid"] and lookup[i]==(recording,frame)
            source=raw[i]
            assert source["info"]["instance_id"][slot]==link["instance"]
            gt=source["objects"]
            h,w,l=(gt[k][slot] for k in ("h","w","l"))
            pos,yaw=np.asarray(gt["pos"][slot],float),gt["ry"][slot]
            body=official.read(f"training/label_2/{i:06d}.txt").decode("ascii").splitlines()
            objects=[np.asarray(x.split()[8:15],float) for x in body
                     if len(x.split())>=15 and x.split()[0]!="DontCare"]
            assert any(np.allclose(v,np.r_[h,w,l,pos,yaw],atol=1e-4,rtol=0) for v in objects)
            inv=np.linalg.inv(link["transform"])
            center=inv[:3,:3]@(pos-np.array([0,h/2,0]))+inv[:3,3]
            heading=inv[:3,:3]@np.array([np.cos(yaw),0,-np.sin(yaw)])
            target=box_geometry(np.r_[center,l,w,h,np.arctan2(heading[1],heading[0])])
            for a in ARMS:
                b=prediction["boxes"][a]
                data[a].append(0. if b is None else oriented_iou(target,box_geometry(b)))
    recnames,ids=np.unique([r["recording"] for r in joins],return_inverse=True)
    weights=np.bincount(ids)
    samples=np.random.default_rng(20261130).integers(len(recnames),size=(10000,len(recnames)))
    denominator=weights[samples].sum(1)
    scores={a:np.asarray(v) for a,v in data.items()}
    intervals={}
    for a,b in (("C3","D4"),("C4","D4"),("C3","C4")):
        deltas=(scores[a]-scores[b],(scores[a]>.25).astype(int)-(scores[b]>.25),
                (scores[a]>.50).astype(int)-(scores[b]>.50))
        intervals[a+"_vs_"+b]={m:dict(pp=100*float(d.mean()),
              ci95=np.quantile(100*np.bincount(ids,weights=d)[samples].sum(1)/denominator,[.025,.975]).tolist())
              for m,d in zip(("miou","acc25","acc50"),deltas,strict=True)}
    grouped={a:np.bincount(ids,weights=v)/weights for a,v in scores.items()}
    result=dict(protocol=panel,prediction_seal=base.digest(RUN/"prediction-seal.json"),queries=len(rows),
                recordings=len(recnames),model_calls=receipt["model_calls"],scores={a:summary(v) for a,v in scores.items()},
                paired=intervals,recording_macro_miou={a:100*float(v.mean()) for a,v in grouped.items()},
                positive_recordings={a:int(np.sum(v>grouped["D4"]+1e-8)) for a,v in grouped.items() if a!="D4"},
                moved={a:sum(r["selected"].get(a,{}).get("alpha",0.)>0 for r in rows) for a in ("C3","C4")})
    base.write(RUN/"results.json",result)
    base.write(HERE/"external_results.json",result)
    print(result["queries"],result["recordings"],result["scores"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","infer","score"))
    {"prepare":prepare,"infer":infer,"score":score}[parser.parse_args().mode]()
