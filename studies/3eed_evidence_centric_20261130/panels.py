"""Read frozen RGB/LiDAR/Qwen panels and open annotations only during scoring."""
from functools import lru_cache
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from reconstruct import HERE, base, lite
from mechanism_inputs import frozen_data, truth

RUN = base.WORK/"runs/3eed-evidence-centric-20261130"
PAPER = base.WORK/"runs/3eed-d4-lite-b-paper-20261130"
MONO = base.WORK/"runs/2d-pose-finalization-20261128"
TALK = base.WORK/"runs/3eed-qwen-cross-dataset-size-bias-20261130/talk2car"
NU = RUN/"transfer"/"panel"
LABELS = base.WORK/"runs/3eed-d4-physical-evidence-20261130/mono-transfer/data_object_label_2.zip"
REG = HERE.parents[1]/"QWEN_C3_LITE_B_CANDIDATE.json"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
PLATFORMS = ("waymo","drone","quad")
KITTI = ("mono-test","mono-train","kitti")
TALK_COMMANDS = base.WORK/"assets/archives/nuscenes"
TALK_VAL_SHA = "56e2dc27ec1fd83e5e6fb910c6582a7331c591babd194257c8d9680ad22a3f9d"


def paper_inputs(panel):
    path = PAPER/panel
    note = base.read(path/"input-seal.json")
    seal = base.read(path/"prediction-seal.json")
    assert seal["inputs"]==base.digest(path/"input-seal.json") and seal["revision"]==REVISION
    assert seal["cache"]==base.digest(path/"qwen-cache.json")
    assert seal["payload"]==base.digest(path/"predictions.json")
    for f in ("inputs.json","sensors.json"):
        assert note["payloads"][f]==base.digest(path/f)
    frames, answers, older = (base.read(path/f) for f in ("inputs.json","qwen-cache.json","predictions.json"))
    assert all(f["uid"]==a["uid"]==p["uid"] for f,a,p in zip(frames,answers,older,strict=True))
    return [dict(uid=f["uid"],frame=f,answers=a["answers"],previous=p["boxes"]["Lite-B"])
            for f,a,p in zip(frames,answers,older,strict=True)],base.digest(path/"prediction-seal.json")


def talk_rgb():
    info = base.read(TALK/"input-seal.json")
    seal = base.read(TALK/"reply-seal.json")
    assert seal["revision"]==REVISION and not seal["ground_truth_read"]
    assert seal["input"]==base.digest(TALK/"input-seal.json")
    assert info["inputs"]==base.digest(TALK/"inputs.json")
    assert seal["replies"]==base.digest(TALK/"replies.json")
    frames, replies = (base.read(TALK/f) for f in ("inputs.json","replies.json"))
    assert all(f["uid"]==r["uid"] for f,r in zip(frames,replies,strict=True))
    return [dict(uid=f["uid"],frame=f,answers=r["answers"]) for f,r in zip(frames,replies,strict=True)],seal


def nuscenes_inputs():
    seal = base.read(NU/"reply-seal.json")
    plan = base.read(NU/"input-seal.json")
    assert seal["revision"]==REVISION and seal["inputs"]==base.digest(NU/"input-seal.json")
    assert seal["payload"]==base.digest(NU/"replies.json")
    assert plan["inputs"]==base.digest(NU/"inputs.json")
    frames, replies = (base.read(NU/f) for f in ("inputs.json","replies.json"))
    assert all(f["uid"]==r["uid"] for f,r in zip(frames,replies,strict=True))
    return [dict(uid=f["uid"],frame=f,answers=r["answers"]) for f,r in zip(frames,replies,strict=True)],seal


def read_inputs(all_core=True, rgb_only=False, nuscenes=False):
    from compare_lite import RUN as LITE
    roster,inventory,answers,_ = frozen_data()
    frozen_note = base.read(LITE/"predictions.seal.json")
    banks = {}
    pins = {}
    if all_core:
        for p,rows in roster.items():
            f=LITE/f"{p}.predictions.json"
            assert frozen_note["payloads"][p]==base.digest(f)
            prev = base.read(f)
            assert all(x["uid"]==y["uid"] for x,y in zip(rows,prev,strict=True))
            banks[p] = [dict(uid=x["uid"],frame=x["frame"],answers=answers[x["uid"]],
                             previous=y["boxes"]["Lite-B"],d4=y["boxes"]["D4"])
                        for x,y in zip(rows,prev,strict=True)]
            pins[p] = dict(inputs=inventory["inputs"][f"{p}-val"],qwen=frozen_note["plan"]["d4"],
                           prev=frozen_note["payloads"][p])
        p = MONO/"mono-raw-predictions-private.json"
        seal = base.read(MONO/"mono-prediction-seal.json")
        inp = base.read(MONO/"mono-input-seal.json")
        assert seal["model_revision"]==REVISION and seal["payload"]==base.digest(p)
        assert inp["manifest"]==base.digest(MONO/"mono-inputs.json")
        frames = base.read(MONO/"mono-inputs.json")
        replies = base.read(p)["predictions"]
        assert all(f["uid"]==r["uid"] for f,r in zip(frames,replies,strict=True))
        banks["mono-test"] = [dict(uid=f["uid"],frame=f,answers=r["replies"])
                              for f,r in zip(frames,replies,strict=True)]
        pins["mono-test"] = base.digest(MONO/"mono-prediction-seal.json")
        for k,p in (("mono-train","mono-replay"),("kitti","kitti-holdout")):
            banks[k],pins[k] = paper_inputs(p)
    if rgb_only:
        banks["talk-rgb"],pins["talk-rgb"] = talk_rgb()
    if nuscenes:
        banks["talk-mini"],pins["talk-mini"] = nuscenes_inputs()
    return banks,pins


def category_name(s):
    s = s.strip().lower()
    if s.startswith("human.pedestrian") or s=="person":
        return "pedestrian"
    if s.startswith("vehicle.bus"):
        return "bus"
    if s.startswith("vehicle."):
        s=s.removeprefix("vehicle.")
    return {"bicycle":"cyclist","motorcycle":"motorcyclist"}.get(s,s)


@lru_cache(maxsize=256)
def frame_annotations(rgb):
    return base.read(Path(rgb).with_name("meta_info.json"))["ground_info"]


def rect_geometry(fields,transform):
    dims = np.asarray(fields[:3])[[2,1,0]]
    camera_center = np.asarray(fields[3:6],float)-[0,dims[2]/2,0]
    yaw = fields[6]
    camera_axes = np.array([[np.cos(yaw),np.sin(yaw),0.],[0.,0.,-1.],[-np.sin(yaw),np.cos(yaw),0.]])
    inverse = np.linalg.inv(transform)
    center = inverse[:3,:3]@camera_center+inverse[:3,3]
    axis = inverse[:3,:3]@camera_axes[:,0]
    return np.r_[center,dims,np.arctan2(axis[1],axis[0])].tolist(),camera_center,camera_axes


def kitti_annotation(archive,image):
    return [r.split() for r in archive.read(f"training/label_2/{image:06d}.txt").decode().splitlines()]


def mono_targets(panel):
    old = lite.frozen.load_study("evidence_mono_loader","3eed_d4_physical_evidence_20261130/transfer.py")
    if panel=="mono-test":
        source = base.read(MONO/"mono-paired-index-private.json")
        manifest = base.read(MONO/"mono-input-seal.json")
        assert manifest["private_index"]==base.digest(MONO/"mono-paired-index-private.json")
        path = old.archive.PARQUET
        assert base.digest(path)==old.archive.TEST_HASH
        metadata = pq.read_table(path,columns=["info","objects"]).to_pylist()
        keys = [dict(uid=r["queries"][0]["uid"],image=r["image_id"],recording=r["recording"],
                     slot=r["queries"][0]["slot"],instance=r["queries"][0]["instance"],
                     transform=r["rect_from_velodyne"]) for r in source]
    else:
        path = PAPER/"mono-replay"
        assert base.read(path/"input-seal.json")["payloads"]["joins-private.json"]==base.digest(path/"joins-private.json")
        metadata = old.read_mono(["info","objects"])
        keys = base.read(path/"joins-private.json")
    return keys,{int(x["info"]["img_id"][0]):x for x in metadata}


def talk_labels(panel):
    if panel=="talk-rgb":
        plan = base.read(TALK/"input-seal.json")
        assert plan["joins"]==base.digest(TALK/"joins.json")
        path = TALK_COMMANDS/"val_commands.json"
        assert base.digest(path)==TALK_VAL_SHA
        keys = base.read(TALK/"joins.json")
        source = {r["command_token"]:r for r in base.read(path)["commands"]}
    else:
        seal = base.read(NU/"input-seal.json")
        assert seal["joins"]==base.digest(NU/"joins.json")
        keys = base.read(NU/"joins.json")
        source = {}
        for split,h in seal["commands"].items():
            path = TALK_COMMANDS/f"{split}_commands.json"
            assert base.digest(path)==h
            source.update({r["command_token"]:r for r in base.read(path)["commands"]})
    out = {}
    from geometry import upright
    for key in keys:
        row = source[key["command"]]
        w,l,h = row["size"]
        dims = [l,w,h]
        camera_center = np.asarray(row["translation"],float)
        camera_axes = Rotation.from_quat(np.asarray(row["rotation"],float)[[1,2,3,0]]).as_matrix()
        inverse = key.get("camera_to_lidar")
        if inverse is None:
            box = None
        else:
            inv = np.asarray(inverse,float)
            box = upright(inv[:3,:3]@camera_center+inv[:3,3],dims,inv[:3,:3]@camera_axes).tolist()
        xy = np.asarray(row["2d_box"],float)
        out[key["uid"]] = dict(category=category_name(row["obj_name"]),recording=key["recording"],
                               box=box,dims=dims,camera_center=camera_center.tolist(),
                               camera_axes=camera_axes.tolist(),image_box=np.r_[xy[:2],xy[:2]+xy[2:]].tolist())
    return out


def targets(panel,items):
    if panel in PLATFORMS:
        inventory = base.read(base.TABLE/"inventory.json")
        path = base.TABLE/"inputs"/f"{panel}-val.json"
        assert base.digest(path)==inventory["inputs"][f"{panel}-val"]
        src = {x["uid"]:x for x in base.read(path)}
        gt = truth(inventory,panel)
        answer = {}
        for x in items:
            r = src[x["uid"]]
            obj = frame_annotations(r["frame"]["rgb"])[r["slot"]]
            assert obj["bbox_3d"]==gt[x["uid"]]
            answer[x["uid"]] = dict(box=gt[x["uid"]],dims=gt[x["uid"]][3:6],
                                  category=category_name(obj["class"]),recording=r["recording"])
        return answer
    if panel in ("talk-rgb","talk-mini"):
        return talk_labels(panel)
    assert base.digest(LABELS)==base.read(PAPER/"kitti-holdout/panel.json")["label_sha256"]
    if panel=="kitti":
        folder = PAPER/"kitti-holdout"
        assert base.read(folder/"input-seal.json")["payloads"]["joins-private.json"]==base.digest(folder/"joins-private.json")
        keys = base.read(folder/"joins-private.json")
        mono = None
    else:
        keys,mono = mono_targets(panel)
    chosen = {r["uid"] for r in items}
    outputs = {}
    with ZipFile(LABELS) as archive:
        for r in keys:
            if r["uid"] not in chosen:
                continue
            labels = kitti_annotation(archive,r["image"])
            if mono is None:
                ann = labels[r["slot"]]
                assert ann[0]==r["category"]
                fields = list(map(float,ann[8:15]))
            else:
                m = mono[r["image"]]
                slot = r["slot"]
                assert m["info"]["instance_id"][slot]==r["instance"]
                gt = m["objects"]
                fields = [gt[k][slot] for k in ("h","w","l")]+gt["pos"][slot]+[gt["ry"][slot]]
                match = [a for a in labels if a[0]!="DontCare" and
                         np.allclose(np.asarray(a[8:15],float),fields,rtol=0,atol=1e-4)]
                assert len(match)==1
                ann = match[0]
            box,center,axes = rect_geometry(fields,r["transform"])
            outputs[r["uid"]] = dict(box=box,dims=box[3:6],category=category_name(ann[0]),
                                      recording=r["recording"],camera_center=center.tolist(),
                                      camera_axes=axes.tolist(),image_box=list(map(float,ann[4:8])))
    assert outputs.keys()==chosen
    return outputs


def install_scoring_geometry():
    from run_qwen_3eed import check_geometry, source_paths
    source_paths(base.WORK/"assets/upstream-3eed")
    check_geometry()
