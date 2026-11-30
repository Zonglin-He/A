"""Measure intrinsic 3D sizes from frozen Qwen raw replies across paired datasets."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from talk2car import COMMANDS_SHA, DATA, HERE, REVISION, RUN, base
from c3_lite import frozen
from mechanism_inputs import frozen_data, truth

PAPER = base.WORK/"runs/3eed-d4-lite-b-paper-20261130"
MONO = base.WORK/"runs/2d-pose-finalization-20261128"
LABELS = base.WORK/"runs/3eed-d4-physical-evidence-20261130/mono-transfer/data_object_label_2.zip"
OLD_PHYSICAL = "3eed_d4_physical_evidence_20261130/transfer.py"
TOLERANCE = .10
IOU_THRESHOLD = .50
AXES = ("length","width","height","volume")
CATEGORY = {
    "vehicle.car":"car", "vehicle.truck":"truck", "vehicle.bus.rigid":"bus", "vehicle.bus.bendy":"bus",
    "vehicle.bicycle":"cyclist", "vehicle.motorcycle":"motorcyclist",
    "vehicle.construction":"construction_vehicle", "vehicle.trailer":"trailer",
    "movable_object.trafficcone":"traffic_cone", "movable_object.barrier":"barrier",
    "person":"pedestrian", "bicycle":"cyclist"
}


def class_name(name):
    c = name.lower().strip()
    return "pedestrian" if c.startswith("human.pedestrian") else CATEGORY.get(c,c)


def rectangle(box,size):
    value = np.asarray(box,float)
    if value.shape != (4,) or not np.isfinite(value).all():
        return None
    value = np.clip(value,0,np.tile(size,2))
    return value if (value[2:]>value[:2]).all() else None


def overlap(a,b):
    if a is None or b is None:
        return None
    inter = np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0.).prod()
    return float(inter/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter))


def compare(uid,recording,category,target,up,replies,size,box2d):
    from geometry import cook_rotation

    target = np.asarray(target,float)
    assert target.shape==(3,) and np.isfinite(target).all() and (target>0).all()
    target[:2] = sorted(target[:2],reverse=True)
    status = "missing_input" if replies is None else replies["3d"]["status"]
    row = dict(uid=uid,recording=recording,category=class_name(category),status=status,
               ratios=None,match_2d=None,vertical_axis_alignment=None)
    if replies is not None:
        read2 = replies["2d"]["value"]
        projection = None if read2 is None else rectangle(np.asarray(read2)*np.tile(size,2)/1000.,size)
        row["match_2d"] = overlap(projection,rectangle(box2d,size))
        raw = replies["3d"]["value"]
        if raw is not None:
            raw = np.asarray(raw,float)
            assert raw.shape==(9,) and np.isfinite(raw).all() and min(raw[3:6])>0
            uy = np.asarray(up)/np.linalg.norm(up)
            aligned = abs(cook_rotation(raw).T@uy)
            height = int(aligned.argmax())
            dims = np.r_[sorted(np.delete(raw[3:6],height),reverse=True),raw[3+height]]
            ratios = dims/target
            row["ratios"] = np.r_[ratios,ratios.prod()].tolist()
            row["vertical_axis_alignment"] = float(aligned[height])
    return row


def audits_3eed():
    import geometry as g
    from metrics import box_geometry

    roster,inventory,answers,_ = frozen_data()

    @lru_cache(maxsize=128)
    def camera(rgb,calib,target,suffix):
        return g.camera(dict(rgb=rgb,calibration=calib,target=target,suffix=suffix))

    @lru_cache(maxsize=128)
    def objects(filename):
        meta = base.read(Path(filename).with_name("meta_info.json"))
        return meta["ground_info"]

    panels = {}
    for platform,items in roster.items():
        labels = truth(inventory,platform)
        panel = []
        for item in items:
            frame = item["frame"]
            gt = labels[item["uid"]]
            obj = objects(frame["rgb"])[item["slot"]]
            assert obj["bbox_3d"]==gt
            roi = None
            size = np.array([1.,1.])
            up = np.array([0.,-1.,0.])
            if not item["missing"]:
                spec,size,transform = camera(frame["rgb"],frame["calibration"],platform,frame["suffix"])
                up = transform[:3,2]
                vertices = box_geometry(gt[:7])[3]
                xy = g.sensor_pixels(g.rigid_xyz(vertices,transform),spec)
                if xy is not None:
                    roi = np.r_[xy.min(0),xy.max(0)]
            panel.append(compare(item["uid"],item["recording"],obj["class"],gt[3:6],up,
                                 answers[item["uid"]],size,roi))
        panels[f"3EED {platform}"] = panel
    return panels, dict(qwen=base.locked()["qwen"], labels=inventory["labels"])


def rect_size(path):
    with Image.open(path) as img:
        return np.asarray(img.size)


def mono_row(label,slot,link,replies,official):
    assert label["info"]["instance_id"][slot]==link["instance"]
    gt = label["objects"]
    image = int(label["info"]["img_id"][0])
    fields = np.r_[[gt[k][slot] for k in ("h","w","l")],gt["pos"][slot],gt["ry"][slot]]
    annotations = [line.split() for line in
                   official.read(f"training/label_2/{image:06d}.txt").decode().splitlines()]
    classes = {a[0] for a in annotations if a[0]!="DontCare" and
               np.allclose(np.asarray(a[8:15],float),fields,atol=1e-4,rtol=0)}
    assert len(classes)==1
    return compare(link["uid"],link["recording"],next(iter(classes)),
                   [gt[k][slot] for k in ("l","w","h")], [0.,-1.,0.], replies,
                   rect_size(link["rgb"]),gt["box2d"][slot])


def read_paper_cache(panel):
    folder = PAPER/panel
    input_seal = base.read(folder/"input-seal.json")
    reply_seal = base.read(folder/"prediction-seal.json")
    assert reply_seal["revision"]==REVISION and not reply_seal["labels_read"]
    assert reply_seal["inputs"]==base.digest(folder/"input-seal.json")
    assert reply_seal["cache"]==base.digest(folder/"qwen-cache.json")
    assert all(input_seal["payloads"][f]==base.digest(folder/f) for f in ("inputs.json","joins-private.json"))
    frames, joins, replies = (base.read(folder/k) for k in ("inputs.json","joins-private.json","qwen-cache.json"))
    assert len(frames)==len(joins)==len(replies) and len(frames)==base.read(folder/"panel.json")["queries"]
    for f,j,r in zip(frames,joins,replies,strict=True):
        assert f["uid"]==j["uid"]==r["uid"]
    return [(j|dict(rgb=f["rgb"]), r["answers"]) for f,j,r in zip(frames,joins,replies,strict=True)], reply_seal


def audits_mono():
    old = frozen.load_study("size_bias_mono_loader",OLD_PHYSICAL)
    file = old.archive.PARQUET
    assert base.digest(file)==old.archive.TEST_HASH
    test = {int(r["info"]["img_id"][0]):r for r in pq.read_table(file,columns=["objects","info"]).to_pylist()}
    seal = base.read(MONO/"mono-prediction-seal.json")
    assert seal["model_revision"]==REVISION and not seal["target_labels_read"]
    assert seal["payload"]==base.digest(MONO/"mono-raw-predictions-private.json")
    readout = base.read(MONO/"mono-raw-predictions-private.json")["predictions"]
    packets = {r["queries"][0]["uid"]:r for r in base.read(MONO/"mono-paired-index-private.json")}
    assert len(packets)==len(readout)==seal["descriptions"]
    original_input = base.read(MONO/"mono-input-seal.json")
    assert original_input["private_index"]==base.digest(MONO/"mono-paired-index-private.json")
    incoming, train_seal = read_paper_cache("mono-replay")
    train = {int(r["info"]["img_id"][0]):r for r in old.read_mono(["objects","info"])}
    assert base.digest(LABELS)==base.read(PAPER/"kitti-holdout/panel.json")["label_sha256"]
    rows_test = []
    with ZipFile(LABELS) as official:
        for row in readout:
            packet = packets[row["uid"]]
            q = packet["queries"][0]
            rows_test.append(mono_row(test[packet["image_id"]],q["slot"],
                                      q|{k:packet[k] for k in ("recording","rgb")},row["replies"],official))
        rows_train = [mono_row(train[a["image"]],a["slot"],a,r,official) for a,r in incoming]
    assert not ({r["recording"] for r in rows_test}&{r["recording"] for r in rows_train})
    return {"Mono3DRefer Test panel":rows_test,"Mono3DRefer Train recording panel":rows_train}, dict(
        test=base.digest(MONO/"mono-prediction-seal.json"),test_label_sha256=old.archive.TEST_HASH,
        train=train_seal,train_label_sha256=old.PARQUET_HASH)


def audit_kitti():
    rows, seal = read_paper_cache("kitti-holdout")
    labels_digest = base.digest(LABELS)
    assert labels_digest==base.read(PAPER/"kitti-holdout/panel.json")["label_sha256"]
    out = []
    with ZipFile(LABELS) as official:
        for a,r in rows:
            raw = official.read(f"training/label_2/{a['image']:06d}.txt").decode().splitlines()
            label = raw[a["slot"]].split()
            assert label[0]==a["category"]
            h,w,l = map(float,label[8:11])
            out.append(compare(a["uid"],a["recording"],label[0],[l,w,h],[0.,-1.,0.],r,
                               rect_size(a["rgb"]),list(map(float,label[4:8]))))
    return out,dict(qwen=seal,official_labels=labels_digest)


def audit_talk():
    folder = RUN/"talk2car"
    readout = base.read(folder/"reply-seal.json")
    assert readout["revision"]==REVISION and not readout["ground_truth_read"]
    assert readout["input"]==base.digest(folder/"input-seal.json")
    assert readout["replies"]==base.digest(folder/"replies.json")
    seal = base.read(folder/"input-seal.json")
    assert seal["commands"]==base.digest(DATA)==COMMANDS_SHA
    assert seal["joins"]==base.digest(folder/"joins.json") and seal["inputs"]==base.digest(folder/"inputs.json")
    frames, joins, replies = (base.read(folder/k) for k in ("inputs.json","joins.json","replies.json"))
    labels = {r["command_token"]:r for r in base.read(DATA)["commands"]}
    panel = []
    for fr,link,r in zip(frames,joins,replies,strict=True):
        assert fr["uid"]==link["uid"]==r["uid"]
        assert fr["size"]==[1600,900],fr["size"]
        gt = labels[link["command"]]
        assert gt["scene_token"]==link["recording"] and gt["sample_token"]==link["camera"]
        w,l,h = gt["size"]
        quaternion = np.asarray(gt["rotation"],float)[[1,2,3,0]]
        up = Rotation.from_quat(quaternion).as_matrix()[:,2]
        assert abs(up[1])>=.8
        x,y,bw,bh = gt["2d_box"]
        panel.append(compare(fr["uid"],link["recording"],gt["obj_name"],[l,w,h],up,r["answers"],
                             fr["size"],[x,y,x+bw,y+bh]))
    assert len(panel)==seal["queries"]
    return panel,dict(qwen=readout,inputs=seal)


def describe(rows,interval=True):
    eligible = [r for r in rows if r["ratios"] is not None]
    output = dict(queries=len(rows),recordings=len({r["recording"] for r in rows}),
                  valid=len(eligible),valid_recordings=len({r["recording"] for r in eligible}),
                  statuses=dict(Counter(r["status"] for r in rows)),
                  measurable_2d=sum(r["match_2d"] is not None for r in rows))
    if not eligible:
        return output
    ratios = np.asarray([r["ratios"] for r in eligible])
    low = ratios < 1-TOLERANCE
    high = ratios > 1+TOLERANCE
    output.update(
        statistics={name:dict(median_signed_pct=100*float(np.median(ratios[:,j]-1)),
                              p25_signed_pct=100*float(np.quantile(ratios[:,j]-1,.25)),
                              p75_signed_pct=100*float(np.quantile(ratios[:,j]-1,.75)),
                              underestimated=int(low[:,j].sum()),overestimated=int(high[:,j].sum()),
                              within_tolerance=int((~(low[:,j]|high[:,j])).sum()),
                              below_gt=int((ratios[:,j]<1-1e-8).sum()),
                              above_gt=int((ratios[:,j]>1+1e-8).sum()))
                    for j,name in enumerate(AXES)},
        vertical_alignment_ge_0p9=sum(r["vertical_axis_alignment"]>=.9 for r in eligible))
    if interval and output["valid_recordings"]>1:
        keys,idx = np.unique([r["recording"] for r in eligible],return_inverse=True)
        repeats = np.random.default_rng(20261130).integers(len(keys),size=(5000,len(keys)))
        n = np.bincount(idx)[repeats].sum(axis=1)
        for j,name in enumerate(AXES):
            diff = np.bincount(idx,weights=low[:,j].astype(int)-high[:,j].astype(int))
            output["statistics"][name]["under_minus_over_ci95_pp"] = (
                np.quantile(100*diff[repeats].sum(axis=1)/n,[.025,.975]).tolist())
    return output


def summarize(rows):
    labels = sorted({r["category"] for r in rows})
    match = [r for r in rows if r["match_2d"] is not None and r["match_2d"]>=IOU_THRESHOLD]
    return dict(all=describe(rows),bbox2d_matched=describe(match),
                by_category={k:describe([r for r in rows if r["category"]==k],interval=False) for k in labels})


def run(cached_only):
    from run_qwen_3eed import check_geometry, source_paths
    source_paths(base.WORK/"assets/upstream-3eed")
    check_geometry()
    panels, three_pins = audits_3eed()
    sources = dict(three_eed=three_pins)
    panels["3EED Val"] = [r for v in panels.values() for r in v]
    mono,sources["mono3drefer"] = audits_mono()
    panels.update(mono)
    panels["Mono3DRefer combined"] = [r for v in mono.values() for r in v]
    panels["KITTI templates"],sources["kitti"] = audit_kitti()
    if not cached_only:
        panels["Talk2Car Val"],sources["talk2car"] = audit_talk()
    result = dict(revision=REVISION,
                  protocol=dict(code=base.digest(Path(__file__)), tolerance=TOLERANCE, iou2d=IOU_THRESHOLD,
                                sizes="intrinsic dimensions, height by gravity-aligned predicted axis, horizontal axes sorted",
                                volume="product of intrinsic dimensions, invariant to axis order",
                                scope="frozen raw Qwen single-object camera-box prompt, no geometric fitting"),
                  sources=sources,panels={k:summarize(r) for k,r in panels.items()})
    RUN.mkdir(parents=True,exist_ok=True)
    path = RUN/"aggregate-cached.json" if cached_only else HERE/"results.json"
    base.write(path,result)
    for label, values in result["panels"].items():
        e = values["all"]
        m = values["bbox2d_matched"]
        print(label,e["valid"],"/",e["queries"],"2D matched",m["valid"],
              {k:round(v["median_signed_pct"],2) for k,v in e["statistics"].items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-only",action="store_true")
    run(parser.parse_args().cached_only)
