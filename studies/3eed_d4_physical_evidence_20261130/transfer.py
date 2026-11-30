"""Evaluate frozen geometry on an unused-recording Mono3DRefer/KITTI transfer panel."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO, RawIOBase
from pathlib import Path
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import requests

from physical_entry import base, predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_2d_pose_finalization_20261128"))
import prepare_mono as archive
from kitti_archives import save_member

RUN = base.WORK / "runs/3eed-d4-physical-evidence-20261130"
OUT = RUN / "mono-transfer"
PARQUET = RUN / "mono-train.parquet"
PARQUET_HASH = "cea5d17e9ed752de0b5ada4231439f590010296b712a4c5c7816db830a232875"
MONO_REV = "5bd11c9bd3e0174f8aced071b8661129f92a4ca9"
MONO_URL = (
    "https://huggingface.co/datasets/JadeRay-42/Mono3DRefer/resolve/"
    f"{MONO_REV}/data/train-00000-of-00001.parquet?download=true"
)
PARQUET_BYTES = 1228884505
MAX_RECORDINGS = 32
ARMS = ("frozen_qwen", "D4", "no_completion", "physical")


def stable(x):
    return sha256(("physical-evidence-transfer-20261130|" + str(x)).encode()).hexdigest()


class ColumnAsset(RawIOBase):
    """Read the pinned object by byte range so unused RGB columns stay remote."""
    def __init__(self):
        super().__init__()
        with requests.head(MONO_URL, allow_redirects=False, timeout=12) as response:
            assert response.status_code == 302
            assert response.headers["x-linked-etag"].strip('"') == PARQUET_HASH
            assert int(response.headers["x-linked-size"]) == PARQUET_BYTES
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        start = (0, self.offset, PARQUET_BYTES)[whence]
        self.offset = start + offset
        assert self.offset >= 0
        return self.offset

    def read(self, count=-1):
        lo = self.offset
        stop = PARQUET_BYTES if count < 0 else min(PARQUET_BYTES, lo+count)
        if stop <= lo:
            return b""
        hi = stop-1
        url = MONO_URL + f"&part={lo}-{hi}"
        request = Request(url, headers={"Range":f"bytes={lo}-{hi}"})
        with urlopen(request, timeout=30) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == f"bytes {lo}-{hi}/{PARQUET_BYTES}"
            value = response.read()
        assert len(value) == stop-lo
        self.offset = stop
        return value


def read_mono(columns):
    if PARQUET.is_file():
        assert base.digest(PARQUET) == PARQUET_HASH
        return pq.ParquetFile(PARQUET).read(columns=columns, use_threads=False).to_pylist()
    with ColumnAsset() as source:
        return pq.ParquetFile(source).read(columns=columns, use_threads=False).to_pylist()


def exposure():
    historical = base.WORK / "runs/2d-pose-finalization-20261128"
    old_val = base.WORK / "runs/relative-critic-v2-20261128/target/mono"
    exposure_manifest = historical / "tracking-join-private.json"
    val_rows = old_val / "label-join-private.json"
    assert base.read(historical / "mono-input-seal.json")["overlap_join"] == base.digest(exposure_manifest)
    assert base.read(old_val / "input-seal.json")["joins"] == base.digest(val_rows)
    assert base.digest(archive.PARQUET) == archive.TEST_HASH
    assert base.digest(archive.ASSETS / "devkit_object.zip") == archive.DEVKIT_HASH
    lookup = archive.raw_recordings()
    test_frames = {int(r["info"]["img_id"][0])
                   for r in pq.read_table(archive.PARQUET, columns=["info"]).to_pylist()}
    drives = {
        "KITTI Tracking": {r["raw_recording"] for r in base.read(exposure_manifest)},
        "Mono Test": {lookup[i][0] for i in test_frames},
        "Mono Val historical experiment": {r["recording"] for r in base.read(val_rows)},
    }
    return lookup, drives, dict(tracking=base.digest(exposure_manifest), test=archive.TEST_HASH,
                                val=base.digest(val_rows))


def prepare():
    lookup, drives, pins = exposure()
    excluded = set.union(*drives.values())
    meta = read_mono(["info", "calib"])
    eligible = {}
    for r in meta:
        info = r["info"]
        image = int(info["img_id"][0])
        recording = lookup[image][0]
        if recording in excluded:
            continue
        questions = archive.questions(info, image)
        if questions:
            eligible.setdefault(recording, []).append((image, questions[0]))
    picks = {recording: min(eligible[recording], key=lambda x: stable(x[0]))
             for recording in sorted(eligible, key=stable)[:MAX_RECORDINGS]}
    indices = {image: (rec, q) for rec, (image, q) in picks.items()}
    assert indices
    OUT.mkdir(exist_ok=True, parents=True)
    panel = OUT / "panel.json"
    spec = dict(code=base.digest(Path(__file__)), primary=base.digest(RUN / "protocol.json"),
                mono_source=PARQUET_HASH, revision=MONO_REV, exposure=pins,
                excluded_recordings=len(excluded), exposure_sizes={k:len(v) for k,v in drives.items()},
                metadata_frames=len(meta), eligible_recordings=len(eligible),
                eligible_frames=sum(map(len, eligible.values())), selected_recordings=len(picks),
                rule="stable hash order per recording, one image and first archived hash-ordered expression",
                sensor_check="KITTI archive member CRC and Mono image dimensions and calibration",
                selected_image_ids_hash=stable(sorted(indices)), labels_read=False)
    if not panel.exists():
        base.write(panel, spec)
    assert base.read(panel) == spec
    materials = {int(row["info"]["img_id"][0]):row for row in meta
                 if int(row["info"]["img_id"][0]) in indices}
    assert materials.keys() == indices.keys()
    rgb, lidar, camera = [archive.index_archive(n) for n in
                          ("data_object_image_2","data_object_velodyne","data_object_calib")]

    def sensors(i):
        recording, query = indices[i]
        source = materials[i]
        key = f"{i:06d}"
        dest = OUT / "sensor" / key
        dest.mkdir(exist_ok=True, parents=True)
        image, points, calib, calib_json = (dest / name for name in ("rgb.png","returns.bin","camera.txt","camera.json"))
        for asset, channel, file in ((rgb,"image_2",image),(lidar,"velodyne",points),(camera,"calib",calib)):
            url, index = asset
            file_key = f"training/{channel}/{key}{file.suffix}"
            save_member(url, index[file_key], file)
        spec, transform, checks = archive.calibration(calib.read_text())
        for name, expected in zip(("P2","R0","Tr_velo2cam"), checks, strict=True):
            np.testing.assert_allclose(source["calib"][name], expected, rtol=2e-7, atol=2e-7)
        with Image.open(image) as im:
            assert all(tuple(size) in (im.size, im.size[::-1]) for size in source["info"]["img_size"])
        base.write(calib_json, spec)
        uid = stable(query["uid"])[:24]
        row = dict(uid=uid, target="waymo", suffix=0, waymo_view="F", text=query["text"],
                   rgb=str(image), points=str(points), calibration=str(calib_json), seed=int(uid[:12],16))
        addr = dict(uid=uid, image=i, recording=recording, slot=query["slot"],
                    instance=query["instance"], transform=transform)
        digests = {str(f):base.digest(f) for f in (image,points,calib_json)}
        return row, addr, digests

    with ThreadPoolExecutor(10) as pool:
        checked = list(pool.map(sensors, sorted(indices)))
    metadata = [a for _,a,_ in checked]
    observations = [r for r,_,_ in checked]
    sensors = {f:h for _,_,batch in checked for f,h in batch.items()}
    files = {"inputs.json": observations, "joins-private.json": metadata, "sensors.json": sensors}
    for name, content in files.items():
        base.write(OUT / name, content)
    base.write(OUT / "input-seal.json", dict(plan=base.digest(panel),
        payloads={name:base.digest(OUT / name) for name in files}, labels_read=False))
    print("External panel sealed", len(observations), "distinct recordings", flush=True)


def metadata():
    receipt = base.read(OUT / "input-seal.json")
    assert receipt["labels_read"] is False and receipt["plan"] == base.digest(OUT / "panel.json")
    plan = base.read(OUT / "panel.json")
    assert plan["code"] == base.digest(Path(__file__)) and plan["primary"] == base.digest(RUN / "protocol.json")
    return receipt, plan


def infer():
    import torch

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, Path)):
            import os
            if Path(os.fsdecode(args[0])).name in {PARQUET.name, "joins-private.json", "data_object_label_2.zip"}:
                raise PermissionError("Annotations are unavailable during external prediction.")

    sys.addaudithook(guard)
    sys.addaudithook(base.blind)
    receipt, _ = metadata()
    assert all(base.digest(OUT / name) == receipt["payloads"][name] for name in ("inputs.json","sensors.json"))
    assert all(base.digest(Path(f)) == h for f,h in base.read(OUT / "sensors.json").items())
    base.source_paths(base.WORK / "assets/upstream-3eed")
    sys.path.insert(0, str(HERE.parent / "3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION
    from run_full_qwen import batch_read, load_model

    frames = base.read(OUT / "inputs.json")
    torch.set_num_threads(1)
    processor, model, limit = load_model(MODEL)
    rows = []
    with torch.inference_mode():
        for offset in range(0, len(frames), 8):
            batch = frames[offset:offset+8]
            answers = {k:batch_read(processor,model,limit,batch,k,Counter()) for k in ("2d","3d")}
            for f, a, b in zip(batch, answers["2d"], answers["3d"], strict=True):
                raw = {"2d":a, "3d":b}
                value = predict(f,raw)
                from geometry import camera, to_sensor
                box = None if b["value"] is None else to_sensor(np.asarray(b["value"]),camera(f)[2])[0].tolist()
                rows.append(dict(uid=f["uid"], boxes={**value["boxes"], "frozen_qwen":box}))
            print("External queries predicted", len(rows), flush=True)
    path = OUT / "predictions.json"
    base.write(path, rows)
    base.write(OUT / "prediction-seal.json", dict(payload=base.digest(path), inputs=base.digest(OUT/"input-seal.json"),
                                                model_revision=REVISION, model_calls=2*len(rows), labels_read=False))


def score():
    from metrics import box_geometry, oriented_iou
    from score_table import summary

    stamp = base.read(OUT / "prediction-seal.json")
    f = OUT / "predictions.json"
    assert not stamp["labels_read"] and stamp["payload"] == base.digest(f)
    assert stamp["inputs"] == base.digest(OUT / "input-seal.json")
    receipt, plan = metadata()
    join_path = OUT / "joins-private.json"
    assert receipt["payloads"][join_path.name] == base.digest(join_path)
    joins = base.read(join_path)
    lookup, known, _ = exposure()
    assert len({v["recording"] for v in joins}) == len(joins)
    assert not ({v["recording"] for v in joins} & set.union(*known.values()))
    by_id = {int(r["info"]["img_id"][0]):r
             for r in read_mono(["info","objects"])}
    labels_once = OUT / "data_object_label_2.zip"
    if not labels_once.exists():
        with urlopen(archive.BASE + "data_object_label_2.zip", timeout=30) as response:
            labels_once.write_bytes(response.read())
    label_zip = labels_once.read_bytes()
    assert sha256(label_zip).hexdigest() == "4efc76220d867e1c31bb980bbf8cbc02599f02a9cb4350effa98dbb04aaed880"
    values = {a:[] for a in ARMS}
    predictions = base.read(f)
    with ZipFile(BytesIO(label_zip)) as release:
        for row, addr in zip(predictions, joins, strict=True):
            assert row["uid"] == addr["uid"] and lookup[addr["image"]][0] == addr["recording"]
            source, slot = by_id[addr["image"]], addr["slot"]
            assert source["info"]["instance_id"][slot] == addr["instance"]
            gt = source["objects"]
            h,w,l = (gt[k][slot] for k in ("h","w","l"))
            pos, yaw = np.asarray(gt["pos"][slot],float), gt["ry"][slot]
            official = release.read(f'training/label_2/{addr["image"]:06d}.txt').decode("ascii")
            re = [np.asarray(x.split()[8:15], float) for x in official.splitlines()
                  if len(x.split()) >= 15 and x.split()[0] != "DontCare"]
            assert any(np.allclose(box,np.r_[h,w,l,pos,yaw],atol=1e-4,rtol=0) for box in re)
            inverse = np.linalg.inv(addr["transform"])
            center = inverse[:3,:3] @ (pos-np.array([0,h/2,0])) + inverse[:3,3]
            direction = inverse[:3,:3] @ np.array([np.cos(yaw),0,-np.sin(yaw)])
            truth = box_geometry(np.r_[center,l,w,h,np.arctan2(direction[1],direction[0])])
            for a in ARMS:
                box = row["boxes"][a]
                values[a].append(oriented_iou(truth,box_geometry(box)) if box is not None else 0.)
    arrays = {a:np.array(v) for a,v in values.items()}
    n = len(predictions)
    draw = np.random.default_rng(20261130).integers(n,size=(10000,n))
    ci = {}
    for a,b in (("physical","D4"),("physical","frozen_qwen"),("physical","no_completion")):
        x,y = arrays[a],arrays[b]
        delta = (x-y, (x>.25).astype(float)-(y>.25), (x>.5).astype(float)-(y>.5))
        ci[a+"_vs_"+b] = {m: np.quantile(100*d[draw].mean(axis=1),[.025,.975]).tolist()
                           for m,d in zip(("miou","acc25","acc50"),delta,strict=True)}
    data = dict(protocol=plan, prediction_seal=base.digest(OUT/"prediction-seal.json"), queries=n,
                evaluated_split="Mono3DRefer official train source, frozen external evaluation with KITTI LiDAR",
                recordings=n, disjoint_from_archived_development_recordings=True, model_calls=stamp["model_calls"],
                scores={a:summary(v) for a,v in arrays.items()}, paired=ci)
    base.write(OUT/"results.json",data)
    base.write(HERE/"transfer_results.json",data)
    print(data["scores"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare","infer","score"))
    {"prepare":prepare,"infer":infer,"score":score}[cli.parse_args().phase]()
