"""Replay Mono3DRefer and evaluate a new KITTI recording-disjoint diagnostic."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "3eed_d4_c3_lite_20261130"))
from c3_lite import frozen, predict_set

prior = frozen.load_study("lite_prior_external", "3eed_d4_c3_candidate_20261130/external.py")
base = prior.base
RUN = base.WORK / "runs/3eed-d4-lite-b-paper-20261130"
REG = REPO / "QWEN_C3_LITE_B_CANDIDATE.json"
LABELS = prior.old.OUT / "data_object_label_2.zip"
ARMS = ("D4", "C3", "C4", "Lite-B", "Frozen Qwen")
MODES = ("mono-replay", "kitti-holdout")
QUERY = {"Car": "the car", "Pedestrian": "the pedestrian", "Van": "the van"}


def panel_dir(mode):
    return RUN / mode


def exposure():
    lookup, groups, pins = prior.exposure()
    joins = prior.RUN / "joins-private.json"
    assert base.read(prior.RUN / "input-seal.json")["payloads"][joins.name] == base.digest(joins)
    groups["C3 Mono3DRefer replay"] = {r["recording"] for r in base.read(joins)}
    pins["c3_mono_join"] = base.digest(joins)
    return lookup, groups, pins


def seal_panel(mode, panels, data, joins, sensor_hashes):
    out = panel_dir(mode)
    out.mkdir(parents=True, exist_ok=True)
    values = {"inputs.json": data, "joins-private.json": joins,
              "sensors.json": sensor_hashes, "panel.json": panels}
    for filename, value in values.items():
        base.write(out / filename, value)
    base.write(out / "input-seal.json", dict(
        payloads={k: base.digest(out / k) for k in values},
        registry=base.digest(REG), runner=base.digest(Path(__file__)),
        geometry_ground_truth_passed_to_inference=False))


def prepare_mono():
    _, panel = prior.verify_panel()
    rows = {name: base.read(prior.RUN / name) for name in
            ("inputs.json", "joins-private.json", "sensors.json")}
    seal_panel("mono-replay", dict(
        queries=panel["queries"], recordings=panel["recordings"],
        language="Archived natural-language expressions",
        project_previously_exposed=True, prior_panel=base.digest(prior.RUN / "panel.json"),
        prior_prediction_seal=base.digest(prior.RUN / "prediction-seal.json")),
        rows["inputs.json"], rows["joins-private.json"], rows["sensors.json"])


def prepare_kitti():
    lookup, groups, pins = exposure()
    denied = set.union(*groups.values())
    assert base.digest(LABELS) == prior.LABEL_HASH
    eligible = []
    with ZipFile(LABELS) as archive:
        for index, (recording, frame) in sorted(lookup.items()):
            if recording in denied:
                continue
            key = f"{index:06d}"
            rows = [line.split()[:8] for line in
                    archive.read(f"training/label_2/{key}.txt").decode().splitlines()]
            counts = Counter(line[0] for line in rows)
            for slot, row in enumerate(rows):
                category, truncation, occlusion = row[:3]
                if category in QUERY and counts[category] == 1 and float(truncation) <= .30:
                    if int(occlusion) <= 1 and float(row[7])-float(row[5]) >= 25:
                        eligible.append((key, recording, frame, slot, category))
    recordings = {row[1] for row in eligible}
    assert eligible and not (recordings & denied)
    rgb, lidar, calib = [prior.old.archive.index_archive(k) for k in
                         ("data_object_image_2", "data_object_velodyne", "data_object_calib")]

    def download(row):
        key, recording, frame, slot, category = row
        folder = panel_dir("kitti-holdout") / "sensors" / key
        folder.mkdir(exist_ok=True, parents=True)
        writes = [(folder / "rgb.png", rgb, "image_2"),
                  (folder / "returns.bin", lidar, "velodyne"),
                  (folder / "calib.txt", calib, "calib")]
        for path, (url, members), group in writes:
            prior.old.save_member(url, members[f"training/{group}/{key}{path.suffix}"], path)
        picture, points, camera = (x[0] for x in writes)
        with Image.open(picture) as image:
            image.verify()
        params, transform, _ = prior.old.archive.calibration(camera.read_text())
        param_path = folder / "calib.json"
        base.write(param_path, params)
        uid = prior.stable(("lite-b-kitti-holdout", key, slot))[:24]
        data = dict(uid=uid, target="waymo", suffix=0, waymo_view="F", text=QUERY[category],
                    rgb=str(picture), points=str(points), calibration=str(param_path),
                    seed=int(uid[:12], 16))
        join = dict(uid=uid, image=int(key), recording=recording, frame_number=frame,
                    slot=slot, category=category, transform=transform)
        return data, join, {str(f): base.digest(f) for f in (picture, points, param_path)}

    with ThreadPoolExecutor(10) as pool:
        data, joins, hashes = zip(*pool.map(download, eligible), strict=True)
    sensor_hashes = {f: digest for group in hashes for f, digest in group.items()}
    seal_panel("kitti-holdout", dict(
        queries=len(data), recordings=len(recordings),
        language="Class-only templates, one uniquely labelled instance per class and frame",
        preparation_label_fields="category, occlusion, truncation and 2D height only",
        member_rule="All matching KITTI Object rows: truncation <= 0.30, occlusion <= 1, bbox height >= 25px",
        classes=dict(Counter(row[-1] for row in eligible)),
        excluded_recordings=len(denied), excluded_by={k: len(v) for k, v in groups.items()},
        audit_pins=pins, membership=prior.stable(sorted(eligible)), audited_recording_overlap=0,
        project_previously_exposed=False, label_sha256=prior.LABEL_HASH),
        data, joins, sensor_hashes)


def verify(mode, scoring=False):
    out = panel_dir(mode)
    seal = base.read(out / "input-seal.json")
    assert seal["registry"] == base.digest(REG) and seal["runner"] == base.digest(Path(__file__))
    for path, digest in seal["payloads"].items():
        if scoring or path != "joins-private.json":
            assert digest == base.digest(out / path)
    return out, base.read(out / "panel.json")


def infer(modes):
    import torch

    def guard(event, args):
        if event == "open" and isinstance(args[0], (bytes, str, Path)):
            path = Path(os.fsdecode(args[0]))
            if path.name in {"joins-private.json", LABELS.name} or path.suffix == ".parquet":
                raise PermissionError("No evaluation labels may be opened during inference.")

    sys.addaudithook(guard)
    sys.addaudithook(base.blind)
    registry = base.read(REG)
    for key in ("entry", "method", "d4", "c3"):
        pin = registry[key]
        assert base.digest(REPO / pin["file"]) == pin["sha256"]
    base.tf.configure()
    sys.path.insert(0, str(HERE.parent / "3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION
    from run_full_qwen import batch_read, load_model
    from cray_simple import geometry

    assert REVISION == registry["qwen_revision"]
    assets = []
    for mode in modes:
        out, panel = verify(mode)
        assert all(base.digest(Path(path)) == h for path, h in base.read(out / "sensors.json").items())
        frames = base.read(out / "inputs.json")
        assert len(frames) == panel["queries"] == len({f["uid"] for f in frames})
        assets.append((mode, out, frames))
    processor, model, limit = load_model(MODEL)
    for mode, out, frames in assets:
        previous = base.read(prior.RUN / "predictions.json") if mode == "mono-replay" else None
        payload = []
        cache = []
        replay = Counter()
        for offset in range(0, len(frames), 8):
            batch = frames[offset:offset+8]
            with torch.inference_mode():
                estimate = {t: batch_read(processor, model, limit, batch, t, Counter()) for t in ("2d", "3d")}
            for frame, two, three in zip(batch, estimate["2d"], estimate["3d"], strict=True):
                answers = {"2d": two, "3d": three}
                same = frozen.predict_all(frame, answers)
                lite = predict_set(frame, answers, ("Lite-B",))
                boxes = {arm: same["boxes"][arm] for arm in ("D4", "C3", "C4")}
                assert boxes["D4"] == lite["boxes"]["D4"]
                boxes["Lite-B"] = lite["boxes"]["Lite-B"]
                native = three["value"]
                boxes["Frozen Qwen"] = None if native is None else geometry.to_sensor(
                    np.asarray(native), geometry.camera(frame)[2])[0].tolist()
                if previous is not None:
                    stored = previous[len(payload)]
                    assert stored["uid"] == frame["uid"]
                    for arm in ("D4", "C3", "C4", "Frozen Qwen"):
                        previous_arm = "frozen_qwen" if arm == "Frozen Qwen" else arm
                        replay[arm] += boxes[arm] == stored["boxes"][previous_arm]
                payload.append(dict(uid=frame["uid"], boxes=boxes,
                                    accepted=lite["selected"]["Lite-B"] > 0,
                                    attempted=lite["attempted"]["Lite-B"],
                                    rollback=lite["rollback"]["Lite-B"]))
                cache.append(dict(uid=frame["uid"], answers=answers))
            print(mode, len(payload), "/", len(frames), flush=True)
        if previous is not None:
            assert all(replay[arm] == len(frames) for arm in ("D4", "C3", "C4", "Frozen Qwen")), replay
        base.write(out / "predictions.json", payload)
        base.write(out / "qwen-cache.json", cache)
        base.write(out / "prediction-seal.json", dict(
            inputs=base.digest(out / "input-seal.json"), revision=REVISION,
            payload=base.digest(out / "predictions.json"), cache=base.digest(out / "qwen-cache.json"),
            model_calls=2*len(frames), historical_exact_replay=dict(replay), labels_read=False))


def iou_panel(joins, rows, mono_rows, official):
    from metrics import box_geometry, oriented_iou

    results = {a: [] for a in ARMS}
    for link, row in zip(joins, rows, strict=True):
        i, slot = link["image"], link["slot"]
        assert link["uid"] == row["uid"]
        body = [x.split() for x in official.read(f"training/label_2/{i:06d}.txt").decode().splitlines()]
        if mono_rows is None:
            assert body[slot][0] == link["category"]
            h, w, l, x, y, z, yaw = map(float, body[slot][8:15])
            pos = np.array([x, y, z])
        else:
            source = mono_rows[i]
            assert source["info"]["instance_id"][slot] == link["instance"]
            gt = source["objects"]
            h, w, l = (gt[k][slot] for k in ("h", "w", "l"))
            pos, yaw = np.asarray(gt["pos"][slot], float), gt["ry"][slot]
            official_locations = [np.asarray(x[8:15], float) for x in body if x[0] != "DontCare"]
            assert any(np.allclose(v, np.r_[h,w,l,pos,yaw], atol=1e-4, rtol=0) for v in official_locations)
        inv = np.linalg.inv(link["transform"])
        center = inv[:3,:3] @ (pos - np.array([0,h/2,0])) + inv[:3,3]
        direction = inv[:3,:3] @ np.array([np.cos(yaw), 0, -np.sin(yaw)])
        target = box_geometry(np.r_[center, l, w, h, np.arctan2(direction[1], direction[0])])
        for arm in ARMS:
            box = row["boxes"][arm]
            results[arm].append(0. if box is None else oriented_iou(target, box_geometry(box)))
    return {arm: np.asarray(values) for arm, values in results.items()}


def score(modes):
    base.tf.configure()
    from score_table import summary

    assert base.digest(LABELS) == prior.LABEL_HASH
    for mode in modes:
        out, panel = verify(mode, scoring=True)
        receipt = base.read(out / "prediction-seal.json")
        assert not receipt["labels_read"] and receipt["payload"] == base.digest(out / "predictions.json")
        assert receipt["inputs"] == base.digest(out / "input-seal.json")
        joins, rows = (base.read(out / k) for k in ("joins-private.json","predictions.json"))
        lookup, groups, _ = exposure()
        assert len(joins) == len(rows) == panel["queries"]
        assert all(lookup[r["image"]] == (r["recording"], r["frame_number"]) for r in joins)
        mono = None
        if mode == "kitti-holdout":
            assert not ({r["recording"] for r in joins} & set.union(*groups.values()))
        else:
            mono = {int(r["info"]["img_id"][0]): r for r in prior.old.read_mono(["info", "objects"])}
        with ZipFile(LABELS) as official:
            scores = iou_panel(joins, rows, mono, official)
        names, ids = np.unique([r["recording"] for r in joins], return_inverse=True)
        assert len(names) == panel["recordings"]
        counts = np.bincount(ids)
        sampled = np.random.default_rng(20261130).integers(len(names), size=(10000, len(names)))
        denominator = counts[sampled].sum(1)
        paired = {}
        for a, b in (("Lite-B","D4"),("Lite-B","C3"),("Lite-B","C4"),("C3","D4")):
            paired[f"{a} vs {b}"] = {}
            for metric, aa, bb in (("miou",scores[a],scores[b]),
                                  ("acc25",scores[a]>.25,scores[b]>.25),
                                  ("acc50",scores[a]>.50,scores[b]>.50)):
                delta = aa.astype(float)-bb.astype(float)
                bootstrap = 100*np.bincount(ids,weights=delta)[sampled].sum(1)/denominator
                paired[f"{a} vs {b}"][metric] = dict(pp=100*float(delta.mean()),
                                                    ci95=np.quantile(bootstrap,[.025,.975]).tolist())
        strata = {}
        if mode == "kitti-holdout":
            for category in panel["classes"]:
                select = np.asarray([r["category"] == category for r in joins])
                strata[category] = dict(queries=int(select.sum()), recordings=len(set(ids[select])),
                                        scores={a: summary(v[select]) for a, v in scores.items()})
        result = dict(panel=panel, prediction_seal=base.digest(out / "prediction-seal.json"),
                      model_calls=receipt["model_calls"], historical_exact_replay=receipt["historical_exact_replay"],
                      scores={a: summary(v) for a, v in scores.items()}, paired=paired, strata=strata,
                      recording_macro_miou={a: 100*float((np.bincount(ids,weights=v)/counts).mean())
                                            for a,v in scores.items()},
                      attempted=sum(r["attempted"] for r in rows), accepted=sum(r["accepted"] for r in rows),
                      rollback=sum(r["rollback"] for r in rows))
        base.write(out / "scores-private.json", [
            dict(uid=row["uid"], iou={a: float(v[j]) for a,v in scores.items()}) for j,row in enumerate(rows)])
        base.write(HERE / f"{mode}_results.json", result)
        print(mode, result["scores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","infer","score"))
    parser.add_argument("mode", choices=(*MODES,"all"))
    args = parser.parse_args()
    modes = MODES if args.mode == "all" else (args.mode,)
    if args.action == "prepare":
        for mode in modes:
            (prepare_mono if mode == "mono-replay" else prepare_kitti)()
    else:
        {"infer":infer,"score":score}[args.action](modes)
