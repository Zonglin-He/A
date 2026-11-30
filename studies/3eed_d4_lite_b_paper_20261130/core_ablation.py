"""Compare module-level removals on the frozen Lite-B 3EED development roster."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_c3_lite_20261130"))
import c3_lite as lite
from compare_lite import RUN as PARENT
from mechanism_inputs import frozen_data, init_worker, one_iou, truth
from run_templates import CORE, Region, metrics

base = lite.base
REG = HERE.parents[1] / "QWEN_C3_LITE_B_CANDIDATE.json"
OUT = base.WORK / "runs/3eed-d4-lite-b-paper-20261130/core-ablation"
D4_REMOVAL = CORE / "module-ablation"
ARMS = ("Lite-B", "no_binding", "no_reconstruction", "D4", "no_completion")


def all_roi(evidence, spec, size, window, span, maximum):
    uv, rays = evidence.raw_data(spec, size)
    indices = np.flatnonzero(evidence.g.inside(uv, window))
    if len(indices) < 5:
        return []
    points = evidence.g.rigid_xyz(rays[indices], evidence.raw["transform"])
    return [Region(points, indices, float(len(indices)))]


def uncompleted(proof, scene, rays):
    return proof.reference, {"rollback": False}


def remove(job):
    item, replies, previous, median = job
    assert item["uid"] == previous["uid"] == median["uid"]
    frame = item["frame"]
    with patch.object(lite.legacy, "depth_regions", all_roi):
        binding_removed = lite.predict_analytic(frame, replies)["box"]
    with patch.object(lite, "complete", uncompleted):
        completion_removed = lite.predict_analytic(frame, replies)["box"]
    return dict(uid=item["uid"], suffix=frame["suffix"], boxes={
        "Lite-B": previous["boxes"]["Lite-B"], "no_binding": binding_removed,
        "no_reconstruction": median["boxes"]["no_amodal_fit"],
        "D4": previous["boxes"]["D4"], "no_completion": completion_removed})


def build(roster, replies, workers):
    sys.addaudithook(base.blind)
    original = base.read(PARENT / "predictions.seal.json")
    previous_median = base.read(D4_REMOVAL / "release-seal.json")
    output = {}
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for platform, entries in roster.items():
            f = PARENT / f"{platform}.predictions.json"
            d = D4_REMOVAL / f"{platform}.json"
            seal = d.with_suffix(".seal.json")
            assert not original["labels_read"] and original["payloads"][platform] == base.digest(f)
            assert previous_median["predictions"][platform] == base.digest(seal)
            assert base.read(seal)["payload"] == base.digest(d) and not base.read(seal)["labels_read"]
            jobs = ((row, replies[row["uid"]], p, q) for row, p, q in
                    zip(entries, base.read(f), base.read(d), strict=True))
            rows = list(pool.map(remove, jobs, chunksize=16))
            out = OUT / f"{platform}.json"
            base.write(out, rows)
            output[platform] = base.digest(out)
            print(platform, len(rows), "sealed", flush=True)
    base.write(OUT / "seal.json", dict(
        payloads=output, algorithm=base.digest(REG), runner=base.digest(Path(__file__)),
        lite=base.digest(PARENT / "predictions.seal.json"), d4_control=base.digest(D4_REMOVAL / "release-seal.json"),
        labels_read=False))


def score(roster, inventory, workers):
    seal = base.read(OUT / "seal.json")
    assert seal["algorithm"] == base.digest(REG) and seal["runner"] == base.digest(Path(__file__))
    assert not seal["labels_read"]
    files = {p: OUT / f"{p}.json" for p in roster}
    assert all(base.digest(f) == seal["payloads"][p] for p, f in files.items())
    raw = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for platform, entries in roster.items():
            labels = truth(inventory, platform)
            rows = base.read(files[platform])
            assert [v["uid"] for v in rows] == [e["uid"] for e in entries]
            jobs = ((platform, row, labels[row["uid"]]) for row in rows)
            values = list(pool.map(one_iou, jobs, chunksize=24))
            prev = base.read(PARENT / f"{platform}.scores.json")
            for r, a, b in zip(rows, values, prev, strict=True):
                assert r["uid"] == b["uid"]
                assert all(a[k][m] == b[k][m] for k in ("official","oriented") for m in ("D4","Lite-B"))
            raw[platform] = [dict(uid=r["uid"], **a) for r, a in zip(rows, values, strict=True)]
            print(platform, len(rows), "scored", flush=True)
    contrasts = tuple((arm, "Lite-B") for arm in ARMS[1:])
    result = metrics(raw, roster, ARMS, contrasts)
    base.write(HERE / "core-ablation-results.json", dict(
        setup="Frozen 3EED Val with the existing Qwen cache. Prediction seals precede GT scoring.",
        structure=dict(no_binding="Keep all calibrated returns in Qwen's 2D ROI with the same five-return minimum",
                       no_reconstruction="Keep the selected depth window, put the native upright Qwen box at its LiDAR point median",
                       D4="Keep the depth binding and original completion and skip visual alignment",
                       no_completion="Disable witness-constrained extent projection for both original and shifted boxes; keep visual alignment"),
        metrics=result, prediction_seal=base.digest(OUT / "seal.json"),
        queries={p:len(rows) for p,rows in raw.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build","score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    roster, inventory, replies, _ = frozen_data()
    if args.phase == "build":
        build(roster, replies, args.workers)
    else:
        score(roster, inventory, args.workers)
