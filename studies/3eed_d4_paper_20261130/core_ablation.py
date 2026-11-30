"""Replay the registered D4 and score its isolated depth-window and fitting controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_tf2_soft_ground_20261130"))
from compare import RUN as CONTROLS, base, d3, lock as controls_lock
from standalone_d4 import UngroundedEvidence
from depth_entry import prepare
from tf_regions import Region
from training_free_entry import depth_regions, fit_region
from run_qwen_3eed import D4_REGISTRATION, PREDICTION_REGISTRATIONS, registered_predictor

RUN = base.WORK / "runs/3eed-d4-paper-20261130"
ARMS = ("frozen_qwen", "D4", "all_roi", "reference_size", "qwen_yaw_only")
READER = None


def plan(*, create=False):
    parent, prior = base.checked_release(CONTROLS, "result")
    controls_lock()
    registered = PREDICTION_REGISTRATIONS["paper"]
    assert registered == PREDICTION_REGISTRATIONS["training-free"] == PREDICTION_REGISTRATIONS["d4"] == D4_REGISTRATION
    metadata = base.read(registered)
    assert metadata["variant"] == "D4" and "auxiliary_function" not in metadata["prediction_entry"]
    path = RUN / "plan.json"
    values = dict(registration=base.digest(registered), parent=prior, prior_predictions=parent["predictions"],
                  code=base.digest(Path(__file__)), arms=ARMS,
                  depth_control="All in-window points with 5-return minimum, same fit",
                  projection_control="Return the ray-selected reference before clipping",
                  yaw_control="Choose projected Qwen heading, the first pose",
                  labels_read=False)
    values["arms"] = list(ARMS)
    if create and not path.exists():
        RUN.mkdir(parents=True, exist_ok=True)
        base.write(path, values)
    assert base.read(path) == values
    return values


def init_worker():
    global READER
    d3.d2.init_worker({})
    READER = registered_predictor(base.read(D4_REGISTRATION))
    assert not hasattr(READER, "prepare_auxiliary")


def evaluate_query(args):
    item, replies = args
    frame = item["frame"]
    if item["missing"]:
        return dict(uid=item["uid"], suffix=frame["suffix"], boxes=dict.fromkeys(ARMS))
    registered = READER(frame, replies)
    scene, span = prepare(frame, replies, None)
    native = None if scene is None else scene.fallback[0]
    boxes = dict.fromkeys(ARMS, native)
    boxes["D4"] = registered["box"]
    if scene is not None and scene.window is not None:
        evidence = UngroundedEvidence(frame, None)
        evidence.raw = scene.evidence.raw
        scene = replace(scene, evidence=evidence)
        regions = depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
        indices = np.flatnonzero(evidence.g.inside(scene.uv, scene.window))
        if len(indices) >= 5:
            points = evidence.g.rigid_xyz(scene.rays[indices], evidence.raw["transform"])
            if evidence.ground is None:
                evidence.ground_scene(scene.spec, scene.size)
            boxes["all_roi"] = fit_region(scene, Region(points, indices, float(len(indices))))["box"]
        if regions:
            chosen = fit_region(scene, regions[0])
            assert chosen["box"] == registered["box"]
            boxes["reference_size"] = chosen["reference"]
            boxes["qwen_yaw_only"] = chosen["choices"][0][1]
    return dict(uid=item["uid"], suffix=frame["suffix"], boxes=boxes)


def predict(workers):
    sys.addaudithook(base.blind)
    pin = plan(create=True)
    roster, _ = base.roster()
    replies, cached = base.replies(roster)
    assert cached == base.locked()["qwen"] and not any(cached["absent"].values())
    from qwen_cache import input_key

    dest = RUN / "predictions"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, frames in roster.items():
            old = CONTROLS / "predictions" / f"{p}.json"
            stamp = old.with_suffix(".seal.json")
            assert base.digest(stamp) == pin["prior_predictions"][p]
            assert base.read(stamp)["payload"] == base.digest(old)
            tasks = ((x, None if x["missing"] else replies[input_key(x["frame"])]) for x in frames)
            rows = list(pool.map(evaluate_query, tasks, chunksize=16))
            for row, prior in zip(rows, base.read(old), strict=True):
                assert row["uid"] == prior["uid"] and row["suffix"] == prior["suffix"]
                assert row["boxes"]["D4"] == prior["arms"]["D4"]["box"], row["uid"]
            out = dest / f"{p}.json"
            base.write(out, rows)
            base.write(out.with_suffix(".seal.json"), dict(plan=base.digest(RUN / "plan.json"),
                       payload=base.digest(out), labels_read=False, queries=len(rows), exact_d4=len(rows)))
            print("Sealed registered D4 and controls", p, len(rows), flush=True)


def one_iou(args):
    from metrics import ious

    platform, row, gt = args
    return ious(gt, row["boxes"], platform, row["suffix"], d3.previous.EVALUATOR)


def score(workers):
    from score_table import summary

    plan()
    roster, inv = base.roster()
    data, seals = {}, {}
    for p, group in roster.items():
        f = RUN / "predictions" / f"{p}.json"
        stamp = f.with_suffix(".seal.json")
        receipt = base.read(stamp)
        assert receipt["plan"] == base.digest(RUN / "plan.json") and receipt["payload"] == base.digest(f)
        assert not receipt["labels_read"] and receipt["queries"] == receipt["exact_d4"] == len(group)
        values = base.read(f)
        assert [v["uid"] for v in values] == [v["uid"] for v in group]
        data[p], seals[p] = values, base.digest(stamp)
    raw = {}
    # All registered and ablation predictions are sealed before any GT access.
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for p, rows in data.items():
            path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert inv["labels"][f"{p}-val"] == base.digest(path)
            truth = {x["uid"]: x["box"] for x in base.read(path)}
            assert truth.keys() == {r["uid"] for r in rows}
            tasks = ((p, r, truth[r["uid"]]) for r in rows)
            raw[p] = list(pool.map(one_iou, tasks, chunksize=32))
            previous_path = CONTROLS / "predictions" / f"{p}.scores.json"
            for actual, before, r in zip(raw[p], base.read(previous_path), rows, strict=True):
                assert r["uid"] == before["uid"]
                assert all(actual[k]["D4"] == before[k]["D4"] for k in ("official", "oriented"))
            base.write(RUN / "predictions" / f"{p}.scores.json",
                       [dict(uid=r["uid"], **score) for r, score in zip(rows, raw[p], strict=True)])
    groups = {p: [r["recording"] for r in group] for p, group in roster.items()}
    metrics = {}
    for kind in ("official", "oriented"):
        by_platform = {p: {a: np.array([r[kind][a] for r in rows]) for a in ARMS} for p, rows in raw.items()}
        metrics[kind] = dict(
            platform={p: {a: summary(v) for a, v in vals.items()} for p, vals in by_platform.items()},
            pooled={a: summary(np.concatenate([v[a] for v in by_platform.values()])) for a in ARMS},
            versus_d4={a: d3.previous.paired({p: {"TF2": v[a], "historical_F": v["D4"]}
                                            for p, v in by_platform.items()}, groups) for a in ARMS if a != "D4"})
    path = RUN / "core-results.json"
    base.write(path, dict(metrics=metrics, counts=base.COUNTS, labels_read_after_sealing=True,
                           models_called=0, training_steps=0, exact_registered_d4=sum(map(len, data.values()))))
    base.write(RUN / "core-seal.json", dict(result=base.digest(path), plan=base.digest(RUN / "plan.json"),
                                            predictions=seals))
    print("Official pooled", metrics["official"]["pooled"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("predict", "score"))
    cli.add_argument("--workers", type=int, default=8)
    a = cli.parse_args()
    {"predict": predict, "score": score}[a.phase](a.workers)
