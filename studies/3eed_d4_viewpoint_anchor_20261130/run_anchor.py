"""Seal D4 viewpoint ablation predictions and score them on the full Val roster."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from anchor_geometry import ARMS, fit_regions

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_center_diagnosis_20261130"))
from diagnose import CENTER, CORE, D4_REGISTRATION, UngroundedEvidence, base, d3, depth_regions, init_worker
from diagnose import one_iou, prepare, summary, validate_rows

RUN = base.WORK / "runs/3eed-d4-viewpoint-anchor-20261130"
ORACLES = {"gt_x": (0,), "gt_y": (1,), "gt_xy": (0, 1), "gt_z": (2,), "gt_center": (0, 1, 2)}
VIEWS = {"above": -1, "inside": 0, "below": 1}
KINDS = ("official", "oriented")


def inputs():
    core = base.read(CORE / "core-seal.json")
    assert core["plan"] == base.digest(CORE / "plan.json")
    assert core["result"] == base.digest(CORE / "core-results.json")
    assert base.read(CORE / "plan.json")["registration"] == base.digest(D4_REGISTRATION)
    roster, inventory = base.roster()
    protocol = dict(
        core=base.digest(CORE / "core-seal.json"), registration=base.digest(D4_REGISTRATION),
        code={name: base.digest(HERE / name) for name in ("anchor_geometry.py", "run_anchor.py")},
        roster={p: inventory["inputs"][f"{p}-val"] for p in roster},
        axes={a: list(coords) for a, coords in ORACLES.items()},
        arms={a: list(flags) for a, flags in ARMS.items()},
        reference_modes="observer relative to selected support extrema in native upright frame",
        projection_modes="observer relative to reference box along local axes",
        fallback="Original D4 fallback and first-intersection rollback",
        controls="Original cached Qwen responses, original depth window and yaw ranking",
        split="Full available 3EED Val, used in development",
    )
    RUN.mkdir(parents=True, exist_ok=True)
    lock = RUN / "protocol.json"
    if not lock.exists():
        base.write(lock, protocol)
    assert base.read(lock) == protocol
    frozen = {}
    for p, group in roster.items():
        file = CORE / "predictions" / f"{p}.json"
        stamp = file.with_suffix(".seal.json")
        proof = base.read(stamp)
        assert core["predictions"][p] == base.digest(stamp)
        assert proof["payload"] == base.digest(file) and proof["labels_read"] is False
        frozen[p] = base.read(file)
        validate_rows(frozen[p], group)
    return roster, inventory, frozen


def stored_scores(platform, rows):
    official = base.read(CORE / "predictions" / f"{platform}.scores.json")
    assert [r["uid"] for r in official] == [r["uid"] for r in rows]
    return official


def targets(platform, inventory, rows):
    labels = base.TABLE / "labels-offline" / f"{platform}-val.json"
    assert base.digest(labels) == inventory["labels"][f"{platform}-val"]
    lookup = {r["uid"]: r["box"] for r in base.read(labels)}
    assert lookup.keys() == {r["uid"] for r in rows}
    return lookup


def oracle_row(task):
    platform, row, gt = task
    pred = row["boxes"]["D4"]
    boxes = dict.fromkeys(("D4", *ORACLES), pred)
    if pred is not None:
        for name, coordinates in ORACLES.items():
            replacement = pred.copy()
            for j in coordinates:
                replacement[j] = gt[j]
            boxes[name] = replacement
    scores = one_iou((platform, dict(suffix=row["suffix"], boxes=boxes), gt))
    error = None if pred is None else (np.asarray(pred[:3]) - gt[:3]).tolist()
    return dict(uid=row["uid"], residual=error, **scores)


def predict_row(task):
    item, reply, frozen = task
    frame = item["frame"]
    boxes = dict.fromkeys(ARMS, frozen["boxes"]["D4"])
    result = dict(uid=item["uid"], suffix=frame["suffix"], boxes=boxes, mode=None, details={})
    scene, span = prepare(frame, reply, None)
    if scene is None:
        assert boxes["D4"] is None
        return result
    if scene.window is None:
        assert boxes["D4"] == scene.fallback[0]
        return result
    evidence = UngroundedEvidence(frame, None)
    evidence.raw = scene.evidence.raw
    scene = replace(scene, evidence=evidence)
    regions = depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
    if not regions:
        assert boxes["D4"] == scene.fallback[0]
        return result
    mode, outcomes = fit_regions(scene, regions[0])
    original = outcomes["D4"]
    assert original["box"] == frozen["boxes"]["D4"], item["uid"]
    assert original["reference"] == frozen["boxes"]["reference_size"], item["uid"]
    for a, outcome in outcomes.items():
        boxes[a] = outcome.pop("box")
        outcome["reference_z"] = outcome.pop("reference")[2]
    result.update(mode=mode, details=outcomes)
    return result


def scored_row(task):
    p, row, gt = task
    values = one_iou((p, row, gt))
    error = {a: None if box is None else (np.asarray(box[:3])-gt[:3]).tolist()
             for a, box in row["boxes"].items()}
    return dict(uid=row["uid"], mode=row["mode"], details=row["details"], errors=error, **values)


def subsets(raw):
    return {**raw, "pooled": [row for group in raw.values() for row in group]}


def metrics(raw, roster, arms, extra_pairs=()):
    groups = {p: [r["recording"] for r in v] for p, v in roster.items()}
    parts = subsets(raw)
    comparisons = [(a, "D4") for a in arms if a != "D4"] + list(extra_pairs)
    out = {}
    for kind in KINDS:
        values = {p: {a: np.array([r[kind][a] for r in rows]) for a in arms} for p, rows in parts.items()}
        out[kind] = dict(
            scores={p: {a: summary(v) for a, v in aa.items()} for p, aa in values.items()},
            paired={f"{a}_vs_{b}": d3.previous.paired({
                p: {"TF2": values[p][a], "historical_F": values[p][b]} for p in raw
            }, groups) for a, b in comparisons},
        )
    return out


def center(errors):
    vectors = np.asarray([v for v in errors if v is not None])
    if not len(vectors):
        return dict(n=0)
    absolute = np.abs(vectors)
    distance = np.linalg.norm(vectors, axis=1)
    xy = np.linalg.norm(vectors[:, :2], axis=1)
    return dict(n=len(vectors), signed_median_xyz_m=np.median(vectors, axis=0).tolist(),
                absolute_mae_xyz_m=absolute.mean(axis=0).tolist(),
                absolute_median_xyz_m=np.median(absolute, axis=0).tolist(),
                horizontal_median_m=float(np.median(xy)), total_median_m=float(np.median(distance)),
                center_error_gt_1m=int((distance > 1).sum()),
                vertical_error_gt_1m=int((absolute[:, 2] > 1).sum()),
                above_gt=int((vectors[:, 2] > 0).sum()))


def cohort(rows):
    if not rows:
        return dict(n=0)
    active = [r for r in rows if r["mode"] is not None]
    diagnostics = {}
    for a in ARMS:
        value = [r["details"][a] for r in active]
        diagnostics[a] = dict(
            projectable=sum(r["projectable"] for r in value),
            contracted=sum(r["contracted"] for r in value),
            rollback=sum(r["rollback"] for r in value),
            yaw_switch=sum(r["details"][a]["yaw"] != r["details"]["D4"]["yaw"] for r in active),
            projection_mode={name: sum(r["projection_mode"] == mode for r in value)
                             for name, mode in VIEWS.items()},
            no_reference_hit=sum(r["projection_mode"] is None for r in value),
        )
    return dict(n=len(rows), active=len(active), geometry=diagnostics,
                center={a: center([r["errors"][a] for r in rows]) for a in ARMS},
                official={a: summary(np.array([r["official"][a] for r in rows])) for a in ARMS},
                oriented={a: summary(np.array([r["oriented"][a] for r in rows])) for a in ARMS})


def oracle(workers):
    roster, inventory, frozen = inputs()
    full = base.read(CENTER / "results.json")
    assert full["core"] == base.digest(CORE / "core-seal.json")
    raw = {}
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for p, rows in frozen.items():
            gt = targets(p, inventory, rows)
            raw[p] = list(pool.map(oracle_row, ((p, r, gt[r["uid"]]) for r in rows), chunksize=24))
            prior = base.read(CENTER / f"{p}.diagnosis.json")
            for r, original in zip(raw[p], prior, strict=True):
                assert original["uid"] == r["uid"]
                assert all(r[k][a] == original[k][a] for k in KINDS for a in ("D4", "gt_center"))
            base.write(RUN / f"{p}.oracle.json", raw[p])
            print(p, "axis oracle scored", len(rows), flush=True)
    values = dict(metrics=metrics(raw, roster, ("D4", *ORACLES)),
                  center={p: center([r["residual"] for r in rows]) for p, rows in subsets(raw).items()})
    base.write(RUN / "oracle-results.json", values)
    print(values["metrics"]["official"]["scores"]["pooled"], flush=True)


def predict(workers):
    sys.addaudithook(base.blind)
    from qwen_cache import input_key

    roster, _, frozen = inputs()
    replies, cached = base.replies(roster)
    assert cached == base.locked()["qwen"] and not any(cached["absent"].values())
    payloads = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, group in roster.items():
            jobs = ((r, None if r["missing"] else replies[input_key(r["frame"])], row)
                    for r, row in zip(group, frozen[p], strict=True))
            rows = list(pool.map(predict_row, jobs, chunksize=12))
            assert [r["uid"] for r in rows] == [r["uid"] for r in group]
            file = RUN / f"{p}.predictions.json"
            base.write(file, rows)
            payloads[p] = base.digest(file)
            print(p, "predictions sealed", len(rows), flush=True)
    base.write(RUN / "prediction-seal.json", dict(
        protocol=base.digest(RUN / "protocol.json"), payloads=payloads, labels_read=False))


def score(workers):
    roster, inventory, frozen = inputs()
    seal_file = RUN / "prediction-seal.json"
    seal = base.read(seal_file)
    assert seal["protocol"] == base.digest(RUN / "protocol.json") and seal["labels_read"] is False
    predictions = {}
    for p, rows in frozen.items():
        file = RUN / f"{p}.predictions.json"
        assert base.digest(file) == seal["payloads"][p]
        predictions[p] = base.read(file)
        assert [r["uid"] for r in predictions[p]] == [r["uid"] for r in rows]
    raw = {}
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for p, rows in predictions.items():
            gt = targets(p, inventory, rows)
            raw[p] = list(pool.map(scored_row, ((p, r, gt[r["uid"]]) for r in rows), chunksize=24))
            old = stored_scores(p, rows)
            assert all(r["uid"] == prev["uid"] and all(r[k]["D4"] == prev[k]["D4"] for k in KINDS)
                       for r, prev in zip(raw[p], old, strict=True))
            base.write(RUN / f"{p}.scored.json", raw[p])
            print(p, "official replay and variants scored", len(rows), flush=True)
    domains = {}
    for p, rows in subsets(raw).items():
        domains[p] = dict(all_queries=cohort(rows), fitted=cohort([r for r in rows if r["mode"] is not None]),
                          by_support_view={a: cohort([r for r in rows if r["mode"] == mode])
                                           for a, mode in VIEWS.items()})
    data = dict(
        protocol=base.read(RUN / "protocol.json"), prediction_seal=base.digest(seal_file),
        recordings={p: len({r["recording"] for r in rows}) for p, rows in roster.items()},
        model_calls=0, training_steps=0,
        oracle=base.read(RUN / "oracle-results.json"),
        ablation=metrics(raw, roster, ARMS, (("both_view", "reference_view"), ("both_view", "projection_view"))),
        cohorts=domains,
    )
    base.write(RUN / "results.json", data)
    base.write(HERE / "results.json", data)
    print(data["ablation"]["official"]["scores"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("oracle", "predict", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    {"oracle": oracle, "predict": predict, "score": score}[args.phase](args.workers)
