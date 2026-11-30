"""Predict and evaluate the two cache-only depth-window controls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from window_arms import D5_LAMBDA, MIN_SUPPORT, WIDTH_FACTOR, d3, predict_windows

HERE = Path(__file__).resolve().parent
base = d3.base
RUN = base.WORK / "runs/3eed-tf2-soft-ground-20261130"
PARENT = "e184a4791564ca6af50002cd011943ad038a7dc1"
ARMS = ("D2", "D3", "D4", "D5")
PAIRS = (("D4", "D3"), ("D5", "D3"), ("D5", "D4"), ("D4", "D2"), ("D5", "D2"))
METRICS = ("acc25", "acc50", "miou")


def lock(*, create=False):
    source = d3.locked()
    receipt, release = base.checked_release(d3.RUN, "result")
    assert receipt["plan"] == base.digest(d3.RUN / "plan.json")
    assert receipt["analysis"] == d3.analysis_pin(receipt["vision"])
    code = ("PROTOCOL.json", "window_arms.py", "compare.py")
    value = dict(parent_commit=PARENT, d3_release=release, d3=receipt, datasets=source["pins"]["inventory"],
                 qwen=source["pins"]["qwen"], lambda_D5=D5_LAMBDA, min_support=MIN_SUPPORT, width=WIDTH_FACTOR,
                 code={f: base.digest(HERE / f) for f in code}, counts=base.COUNTS)
    path = RUN / "lock.json"
    if create and not path.exists():
        RUN.mkdir(parents=True, exist_ok=True)
        base.write(path, value)
    assert base.read(path) == value
    return value


def original(platform, pins):
    path = d3.RUN / "predictions" / f"{platform}.json"
    stamp = path.with_suffix(".seal.json")
    proof = base.read(stamp)
    assert base.digest(stamp) == pins["d3"]["predictions"][platform]
    assert base.digest(path) == proof["payload"] and not proof["labels_read"]
    assert proof["n"] == base.COUNTS[platform] and proof["vision"] == pins["d3"]["vision"]
    return base.read(path)


def predict(job):
    row, reply = job
    frame = row["frame"]
    if row["missing"]:
        from depth_entry import fallback

        out = {a: fallback(None, "missing_input") for a in ARMS[2:]}
        changed, marked = False, 0
    else:
        key = frame["rgb_sha"]
        out, changed, marked = predict_windows(frame, reply, d3.d2.GRIDS[key], d3.MASKS[key])
    return dict(uid=row["uid"], suffix=frame["suffix"], changed_window=changed, marked=marked, arms=out)


def build(workers):
    sys.addaudithook(base.blind)
    pins = lock(create=True)
    roster, _ = base.roster()
    replies, cached = base.replies(roster)
    assert cached == base.locked()["qwen"] and not any(cached["absent"].values())
    from qwen_cache import input_key

    prior, vision = d3.vision_cache(d3.locked())
    assert vision == pins["d3"]["vision"]
    masks = {k: d3.rasterize(x["polygons"], x["grid"]) for k, x in prior.items()}
    dest = RUN / "predictions"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=d3.init_masks, initargs=(d3.d2.grids(), masks)) as pool:
        for p, values in roster.items():
            archive = original(p, pins)
            jobs = ((r, None if r["missing"] else replies[input_key(r["frame"])]) for r in values)
            rows = list(pool.map(predict, jobs, chunksize=16))
            for r, old in zip(rows, archive, strict=True):
                assert r["uid"] == old["uid"] and r["suffix"] == old["suffix"]
                a, b = r["arms"]["D4"], r["arms"]["D5"]
                assert r["marked"] == old["D3"]["removed"]
                assert a["checked_sites"] == b["checked_sites"] == old["D3"]["checked_sites"]
                assert a["readout"] == b["readout"] and max(a["candidate_count"], b["candidate_count"]) <= 2
                if not r["changed_window"]:
                    assert a == b
                for arm in ("D2", "D3"):
                    r["arms"][arm] = old[arm]
            path = dest / f"{p}.json"
            base.write(path, rows)
            base.write(path.with_suffix(".seal.json"), dict(lock=base.digest(RUN / "lock.json"),
                       payload=base.digest(path), parent=pins["d3"]["predictions"][p],
                       n=len(rows), labels_read=False))
            print("Sealed", p, len(rows), flush=True)


def score_row(value):
    from metrics import ious

    p, row, gt = value
    boxes = {a: row["arms"][a]["box"] for a in ARMS}
    return dict(uid=row["uid"], **ious(gt, boxes, p, row["suffix"], d3.previous.EVALUATOR))


def describe(rows):
    routes = {a: Counter(r["arms"][a]["readout"] for r in rows) for a in ARMS}
    recovered = [r for r in rows if r["arms"]["D3"]["readout"] == "qwen_fallback"
                 and r["arms"]["D4"]["readout"] == "depth_only"]
    return dict(routes=routes, changed_windows=sum(r["changed_window"] for r in rows),
                changed_boxes=sum(r["arms"]["D4"]["box"] != r["arms"]["D5"]["box"] for r in rows),
                recovered_d3_fallbacks=len(recovered))


def aggregate(kind, book, groups):
    from score_table import summary

    values = {p: {a: np.array([r[kind][a] for r in rows]) for a in ARMS} for p, rows in book.items()}
    by_platform = {a: {p: summary(v[a]) for p, v in values.items()} for a in ARMS}
    pooled = {a: summary(np.concatenate([v[a] for v in values.values()])) for a in ARMS}
    macro = {a: {m: float(np.mean([r[m] for r in by_platform[a].values()])) for m in METRICS} for a in ARMS}
    intervals = {}
    for a, b in PAIRS:
        paired = {p: {"TF2": v[a], "historical_F": v[b]} for p, v in values.items()}
        intervals[f"{a}-{b}"] = d3.previous.paired(paired, groups)
    return dict(platform=by_platform, pooled=pooled, macro=macro, paired=intervals)


def score(workers):
    pins = lock()
    roster, inventory = base.roster()
    predictions, seals = {}, {}
    # Validate all sealed query predictions before any target annotation read.
    for p, cases in roster.items():
        path = RUN / "predictions" / f"{p}.json"
        stamp = path.with_suffix(".seal.json")
        proof = base.read(stamp)
        assert not proof["labels_read"] and proof["lock"] == base.digest(RUN / "lock.json")
        assert proof["payload"] == base.digest(path) and proof["parent"] == pins["d3"]["predictions"][p]
        assert proof["n"] == len(cases)
        values = base.read(path)
        assert [r["uid"] for r in values] == [r["uid"] for r in cases]
        predictions[p], seals[p] = values, base.digest(stamp)

    results = {}
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for p, rows in predictions.items():
            path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert inventory["labels"][f"{p}-val"] == base.digest(path)
            gt = {x["uid"]: x["box"] for x in base.read(path)}
            assert gt.keys() == {r["uid"] for r in rows}
            tasks = ((p, row, gt[row["uid"]]) for row in rows)
            results[p] = list(pool.map(score_row, tasks, chunksize=32))
            parent_scores = base.read(d3.RUN / "predictions" / f"{p}.scores.json")
            for actual, old in zip(results[p], parent_scores, strict=True):
                assert actual["uid"] == old["uid"]
                for kind in ("official", "oriented"):
                    assert all(actual[kind][a] == old[kind][a] for a in ("D2", "D3"))
            base.write(RUN / "predictions" / f"{p}.scores.json", results[p])
            print("Scored", p, len(rows), flush=True)

    groups = {p: [r["recording"] for r in cases] for p, cases in roster.items()}
    metrics = {kind: aggregate(kind, results, groups) for kind in ("official", "oriented")}
    original_metrics = base.read(d3.RUN / "results.json")["metrics"]
    for kind in metrics:
        for group in ("platform", "pooled", "macro"):
            assert all(metrics[kind][group][a] == original_metrics[kind][group][a] for a in ("D2", "D3"))
    output = RUN / "results.json"
    base.write(output, dict(metrics=metrics, counts=base.COUNTS,
                           recordings={p: len(set(ids)) for p, ids in groups.items()},
                           audit={p: describe(rows) for p, rows in predictions.items()},
                           model_calls=0, training_steps=0))
    base.write(RUN / "release-seal.json", dict(result=base.digest(output), predictions=seals,
                                               lock=base.digest(RUN / "lock.json")))
    print(metrics["official"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    {"build": build, "score": score}[args.phase](args.workers)
