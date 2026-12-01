"""Seal full-val predictions, score, and time each standalone optimizer variant."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter_ns
import sys

import numpy as np

from reconstruction import ARMS, HERE, bind_frame, reconstruct
from run_p3 import BASE, OUT as FROZEN, QP, archived, init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = BASE.WORK / "runs/3eed-p3-reconstruction-ablation-20261130"
METRICS = {"acc25": .25, "acc50": .50, "miou": None}
NS_PER_MS = 1e6
TIMING_REPEATS = 3
TIMING_CASES = 60


def protocol():
    root = HERE.parents[1]
    path = root / "QWEN_P3_CANDIDATE.json"
    reg = BASE.read(path)
    for pin in (reg["entry"], *reg["dependency_pins"]):
        assert BASE.digest(root / pin["file"]) == pin["sha256"]
    return dict(code={name: BASE.digest(HERE / name) for name in ("reconstruction.py", "evaluate.py")},
                frozen_p3=BASE.digest(path), frozen_predictions=BASE.digest(FROZEN / "seal.json"),
                support=BASE.digest(QP / "predictions.seal.json"),
                evaluator=BASE.digest(BASE.WORK / "assets/upstream-3eed/utils/eval_det.py"),
                methods={name: asdict(variant) for name, variant in ARMS.items()},
                input_size_factor=1.0, prior_exposure=True, new_qwen_calls=0, training_steps=0,
                bootstrap_draws=5000, bootstrap_seed=20261130, timing_cases_per_platform=TIMING_CASES,
                timing_repeats=TIMING_REPEATS)


def predict_row(job):
    item, original, support = job
    assert item["uid"] == original["uid"] == support["uid"]
    scene, world, ids = bind_frame(item["frame"], item["answers"])
    digest = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() if len(ids) else None
    assert len(ids) == original["support"] == support["support"] and digest == support["support_digest"]
    outs = {name: reconstruct(scene, world, ids, variant) for name, variant in ARMS.items()}
    boxes = {name: out[0] for name, out in outs.items()}
    trace = {name: out[1] for name, out in outs.items()}
    assert boxes["P3"] == original["boxes"]["P3"]
    assert (trace["P3"][1] == 0) == original["p3_fallback"]
    assert boxes["P3"] is None or np.isfinite(boxes["P3"]).all()
    assert trace["no_ray"][:3] == trace["P3"][:3]
    assert trace["symmetric"][:3] == trace["joint_four"][:3]
    assert all(trace[name][0] == trace[name][2] for name in ("symmetric", "joint_four", "joint_two"))
    return dict(uid=item["uid"], suffix=original["suffix"], boxes=boxes, trace=trace, support=len(ids))


def build(workers):
    sys.addaudithook(BASE.blind)
    config = protocol()
    inputs, pins = read_inputs()
    frozen = BASE.read(FROZEN / "seal.json")
    assert all(pins[p] == frozen["inputs"][p] for p in PLATFORMS)
    OUT.mkdir(parents=True, exist_ok=True)
    payloads = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            filename = f"{p}.predictions.json"
            original = archived(FROZEN, filename, "seal.json", None)
            support = archived(QP, filename, "predictions.seal.json", "payload")
            rows = list(pool.map(predict_row, zip(inputs[p], original, support, strict=True), chunksize=8))
            path = OUT / filename
            BASE.write(path, rows)
            payloads[p] = BASE.digest(path)
            print(p, len(rows), "paired predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=config, inputs={p: pins[p] for p in PLATFORMS},
                                       payloads=payloads, labels_read=False))


def sealed_inputs():
    seal = BASE.read(OUT / "seal.json")
    assert not seal["labels_read"] and seal["protocol"] == protocol()
    inputs, pins = read_inputs()
    assert seal["inputs"] == {p: pins[p] for p in PLATFORMS}
    for p in PLATFORMS:
        assert seal["payloads"][p] == BASE.digest(OUT / f"{p}.predictions.json")
    return inputs


def score_row(job):
    p, row, gt, old = job
    assert row["uid"] == old["uid"]
    iou = one_iou((p, row, gt["box"]))
    assert all(metric["P3"] == old[k]["P3"] for k, metric in iou.items())
    p3 = row["boxes"]["P3"]
    return dict(uid=row["uid"], platform=p, recording=gt["recording"], support=row["support"], trace=row["trace"],
                missing={name: box is None for name, box in row["boxes"].items()},
                yaw_changed={name: bool(p3 is not None and box is not None and abs(np.sin(box[-1] - p3[-1])) > 1e-8)
                             for name, box in row["boxes"].items()}, **iou)


def summarize(rows):
    by_recording = defaultdict(list)
    for i, row in enumerate(rows):
        by_recording[row["platform"], row["recording"]].append(i)
    groups = list(by_recording.values())
    sizes = np.asarray([len(group) for group in groups])
    draws = np.random.default_rng(20261130).integers(len(groups), size=(5000, len(groups)))
    denominator = sizes[draws].sum(1)

    def paired(difference):
        totals = np.asarray([difference[group].sum() for group in groups])
        sampled = totals[draws].sum(1) / denominator
        return dict(pp=100 * float(difference.mean()), ci95=(100 * np.quantile(sampled, [.025, .975])).tolist())

    active = np.array([bool(row["support"]) for row in rows])
    out = dict(n=len(rows), recordings=len(groups), supported=int(active.sum()), operations={})
    for arm in ARMS:
        counts = np.asarray([row["trace"][arm] for row in rows])
        out["operations"][arm] = dict(
            failed_with_support=int(((counts[:, 1] == 0) & active).sum()),
            invalid_yaw_trials=int(np.sum(counts[:, 0] - counts[:, 1])),
            fallback=int((counts[:, 1] == 0).sum()), missing=sum(row["missing"][arm] for row in rows),
            changed_yaw=sum(row["yaw_changed"][arm] for row in rows),
            mean_yaws=float(counts[active, 0].mean()), mean_bvls=float(counts[active, 2].mean()),
            mean_ray_calls=float(counts[active, 3].mean()))
    for scope in ("official", "oriented"):
        values = {name: np.array([row[scope][name] for row in rows]) for name in ARMS}
        out[scope] = {arm: {} for arm in ARMS}
        for key, threshold in METRICS.items():
            measure = values if threshold is None else {name: (x > threshold).astype(float) for name, x in values.items()}
            for name, x in measure.items():
                out[scope][name][key] = 100 * float(x.mean())
                if name != "P3":
                    out[scope][name][key + "_vs_p3"] = paired(x - measure["P3"])
    return out


def score(workers):
    inputs = sealed_inputs()
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            gt = targets(p, inputs[p])
            old = BASE.read(FROZEN / f"{p}.scored.json")
            rows = BASE.read(OUT / f"{p}.predictions.json")
            jobs = ((p, row, gt[row["uid"]], frozen) for row, frozen in zip(rows, old, strict=True))
            panels[p] = list(pool.map(score_row, jobs, chunksize=12))
            BASE.write(OUT / f"{p}.scored.json", panels[p])
            print(p, len(rows), "official and oriented scores verified", flush=True)
    panels["3EED"] = [row for p in PLATFORMS for row in panels[p]]
    BASE.write(HERE / "results.json", dict(protocol=protocol(), seal=BASE.digest(OUT / "seal.json"),
                                         panels={p: summarize(rows) for p, rows in panels.items()}))


def time_blocks(_):
    sys.addaudithook(BASE.blind)
    init_worker()
    inputs = sealed_inputs()
    durations = {name: defaultdict(list) for name in ARMS}
    samples = {}
    for p in PLATFORMS:
        rows = BASE.read(OUT / f"{p}.predictions.json")
        panel = sorted(zip(inputs[p], rows, strict=True),
                       key=lambda pair: sha256(pair[0]["uid"].encode()).digest())[:TIMING_CASES]
        samples[p] = [sha256(item["uid"].encode()).hexdigest() for item, _ in panel]
        for item, prediction in panel:
            assert prediction["uid"] == item["uid"]
            args = (item["frame"], item["answers"])
            # Prime the host cache for this frame and take standalone timings for each arm.
            reconstruct(*bind_frame(*args), ARMS["P3"])
            for repeat in range(TIMING_REPEATS):
                keys = list(ARMS)
                start = (repeat + len(durations["P3"])) % len(keys)
                for name in keys[start:] + keys[:start]:
                    t0 = perf_counter_ns()
                    bound = bind_frame(*args)
                    t1 = perf_counter_ns()
                    box, trace = reconstruct(*bound, ARMS[name])
                    t2 = perf_counter_ns()
                    assert box == prediction["boxes"][name] and list(trace) == prediction["trace"][name]
                    durations[name][item["uid"]].append([(t2 - t0) / NS_PER_MS, (t2 - t1) / NS_PER_MS])
        print(p, len(panel), "matched timings", flush=True)
    summary = {}
    for name, samples_by_uid in durations.items():
        per_query = np.asarray([np.median(repeats, axis=0) for repeats in samples_by_uid.values()])
        summary[name] = dict(total_ms=float(np.median(per_query[:, 0])), backend_ms=float(np.median(per_query[:, 1])),
                             total_p90_ms=float(np.quantile(per_query[:, 0], .90)))
    BASE.write(HERE / "timing.json", dict(protocol=protocol(), seal=BASE.digest(OUT / "seal.json"),
        schedule="Warm file cache, single process, BLAS threads controlled by launcher, rotated variant order",
        scope="Total includes cached Qwen answer parsing, point-cloud reading and binding; backend starts after binding",
        sample_sha256=samples, timings=summary, labels_read=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score", "time"))
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    {"build": build, "score": score, "time": time_blocks}[args.stage](args.workers)
