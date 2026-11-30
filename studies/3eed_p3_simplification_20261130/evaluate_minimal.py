"""Seal and evaluate simplification controls on the full existing 3EED Val."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import sys

from minimal_p3 import HERE, NAMES, infer_all
from run_p3 import BASE, OUT as FROZEN, archived, init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = BASE.WORK / "runs/3eed-p3-simplification-20261130"


def protocol():
    root = HERE.parents[1]
    source = root / "QWEN_P3_CANDIDATE.json"
    p3 = BASE.read(source)
    for pin in [p3["entry"], *p3["dependency_pins"]]:
        assert BASE.digest(root / pin["file"]) == pin["sha256"]
    return dict(code={f: BASE.digest(HERE / f) for f in ("minimal_p3.py", "evaluate_minimal.py")},
                original_p3=BASE.digest(source), original_p3_predictions=BASE.digest(FROZEN / "seal.json"),
                variants=NAMES, prior_factor=1.0, qwen_calls=0, training_steps=0, labels_read=False)


def predict_row(data):
    item, reference = data
    assert item["uid"] == reference["uid"]
    predictions = infer_all(item["frame"], item["answers"])
    assert predictions["P3"] == reference["boxes"]["P3"]
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], boxes=predictions)


def build(workers):
    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    cfg = protocol()
    OUT.mkdir(exist_ok=True, parents=True)
    bank = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            f = f"{p}.predictions.json"
            reference = archived(FROZEN, f, "seal.json", None)
            work = list(pool.map(predict_row, zip(inputs[p], reference, strict=True), chunksize=12))
            file = OUT / f
            BASE.write(file, work)
            bank[p] = BASE.digest(file)
            print(p, len(work), "matched predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(plan=cfg, input_pins={p: pins[p] for p in PLATFORMS},
                payloads=bank, labels_read=False))


def score_row(data):
    p, row, gt, old = data
    assert row["uid"] == old["uid"]
    result = one_iou((p, row, gt["box"]))
    assert all(m["P3"] == old[k]["P3"] for k, m in result.items())
    return dict(uid=row["uid"], platform=p, recording=gt["recording"], **result)


def compare(rows):
    from collections import defaultdict
    import numpy as np

    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[r["platform"], r["recording"]].append(i)
    clusters = list(buckets.values())
    sizes = np.asarray([len(r) for r in clusters])
    boot = np.random.default_rng(20261130).integers(len(sizes), size=(5000, len(sizes)))

    def effects(d):
        totals = np.asarray([d[cluster].sum() for cluster in clusters])
        draw = totals[boot].sum(1) / sizes[boot].sum(1)
        return dict(pp=100 * float(d.mean()), ci95=(100 * np.quantile(draw, [.025, .975])).tolist())

    out = dict(n=len(rows), recordings=len(clusters))
    for key in ("official", "oriented"):
        data = {}
        for arm in NAMES:
            a, b = (np.asarray([r[key][k] for r in rows]) for k in (arm, "P3"))
            data[arm] = {
                "miou": 100 * float(a.mean()), "acc25": 100 * float((a > .25).mean()),
                "acc50": 100 * float((a > .50).mean()), "miou_vs_p3": effects(a - b),
                "acc50_vs_p3": effects((a > .5).astype(float) - (b > .5))}
        out[key] = data
    return out


def score(workers):
    seal = BASE.read(OUT / "seal.json")
    assert seal["plan"] == protocol() and not seal["labels_read"]
    inputs, pins = read_inputs()
    assert {p: pins[p] for p in PLATFORMS} == seal["input_pins"]
    install_scoring_geometry()
    by_panel = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            f = OUT / f"{p}.predictions.json"
            assert BASE.digest(f) == seal["payloads"][p]
            gt = targets(p, inputs[p])
            prev = BASE.read(FROZEN / f"{p}.scored.json")
            data = list(pool.map(score_row, ((p, i, gt[i["uid"]], old) for i, old in zip(
                BASE.read(f), prev, strict=True)), chunksize=16))
            BASE.write(OUT / f"{p}.scored.json", data)
            by_panel[p] = data
            print(p, len(data), "official and oriented scores verified", flush=True)
    by_panel["3EED"] = [q for panel in PLATFORMS for q in by_panel[panel]]
    BASE.write(HERE / "results.json", dict(protocol=protocol(), prediction_seal=BASE.digest(OUT / "seal.json"),
        panels={p: compare(data) for p, data in by_panel.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=10)
    a = parser.parse_args()
    {"build": build, "score": score}[a.stage](a.workers)
