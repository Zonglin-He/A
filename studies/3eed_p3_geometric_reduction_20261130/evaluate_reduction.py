"""Compare both geometry reductions and their combinations with the sealed Lean P3."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from reduced_p3 import BASELINE, ARMS, HERE, MASS, measure
from evaluate_combined import ARMS as PREV, BASE, OUT as LEAN, init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = BASE.WORK / "runs/3eed-p3-geometric-reduction-20261130"


def protocol():
    return dict(code={p: BASE.digest(HERE / p) for p in ("evaluate_reduction.py", "reduced_p3.py")},
                source_lean=BASE.digest(LEAN / "seal.json"), reference_lean_key=PREV[-1],
                arms=list(ARMS), fixed_mass=MASS, prior_factor=1.0, qwen_calls=0, train_steps=0,
                data_exposed=True, labels_read=False)


def build_row(args):
    item, ref = args
    assert item["uid"] == ref["uid"]
    guesses, volumes = measure(item["frame"], item["answers"])
    assert guesses[BASELINE] == ref["boxes"][PREV[-1]]
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], boxes=guesses, support=volumes)


def build(workers):
    sys.addaudithook(BASE.blind)
    data, pins = read_inputs()
    plan = protocol()
    old = BASE.read(LEAN / "seal.json")
    assert not old["labels_read"]
    OUT.mkdir(exist_ok=True, parents=True)
    files = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            name = f"{p}.predictions.json"
            previous = LEAN / name
            assert BASE.digest(previous) == old["panels"][p]
            rows = list(pool.map(build_row, zip(data[p], BASE.read(previous), strict=True), chunksize=12))
            file = OUT / name
            BASE.write(file, rows)
            files[p] = BASE.digest(file)
            print(p, len(rows), "paired predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(plan=plan, inputs={p: pins[p] for p in PLATFORMS}, files=files,
                                      labels_read=False))


def score_row(args):
    p, row, gt = args
    readings = one_iou((p, row, gt["box"]))
    return dict(uid=row["uid"], platform=p, recording=gt["recording"], support=row["support"], **readings)


def describe(rows):
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        grouped[r["platform"], r["recording"]].append(i)
    blocks = list(grouped.values())
    sizes = np.asarray([len(v) for v in blocks])
    boot = np.random.default_rng(20261130).integers(len(blocks), size=(5000, len(blocks)))

    def paired(values):
        sums = np.asarray([values[v].sum() for v in blocks])
        d = 100 * sums[boot].sum(1) / sizes[boot].sum(1)
        return {"pp": 100 * float(values.mean()), "ci95": np.quantile(d, [.025, .975]).tolist()}

    support = {}
    for name in ("kde", "shortest", "central"):
        visits = np.asarray([r["support"][name] for r in rows])
        support[name] = dict(mean_returns=float(visits.mean()), empty=int((visits == 0).sum()))
    result = dict(n=len(rows), recordings=len(blocks), support=support)
    for metric in ("official", "oriented"):
        values = {a: np.asarray([r[metric][a] for r in rows]) for a in ARMS}
        comparison = values[BASELINE]
        result[metric] = {
            k: dict(miou=100 * float(v.mean()), acc25=100 * float((v > .25).mean()),
                    acc50=100 * float((v > .50).mean()), miou_vs_lean=paired(v - comparison),
                    acc50_vs_lean=paired((v > .5).astype(float) - (comparison > .5)))
            for k, v in values.items()}
    return result


def score(workers):
    seal_file = OUT / "seal.json"
    seal = BASE.read(seal_file)
    assert not seal["labels_read"] and seal["plan"] == protocol()
    data, pins = read_inputs()
    assert {p: pins[p] for p in PLATFORMS} == seal["inputs"]
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            file = OUT / f"{p}.predictions.json"
            assert BASE.digest(file) == seal["files"][p]
            labels = targets(p, data[p])
            cases = ((p, r, labels[r["uid"]]) for r in BASE.read(file))
            rows = list(pool.map(score_row, cases, chunksize=16))
            panels[p] = rows
            BASE.write(OUT / f"{p}.scored.json", rows)
            print(p, len(rows), "3EED scores", flush=True)
    panels["3EED"] = [r for p in PLATFORMS for r in panels[p]]
    report = {p: describe(rows) for p, rows in panels.items()}
    historical = BASE.read(HERE.parent / "3eed_p3_simplification_20261130" / "combined-results.json")
    for p in report:
        for metric in ("official", "oriented"):
            for scalar in ("miou", "acc25", "acc50"):
                assert report[p][metric][BASELINE][scalar] == historical["panels"][p][metric][PREV[-1]][scalar]
    BASE.write(HERE / "results.json", dict(protocol=protocol(), predictions=BASE.digest(seal_file), panels=report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
