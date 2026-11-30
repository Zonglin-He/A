"""Replay nominal P2 and score its ground-free reconstruction ablation."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys

import numpy as np

from p3_predict import HERE, NOMINAL, bind, predict, prepare, solve, solve_p3
from run_p2 import BASE, OUT as P2, QP, archived, init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = BASE.WORK / "runs/3eed-p3-no-ground-anchor-20261130"
NAMES = ("P2", "P3")
METRICS = {"miou": None, "acc25": .25, "acc50": .50}


def plan():
    p2_source = HERE.parent / "3eed_p2_simplified_20261130" / "p2_predict.py"
    return dict(code={file.name: BASE.digest(file) for file in (HERE / "p3_predict.py", HERE / "run_p3.py", p2_source)},
                archive_p2=BASE.digest(P2 / "seal.json"), archive_qp=BASE.digest(QP / "predictions.seal.json"),
                factors=list(NOMINAL), draws=5000, bootstrap_seed=20261130, labels_read=False, qwen_calls=0,
                frozen_panels=True, previous_exposure=True,
                change="Remove the terrain soft row from all six-face pose fits after shared binding.")




def run_case(task):
    item, archived_p2, qp = task
    assert item["uid"] == archived_p2["uid"] == qp["uid"]
    scene, world = prepare(item["frame"], item["answers"])
    ids, plane = (np.empty(0, dtype=int), None) if world is None else bind(scene, world)
    digest = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() if len(ids) else None
    assert len(ids) == qp["support"] and digest == qp["support_digest"]

    original, before = solve(scene, world, ids, plane, NOMINAL)
    ablated, after = solve_p3(scene, world, ids)
    p2, p3 = original["1.0"], ablated["1.0"]
    ref = archived_p2["diagnostics"]["P2"]
    ground = before["1.0"]["has_ground_row"]
    assert p2 == archived_p2["boxes"]["P2@1.0"] and ref["support"] == len(ids) and ref["nominal"] == before["1.0"]
    assert not after["1.0"]["has_ground_row"] and before["1.0"]["poses"] == after["1.0"]["poses"]
    if not ground:
        # A shared yaw-only chart makes vertical quantiles and ground-row presence
        # identical across orientations. No effective terrain row means identical fits.
        assert p2 == p3
    changed_yaw = p2 is not None and p3 is not None and abs(np.sin(p2[-1] - p3[-1])) > 1e-8
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], boxes=dict(P2=p2, P3=p3),
                active_ground=ground, support=len(ids), changed_yaw=bool(changed_yaw),
                p2_fallback=before["1.0"]["solved"] == 0, p3_fallback=after["1.0"]["solved"] == 0)


def build(workers):
    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    sealed = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in inputs.items():
            filename = f"{p}.predictions.json"
            baseline = archived(P2, filename, "seal.json", None)
            qp = archived(QP, filename, "predictions.seal.json", "payload")
            rows = list(pool.map(run_case, zip(items, baseline, qp, strict=True), chunksize=12))
            assert predict(items[0]["frame"], items[0]["answers"]) == {"box": rows[0]["boxes"]["P3"]}
            file = OUT / filename
            BASE.write(file, rows)
            sealed[p] = BASE.digest(file)
            print(p, len(rows), "nominal P2/P3 pairs sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(plan=plan(), inputs=pins, panels=sealed, labels_read=False))


def score_case(task):
    from metrics import box_geometry, oriented_iou

    p, row, gt, old = task
    assert row["uid"] == old["uid"]
    label = gt["box"]
    if p in PLATFORMS:
        values = one_iou((p, row, label))
    else:
        truth = box_geometry(label[:7])
        values = {"oriented": {name: 0. if box is None else oriented_iou(truth, box_geometry(box))
                               for name, box in row["boxes"].items()}}
    for name in values:
        assert values[name]["P2"] == old[name]["P2@1.0"]
    kept = {k: v for k, v in row.items() if k not in ("boxes", "suffix")}
    return dict(kept, platform=p, recording=gt["recording"], **values)


def summarize(rows):
    clusters = defaultdict(list)
    for i, r in enumerate(rows):
        clusters[r["platform"], r["recording"]].append(i)
    groups = list(clusters.values())
    sizes = np.array([len(g) for g in groups])
    draws = np.random.default_rng(20261130).integers(len(groups), size=(5000, len(groups)))

    def paired(difference):
        summed = np.asarray([difference[g].sum() for g in groups])
        sampled = summed[draws].sum(1) / sizes[draws].sum(1)
        return dict(pp=100 * float(difference.mean()), ci95=(100 * np.quantile(sampled, [.025, .975])).tolist())

    result = dict(n=len(rows), recordings=len(groups), verified_p2_exact=len(rows),
                  verified_support_exact=len(rows), active_ground=sum(r["active_ground"] for r in rows),
                  changed_yaw=sum(r["changed_yaw"] for r in rows),
                  p2_fallback=sum(r["p2_fallback"] for r in rows), p3_fallback=sum(r["p3_fallback"] for r in rows))
    for m in ("official", "oriented"):
        if m not in rows[0]:
            continue
        a, b = (np.asarray([r[m][name] for r in rows]) for name in NAMES)
        metric = {}
        for key, threshold in METRICS.items():
            x, y = (a, b) if threshold is None else ((a > threshold).astype(float), (b > threshold).astype(float))
            metric[key] = dict(P2=100 * float(x.mean()), P3=100 * float(y.mean()), effect=paired(y - x))
        result[m] = metric
    return result


def score(workers):
    seal = BASE.read(OUT / "seal.json")
    assert seal["plan"] == plan() and not seal["labels_read"]
    inputs, pins = read_inputs()
    assert seal["inputs"] == pins
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in inputs.items():
            file = OUT / f"{p}.predictions.json"
            assert BASE.digest(file) == seal["panels"][p]
            ground_truth = targets(p, items)
            inputs_case = ((p, r, ground_truth[r["uid"]], old) for r, old in zip(
                BASE.read(file), BASE.read(P2 / f"{p}.scored.json"), strict=True))
            rows = list(pool.map(score_case, inputs_case, chunksize=16))
            BASE.write(OUT / f"{p}.scored.json", rows)
            panels[p] = rows
            print(p, len(rows), "P2 metric replays verified and P3 scored", flush=True)
    panels["3EED"] = [r for p in PLATFORMS for r in panels[p]]
    panels["Mono3DRefer"] = panels["mono-test"] + panels["mono-train"]
    BASE.write(HERE / "results.json", dict(protocol=plan(), seal_sha256=BASE.digest(OUT / "seal.json"),
        panels={p: summarize(v) for p, v in panels.items()},
        with_terrain_row={p: summarize(v) for p, group in panels.items()
                          if (v := [r for r in group if r["active_ground"]])}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
