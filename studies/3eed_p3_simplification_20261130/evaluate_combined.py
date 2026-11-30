"""Paired follow-up after isolating terrain and repeated fitting in stage one."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from combined_p3 import HERE, best, bind_simple, fallback, fit_bound, prepare, six, two_orientations
from evaluate_minimal import BASE, FROZEN, OUT as FIRST, init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = FIRST / "combined"
ARMS = ("P3", "no ground", "no ground + symmetric + four yaws", "no ground + symmetric + two yaws",
        "no ground + symmetric + two yaws without ray")


def plan():
    return dict(source={s: BASE.digest(HERE / s) for s in ("combined_p3.py", "minimal_p3.py", "evaluate_combined.py")},
                stage1=BASE.digest(FIRST / "seal.json"), candidates=list(ARMS), nominal_only=True,
                selected_after_stage1=True, ground_truth_in_inference=False, train_steps=0, qwen_calls=0)


def predict_row(task):
    item, first = task
    assert item["uid"] == first["uid"]
    scene, world = prepare(item["frame"], item["answers"])
    boxes = {arm: first["boxes"][arm] if arm in first["boxes"] else fallback(scene) for arm in ARMS}
    ids = np.empty(0, dtype=int) if world is None else bind_simple(scene, world, False)
    if len(ids):
        theta = six.yaw_candidates(world[ids], float(scene.upright[6]))
        full, rays = fit_bound(scene, world, ids, theta)
        short, _ = fit_bound(scene, world, ids, two_orientations(scene, world[ids]))
        boxes[ARMS[2]] = best(full, scene, rays, use_ray=True)
        boxes[ARMS[3]] = best(short, scene, rays, use_ray=True)
        boxes[ARMS[4]] = best(short, scene, rays)
    return dict(uid=first["uid"], suffix=first["suffix"], boxes=boxes)


def build(workers):
    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    seal = BASE.read(FIRST / "seal.json")
    assert not seal["labels_read"] and {p: pins[p] for p in PLATFORMS} == seal["input_pins"]
    OUT.mkdir(exist_ok=True)
    bank = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            n = f"{p}.predictions.json"
            assert BASE.digest(FIRST / n) == seal["payloads"][p]
            rows = list(pool.map(predict_row, zip(inputs[p], BASE.read(FIRST / n), strict=True), chunksize=12))
            BASE.write(OUT / n, rows)
            bank[p] = BASE.digest(OUT / n)
            print(p, len(rows), "combined variants sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=plan(), panels=bank, labels_read=False))


def score_row(task):
    p, row, gt, old = task
    assert row["uid"] == old["uid"]
    metrics = one_iou((p, row, gt["box"]))
    for kind in metrics:
        for key in ARMS[:2]:
            assert metrics[kind][key] == old[kind][key]
    return dict(uid=row["uid"], recording=gt["recording"], platform=p, **metrics)


def stats(rows):
    from collections import defaultdict

    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["platform"], r["recording"]].append(i)
    cluster = list(groups.values())
    counts = np.asarray([len(indices) for indices in cluster])
    indices = np.random.default_rng(20261130).integers(len(cluster), size=(5000, len(cluster)))

    def paired(delta):
        sums = np.asarray([delta[g].sum() for g in cluster])
        boot = 100 * sums[indices].sum(1) / counts[indices].sum(1)
        return dict(pp=100 * float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())

    out = dict(n=len(rows), recordings=len(cluster))
    for m in ("official", "oriented"):
        out[m] = {}
        original = np.array([r[m]["P3"] for r in rows])
        for arm in ARMS:
            v = np.asarray([r[m][arm] for r in rows])
            out[m][arm] = dict(miou=100 * float(v.mean()), acc25=100 * float((v > .25).mean()),
                               acc50=100 * float((v > .5).mean()), miou_vs_p3=paired(v - original),
                               acc50_vs_p3=paired((v > .5).astype(float) - (original > .5)))
    return out


def score(workers):
    seal = BASE.read(OUT / "seal.json")
    assert seal["protocol"] == plan() and not seal["labels_read"]
    inputs, _ = read_inputs()
    install_scoring_geometry()
    by_platform = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            f = OUT / f"{p}.predictions.json"
            assert BASE.digest(f) == seal["panels"][p]
            gt = targets(p, inputs[p])
            old = BASE.read(FIRST / f"{p}.scored.json")
            rows = pool.map(score_row, ((p, r, gt[r["uid"]], a) for r, a in zip(BASE.read(f), old, strict=True)),
                            chunksize=16)
            by_platform[p] = list(rows)
            print(p, len(by_platform[p]), "combined queries scored", flush=True)
    by_platform["3EED"] = [r for p in PLATFORMS for r in by_platform[p]]
    BASE.write(HERE / "combined-results.json", dict(protocol=plan(), seal_sha256=BASE.digest(OUT / "seal.json"),
                                     panels={p: stats(r) for p, r in by_platform.items()}))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=("build", "score"))
    a.add_argument("--workers", type=int, default=10)
    v = a.parse_args()
    {"build": build, "score": score}[v.stage](v.workers)
