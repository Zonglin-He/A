"""Test joint clipping and distinguish the yaw effect from fixed-width reconstruction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from reduced_p3 import HERE, BASELINE, bind_simple, prepare, projected_fit, two_orientations, best
from minimal_p3 import pose_fit
from joint_reduction import fit
from evaluate_reduction import BASE, OUT as FIRST, init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = FIRST / "joint"
ARMS = (BASELINE, "projected center", "joint clipped faces", "projected center at lean yaw", "bounded fit at projected yaw")


def plan():
    return dict(source={name: BASE.digest(HERE / name) for name in ("joint_reduction.py", "evaluate_joint.py", "reduced_p3.py")},
                base_seal=BASE.digest(FIRST / "seal.json"), arms=list(ARMS), same_support=True, prior_factor=1.0,
                followup_after_initial_3EED_results=True, labels_read=False, qwen_calls=0)


def predict(task):
    item, r = task
    assert item["uid"] == r["uid"]
    prev = r["boxes"]
    ref, proj = prev[BASELINE], prev["projected center"]
    out = dict.fromkeys(ARMS, ref)
    out["projected center"] = proj
    scene, world = prepare(item["frame"], item["answers"])
    ids = np.empty(0, dtype=int) if world is None else bind_simple(scene, world, False)
    if len(ids):
        points, rays = world[ids], scene.rays[ids]
        fits = [v for yaw in two_orientations(scene, points) if (v := fit(scene, points, rays, yaw)) is not None]
        out["joint clipped faces"] = best(fits, scene, rays)
        if ref is not None:
            box = projected_fit(scene, points, rays, ref[6])
            if box is not None:
                out["projected center at lean yaw"] = box[0]
        if proj is not None:
            box = pose_fit(scene, points, rays, proj[6])
            if box is not None:
                out["bounded fit at projected yaw"] = box[0]
    return dict(uid=r["uid"], suffix=r["suffix"], boxes=out, support=r["support"])


def build(workers):
    sys.addaudithook(BASE.blind)
    data, pins = read_inputs()
    first = BASE.read(FIRST / "seal.json")
    OUT.mkdir(exist_ok=True, parents=True)
    bank = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            name = f"{p}.predictions.json"
            assert BASE.digest(FIRST / name) == first["files"][p] and pins[p] == first["inputs"][p]
            rows = list(pool.map(predict, zip(data[p], BASE.read(FIRST / name), strict=True), chunksize=12))
            file = OUT / name
            BASE.write(file, rows)
            bank[p] = BASE.digest(file)
            print(p, len(rows), "joint comparisons sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=plan(), bank=bank, labels_read=False))


def score(workers):
    # Reuse the standard scorer and paired confidence logic for these arms.
    from evaluate_reduction import describe
    import evaluate_reduction as first_scorer

    first_scorer.ARMS = ARMS
    seal = BASE.read(OUT / "seal.json")
    assert not seal["labels_read"] and seal["protocol"] == plan()
    data, _ = read_inputs()
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            file = OUT / f"{p}.predictions.json"
            assert BASE.digest(file) == seal["bank"][p]
            labels = targets(p, data[p])
            jobs = ((p, row, labels[row["uid"]]) for row in BASE.read(file))
            panels[p] = list(pool.map(first_scorer.score_row, jobs, chunksize=16))
    panels["3EED"] = [r for p in PLATFORMS for r in panels[p]]
    report = {p: describe(rows) for p, rows in panels.items()}
    original = BASE.read(HERE / "results.json")
    for p in report:
        for key in ("official", "oriented"):
            for variant in ARMS[:2]:
                assert report[p][key][variant] == original["panels"][p][key][variant]
    BASE.write(HERE / "joint-results.json", dict(protocol=plan(), seal_sha256=BASE.digest(OUT / "seal.json"), panels=report))
    print("Verified Lean and fixed-size baselines against the earlier scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=10)
    opts = parser.parse_args()
    {"build": build, "score": score}[opts.stage](opts.workers)
