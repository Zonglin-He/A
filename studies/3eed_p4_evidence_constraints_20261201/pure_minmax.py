"""Replay P4 reconstruction using min–max extents and their midpoint throughout."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from constraint_variants import P4_ARMS, fit, orientations, six
from diagnose_minmax import BASE, HERE, PARENT, PLATFORMS, QP, archived, init_worker, one_iou, read_inputs, support_frame
from panels import install_scoring_geometry, targets

OUT = BASE.WORK / "runs/3eed-p4-pure-minmax-20261201"
ARMS = ("p4", "bounds_only", "pure_minmax")


def protocol():
    p4 = HERE.parents[1] / "QWEN_P4_CANDIDATE.json"
    old = BASE.read(PARENT / "seal.json")
    assert BASE.digest(p4) == old["protocol"]["p4_registry"]
    for name, digest in old["protocol"]["code"].items():
        assert BASE.digest(HERE / name) == digest
    return dict(code=BASE.digest(Path(__file__)), support_reader=BASE.digest(HERE / "diagnose_minmax.py"),
                parent=BASE.digest(PARENT / "seal.json"), frozen_p4=BASE.digest(p4), arms=list(ARMS),
                intervention="Replace reconstruction bounds and regularization midpoint with selected-point min/max.",
                new_qwen_calls=0, bootstrap_seed=20261201, bootstrap_draws=5000)


def minmax_problem(scene, points, rays, yaw):
    from trace_pairs import box_axes

    axes = box_axes(yaw)
    camera, _, distortion, _ = scene.spec.validated()
    rotation = scene.transform[:3, :3] @ axes
    origin = np.median(points, axis=0)
    local = (points - origin) @ axes
    lo, hi = local.min(0), local.max(0)
    bounds = np.stack((lo, hi))
    lower = np.column_stack((np.full(3, -np.inf), hi)).ravel()
    upper = np.column_stack((lo, np.full(3, np.inf))).ravel()
    translation = rotation @ (origin @ axes) + scene.transform[:3, 3]
    a_image, b_image = np.empty((0, 6)), np.empty(0)
    if not np.any(distortion) and np.allclose(camera[2], [0., 0., 1.]):
        a_image, b_image = six.frustum_rows(camera, scene.window, scene.size, rotation, translation,
                                            float(np.median(rays[:, 2])))
    return (axes, yaw, origin, bounds, lower, upper, np.empty((0, 6)), np.empty(0), a_image, b_image,
            rotation, translation, None, None, None)


def predict_row(task):
    item, previous, support = task
    assert item["uid"] == previous["uid"] == support["uid"]
    scene, world, ids = support_frame(item, support)
    box = None if scene is None else scene.fallback[0]
    fits = []
    if len(ids):
        points, rays = world[ids], scene.rays[ids]
        for yaw in orientations(points, float(scene.upright[6]), "two"):
            fit_result, _ = fit(minmax_problem(scene, points, rays, yaw), scene.prior, P4_ARMS["joint_two"])
            if fit_result is not None:
                fits.append(fit_result)
        if fits:
            box = min(fits, key=lambda result: result[1])[0].tolist()
    return dict(uid=item["uid"], suffix=previous["suffix"], fitted=bool(fits),
                boxes={"p4": previous["boxes"]["P4"], "bounds_only": previous["boxes"]["hard_minmax"], "pure_minmax": box})


def build(workers):
    sys.addaudithook(BASE.blind)
    config = protocol()
    parent = BASE.read(PARENT / "seal.json")
    assert not parent["labels_read"]
    inputs, pins = read_inputs()
    assert parent["inputs"] == {p: pins[p] for p in PLATFORMS}
    OUT.mkdir(parents=True, exist_ok=True)
    payloads = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            f = f"{p}.predictions.json"
            assert BASE.digest(PARENT / f) == parent["payloads"][p]
            src = archived(QP, f, "predictions.seal.json", "payload")
            jobs = zip(inputs[p], BASE.read(PARENT / f), src, strict=True)
            rows = list(pool.map(predict_row, jobs, chunksize=12))
            BASE.write(OUT / f, rows)
            payloads[p] = BASE.digest(OUT / f)
            print(p, len(rows), "fully min–max predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=config, payloads=payloads, labels_read=False))


def score_row(task):
    p, row, previous, gt = task
    assert row["uid"] == previous["uid"]
    values = one_iou((p, row, gt["box"]))
    for k, v in values.items():
        assert v["p4"] == previous[k]["P4"] and v["bounds_only"] == previous[k]["hard_minmax"]
    return dict(uid=row["uid"], platform=p, recording=gt["recording"], fitted=row["fitted"], **values)


def summary(rows):
    groups = defaultdict(list)
    for j, r in enumerate(rows):
        groups[r["platform"], r["recording"]].append(j)
    groups = list(groups.values())
    sizes = np.asarray([len(g) for g in groups])
    draw = np.random.default_rng(20261201).integers(len(groups), size=(5000, len(groups)))
    d = sizes[draw].sum(1)
    result = {"n": len(rows), "fitted": sum(x["fitted"] for x in rows)}
    for k in ("official", "oriented"):
        vals = {a: np.asarray([r[k][a] for r in rows]) for a in ARMS}
        result[k] = {a: dict(miou=100 * float(x.mean()), acc25=100 * float((x > .25).mean()),
                            acc50=100 * float((x > .50).mean())) for a, x in vals.items()}
        for ref in ("p4", "bounds_only"):
            diff = vals["pure_minmax"] - vals[ref]
            sums = np.asarray([diff[g].sum() for g in groups])
            result[k]["pure_minmax"]["miou_vs_" + ref] = dict(pp=100 * float(diff.mean()),
                ci95=(100 * np.quantile(sums[draw].sum(1) / d, [.025, .975])).tolist())
    return result


def score(workers):
    seal_file = OUT / "seal.json"
    seal = BASE.read(seal_file)
    assert not seal["labels_read"] and seal["protocol"] == protocol()
    assert all(BASE.digest(OUT / f"{p}.predictions.json") == seal["payloads"][p] for p in PLATFORMS)
    inputs, pins = read_inputs()
    assert BASE.read(PARENT / "seal.json")["inputs"] == {p: pins[p] for p in PLATFORMS}
    install_scoring_geometry()
    groups = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            gt = targets(p, inputs[p])
            rows = BASE.read(OUT / f"{p}.predictions.json")
            prev = BASE.read(PARENT / f"{p}.scored.json")
            groups[p] = list(pool.map(score_row, ((p, r, old, gt[r["uid"]])
                             for r, old in zip(rows, prev, strict=True)), chunksize=14))
            BASE.write(OUT / f"{p}.scored.json", groups[p])
            print(p, len(rows), "fully min–max predictions scored", flush=True)
    groups["3EED"] = [r for p in PLATFORMS for r in groups[p]]
    BASE.write(HERE / "pure-minmax-results.json", dict(protocol=seal["protocol"], seal=BASE.digest(seal_file),
                                                      panels={p: summary(r) for p, r in groups.items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", "score"))
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    {"build": build, "score": score}[args.phase](args.workers)
