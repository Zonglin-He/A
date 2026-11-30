"""Follow up the all-face ablation by separating ground, top and horizontal anchors."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from p_reconstruction import EPS, HERE, design, fit, prepare
from run_p_diagnosis import BASE, RUN, PLATFORMS, install_scoring_geometry, read_inputs, targets
from mechanism_inputs import init_worker, one_iou

CACHE = RUN / "face-ablation"
ROWS = ("no horizontal anchors", "no top anchor", "ground anchor only")


def protocol():
    return dict(code=BASE.digest(Path(__file__)), original_seal=BASE.digest(RUN / "seal.json"),
                controls=list(ROWS), independent_of_ground_detection=False,
                selection="follow-up prompted by opposing effects of full and ground-row removal")


def build_case(task):
    item, prior = task
    assert item["uid"] == prior["uid"]
    ref = prior["boxes"]["P"]
    boxes = dict.fromkeys(("P", *ROWS), ref)
    kept = []
    if prior["supported"]:
        scene, _, world, ids, plane = prepare(item["frame"], item["answers"])
        problem, weights, rays, ground = design(scene, world, ids, plane, ref[6])
        assert fit(problem, scene.prior, weights, rays, scene.transform)["box"] == ref
        row_ids = problem[6].argmax(axis=1)
        ground_row = (row_ids == 4) & (ground is not None and ground < problem[2][2] + problem[3][0, 2] - EPS)
        masks = dict(zip(ROWS, (row_ids >= 4, row_ids != 5, ground_row), strict=True))
        for k, mask in masks.items():
            if mask.all():
                continue
            fit_weights = weights[0] * mask, weights[1], weights[2]
            out = fit(problem, scene.prior, fit_weights, rays, scene.transform)
            if out is not None:
                boxes[k] = out["box"]
                kept.append(k)
    return dict(uid=item["uid"], suffix=prior["suffix"], boxes=boxes, edited=kept)


def build():
    sys.addaudithook(BASE.blind)
    CACHE.mkdir(parents=True, exist_ok=True)
    groups, _ = read_inputs()
    original = BASE.read(RUN / "seal.json")
    assert not original["labels_read"]
    cfg = protocol()
    panels = {}
    with ProcessPoolExecutor(10, initializer=init_worker) as pool:
        for p, group in groups.items():
            old = RUN / f"{p}.predictions.json"
            assert BASE.digest(old) == original["panels"][p]["payload"]
            data = list(pool.map(build_case, zip(group, BASE.read(old), strict=True), chunksize=10))
            file = CACHE / f"{p}.predictions.json"
            BASE.write(file, data)
            panels[p] = BASE.digest(file)
            print(p, len(data), "face interventions sealed", flush=True)
    BASE.write(CACHE / "seal.json", dict(panels=panels, protocol=cfg, labels_read=False))


def metric_row(task):
    from metrics import box_geometry, oriented_iou

    p, row, gt = task
    label = gt["box"]
    if p in PLATFORMS:
        values = one_iou((p, row, label))
    else:
        t = box_geometry(label[:7])
        values = {"oriented": {k: 0. if b is None else oriented_iou(t, box_geometry(b))
                                for k, b in row["boxes"].items()}}
    return dict(uid=row["uid"], platform=p, recording=gt["recording"], edited=row["edited"], **values)


def describe(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["platform"], r["recording"]].append(i)
    blocks = list(groups.values())
    n = np.asarray([len(g) for g in blocks])
    boot = np.random.default_rng(20261130).integers(len(blocks), size=(5000, len(blocks)))
    out = dict(n=len(rows), edited={k: sum(k in r["edited"] for r in rows) for k in ROWS})
    for m in ("official", "oriented"):
        if m not in rows[0]:
            continue
        ref = np.asarray([r[m]["P"] for r in rows])
        vals = {}
        for k in ("P", *ROWS):
            values = np.asarray([r[m][k] for r in rows])
            d = values - ref
            delta = np.asarray([d[g].sum() for g in blocks])
            interval = 100 * np.quantile(delta[boot].sum(1) / n[boot].sum(1), [.025, .975])
            vals[k] = dict(miou=100 * float(values.mean()), delta=100 * float(d.mean()),
                           acc50=100 * float((values > .5).mean()), ci95=interval.tolist())
        out[m] = vals
    return out


def score():
    groups, _ = read_inputs()
    seal = BASE.read(CACHE / "seal.json")
    assert seal["protocol"] == protocol() and not seal["labels_read"]
    for p in groups:
        assert seal["panels"][p] == BASE.digest(CACHE / f"{p}.predictions.json")
    install_scoring_geometry()
    data = {}
    with ProcessPoolExecutor(10, initializer=init_worker) as pool:
        for p, group in groups.items():
            rows = BASE.read(CACHE / f"{p}.predictions.json")
            gt = targets(p, group)
            result = list(pool.map(metric_row, ((p, r, gt[r["uid"]]) for r in rows), chunksize=16))
            previous = BASE.read(RUN / f"{p}.scored.json")
            assert all(a["uid"] == b["uid"] and
                       all(a[k]["P"] == b[k]["P"] for k in ("official", "oriented") if k in a)
                       for a, b in zip(result, previous, strict=True))
            data[p] = result
            print(p, len(result), "face groups scored", flush=True)
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"] + data["mono-train"]
    BASE.write(HERE / "face-group-results.json", dict(protocol=protocol(), seal=BASE.digest(CACHE / "seal.json"),
                                                    panels={p: describe(rows) for p, rows in data.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    {"build": build, "score": score}[parser.parse_args().stage]()
