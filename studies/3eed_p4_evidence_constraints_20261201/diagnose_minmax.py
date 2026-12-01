"""Attribute location and extent errors with the same raw-support min–max bounds."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from constraint_variants import HERE, bind_frame, bounded, box_from_faces, build_problem, objectives, orientations, stack
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets
from run_p3 import BASE, QP, archived, init_worker, one_iou

PARENT = BASE.WORK / "runs/3eed-p4-evidence-constraints-20261201"
OUT = BASE.WORK / "runs/3eed-p4-minmax-diagnosis-20261201"
NAMES = ("Full", "No Visual", "No Size", "No Visual Fixed Yaw", "No Size Fixed Yaw")
PURITY = .90
MIN_INLIERS = 5
SPAN_THRESHOLD = .75


def protocol():
    parent = BASE.read(PARENT / "seal.json")
    for name, expected in parent["protocol"]["code"].items():
        assert BASE.digest(HERE / name) == expected
    return dict(code=BASE.digest(Path(__file__)), parent=BASE.digest(PARENT / "seal.json"),
                p4=BASE.digest(HERE.parents[1] / "QWEN_P4_CANDIDATE.json"),
                arms=list(NAMES), purity=PURITY, min_inliers=MIN_INLIERS, span_threshold=SPAN_THRESHOLD,
                bootstrap_seed=20261201, bootstrap_draws=5000, new_model_calls=0)


def support_frame(item, archived_support):
    scene, world, ids = bind_frame(item["frame"], item["answers"])
    digest = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() if len(ids) else None
    assert digest == archived_support["support_digest"] and len(ids) == archived_support["support"]
    return scene, world, ids


def predict_row(task):
    item, parent, source = task
    assert item["uid"] == parent["uid"] == source["uid"]
    scene, world, ids = support_frame(item, source)
    fallback = None if scene is None else scene.fallback[0]
    boxes = dict.fromkeys(NAMES, fallback)
    base_yaw = None if not parent["fitted"]["hard_minmax"] else parent["boxes"]["hard_minmax"][-1]
    def make_result(selected=None):
        selected = selected or {}
        return dict(uid=item["uid"], suffix=parent["suffix"], boxes=boxes, support=len(ids),
                    fitted={name: name in selected for name in NAMES})

    if not len(ids):
        assert boxes["Full"] == parent["boxes"]["hard_minmax"]
        return make_result()
    points, rays = world[ids], scene.rays[ids]
    best = {}
    for yaw in orientations(points, float(scene.upright[6]), "two"):
        problem, _ = build_problem(scene, points, rays, yaw, None, 0.)
        chart = (points - problem[2]) @ problem[0]
        lo = np.column_stack((np.full(3, -np.inf), chart.max(0))).ravel()
        hi = np.column_stack((chart.min(0), np.full(3, np.inf))).ravel()
        rows = objectives(problem, scene.prior)
        settings = {"Full": tuple(rows.values()), "No Visual": (rows["size"], rows["center"]),
                    "No Size": (rows["center"], rows["image"])}
        for name, terms in settings.items():
            a, b = stack(terms)
            faces = bounded(a, b, lo, hi)
            box = None if faces is None else box_from_faces(faces, problem)
            if box is None:
                continue
            cost = float(np.square(a @ faces - b).sum())
            if name not in best or cost < best[name]:
                best[name], boxes[name] = cost, box
            if name != "Full" and yaw == base_yaw:
                key = name + " Fixed Yaw"
                best[key], boxes[key] = cost, box
    assert boxes["Full"] == parent["boxes"]["hard_minmax"]
    return make_result(best)


def build(workers):
    sys.addaudithook(BASE.blind)
    config = protocol()
    parent = BASE.read(PARENT / "seal.json")
    assert not parent["labels_read"] and parent["protocol"]["p4_registry"] == config["p4"]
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
            print(p, len(rows), "min-max paired predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=config, payloads=payloads, labels_read=False))


def score_row(task):
    from metrics import box_geometry

    p, item, source, row, previous, gt = task
    assert item["uid"] == source["uid"] == row["uid"] == previous["uid"]
    scene, world, ids = support_frame(item, source)
    score = one_iou((p, row, gt["box"]))
    assert all(v["Full"] == previous[k]["hard_minmax"] for k, v in score.items())
    diagnostic = None
    errors = {}
    if len(ids):
        c, half, axes, _ = box_geometry(gt["box"][:7])
        local = (world[ids] - c) @ axes
        inner = local[(np.abs(local) <= half + 1e-6).all(axis=1)]
        fraction = len(inner) / len(ids)
        diagnostic = dict(fraction=fraction, inliers=len(inner))
        if fraction >= PURITY and len(inner) >= MIN_INLIERS:
            lo, hi = inner.min(0), inner.max(0)
            r = (hi - lo) / (2 * half)
            diagnostic.update(ratios=r.tolist(), volume_ratio=float(r.prod()),
                              midpoint_error=float(np.linalg.norm((lo + hi) / 2)))
        for n, box in row["boxes"].items():
            if row["fitted"][n]:
                delta = scene.transform[:3, :3] @ (np.asarray(box[:3]) - c)
                errors[n] = [float(np.linalg.norm(delta)), float(np.linalg.norm(delta[:2])), float(abs(delta[2])),
                             float(abs(np.log(np.asarray(box[3:6]) / (2 * half)).sum()))]
    return dict(uid=row["uid"], platform=p, recording=gt["recording"], fitted=row["fitted"],
                support_diagnostic=diagnostic, errors=errors, **score)


def summarize(rows):
    clusters = defaultdict(list)
    for i, r in enumerate(rows):
        clusters[r["platform"], r["recording"]].append(i)
    groups = list(clusters.values())
    sizes = np.array([len(g) for g in groups])
    samples = np.random.default_rng(20261201).integers(len(groups), size=(5000, len(groups)))
    denominators = sizes[samples].sum(1)
    full = np.array([r["official"]["Full"] for r in rows])
    accuracy = {}
    for name in NAMES:
        x = np.array([r["official"][name] for r in rows])
        differences = x - full
        sums = np.asarray([differences[g].sum() for g in groups])
        accuracy[name] = dict(miou=float(100 * x.mean()), acc25=float(100 * (x > .25).mean()),
                              acc50=float(100 * (x > .50).mean()), difference=float(100 * differences.mean()),
                              ci95=(100 * np.quantile(sums[samples].sum(1) / denominators, [.025, .975])).tolist())
    eligible = [r["support_diagnostic"] for r in rows if r["support_diagnostic"] is not None]
    cohort = [d for d in eligible if "ratios" in d]
    ratios = np.asarray([d["ratios"] for d in cohort])
    support = dict(n=len(eligible), high_purity=len(cohort),
                   any_axis_below_75_percent=int((ratios.min(1) < SPAN_THRESHOLD).sum()),
                   axis_median=np.median(ratios, axis=0).tolist(),
                   volume_median=float(np.median([d["volume_ratio"] for d in cohort])),
                   midpoint_error_median=float(np.median([d["midpoint_error"] for d in cohort])))
    matched = {}
    for name in NAMES[1:]:
        pair = [r for r in rows if "Full" in r["errors"] and name in r["errors"]]
        matched[name] = dict(n=len(pair), medians={n: np.median([r["errors"][n] for r in pair], axis=0).tolist()
                                                   for n in ("Full", name)})
    return dict(n=len(rows), official=accuracy, matched=matched, support=support)


def score(workers):
    seal_file = OUT / "seal.json"
    seal = BASE.read(seal_file)
    assert not seal["labels_read"] and seal["protocol"] == protocol()
    inputs, pins = read_inputs()
    assert {p: pins[p] for p in PLATFORMS} == BASE.read(PARENT / "seal.json")["inputs"]
    assert all(BASE.digest(OUT / f"{p}.predictions.json") == seal["payloads"][p] for p in PLATFORMS)
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            gt = targets(p, inputs[p])
            f = f"{p}.predictions.json"
            rows, previous = BASE.read(OUT / f), BASE.read(PARENT / f"{p}.scored.json")
            src = archived(QP, f, "predictions.seal.json", "payload")
            jobs = ((p, item, part, row, old, gt[row["uid"]])
                    for item, part, row, old in zip(inputs[p], src, rows, previous, strict=True))
            panels[p] = list(pool.map(score_row, jobs, chunksize=12))
            BASE.write(OUT / f"{p}.scored.json", panels[p])
            print(p, len(rows), "novel ablations and GT support diagnostics scored", flush=True)
    panels["3EED"] = [r for p in PLATFORMS for r in panels[p]]
    BASE.write(HERE / "minmax-diagnosis.json", dict(protocol=protocol(), predictions_seal=BASE.digest(seal_file),
        error_order=["center_l2_m", "camera_lateral_l2_m", "camera_depth_abs_m", "abs_log_volume_ratio"],
        panels={p: summarize(rows) for p, rows in panels.items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", "score"))
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    {"build": build, "score": score}[args.phase](args.workers)
