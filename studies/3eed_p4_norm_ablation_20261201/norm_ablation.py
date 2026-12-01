"""Compare unweighted metre residuals and removal of the midpoint term in min–max P4."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parent / "3eed_p4_evidence_constraints_20261201"
sys.path.insert(0, str(P4))

from p4_minmax_predict import ARMS, bind_frame, fit, minmax_problem, orientations, six
from constraint_variants import bounded, box_from_faces, stack
from diagnose_minmax import BASE, PARENT, PLATFORMS, QP, archived, init_worker, one_iou, read_inputs, support_frame
from panels import install_scoring_geometry, targets

FROZEN = BASE.WORK / "runs/3eed-p4-pure-minmax-20261201"
OUT = BASE.WORK / "runs/3eed-p4-norm-ablation-20261201"
SETTINGS = {
    "weighted_center": (False, True),
    "weighted_no_center": (False, False),
    "plain_center": (True, True),
    "plain_no_center": (True, False),
}
NAMES = tuple(SETTINGS)
ORIGINAL = ARMS["joint_two"]
NO_CENTER = replace(ORIGINAL, center=False)
DRAWS = 5000
SEED = 20261201


def protocol():
    root = HERE.parents[1]
    registry_path = root / "QWEN_P4_CANDIDATE.json"
    registry = BASE.read(registry_path)
    for pin in (registry["entry"], *registry["dependency_pins"]):
        assert BASE.digest(root / pin["file"]) == pin["sha256"]
    verification = BASE.read(P4 / "p4-minmax-verification.json")
    reference_seal = BASE.digest(FROZEN / "seal.json")
    assert verification["prediction_seal_sha256"] == reference_seal
    return dict(
        code={p.name: BASE.digest(p) for p in (Path(__file__), P4 / "constraint_variants.py", P4 / "diagnose_minmax.py")},
        registry=BASE.digest(registry_path),
        baseline_seal=reference_seal,
        support_seal=BASE.digest(QP / "predictions.seal.json"),
        evaluator=BASE.digest(BASE.WORK / "assets/upstream-3eed/utils/eval_det.py"),
        arms=list(NAMES), previous_val_exposure=True, qwen_calls=0, training_steps=0,
        bootstrap_seed=SEED, bootstrap_draws=DRAWS,
        plain_loss="Unit weights on camera-plane distances in metres and side-length differences in metres.",
    )


def visual_scales(scene, rays):
    """Recover the row scales used by the frozen frustum builder."""
    camera, _, _, _ = scene.spec.validated()
    roi = scene.window
    active = np.r_[roi[:2], scene.size - roi[2:]] > six.TRUNCATION * np.tile(scene.size, 2)
    width_height = (roi[2:] - roi[:2]) * np.median(rays[:, 2]) / np.diag(camera)[:2]
    return np.maximum(six.VISUAL_FLOOR, six.VISUAL_REL * np.tile(width_height, 2))[active]


def fit_plain(problem, prior, image_rows, center):
    terms = [(six.WIDTH, prior)]
    if center:
        terms.append((six.GAUGE * six.CENTER, six.GAUGE * problem[3].mean(0)))
    terms.append(image_rows)
    a, b = stack(terms)
    lower, upper = problem[4:6]
    faces = bounded(a, b, lower, upper)
    if faces is None:
        return None
    assert np.all(faces >= lower - 1e-8) and np.all(faces <= upper + 1e-8)
    box = box_from_faces(faces, problem)
    if box is None:
        return None
    return box, float(np.square(a @ faces - b).sum()) / (len(image_rows[0]) + 3)


def infer(scene, world, ids, variants=NAMES):
    fallback = None if scene is None else scene.fallback[0]
    settings = {name: SETTINGS[name] for name in variants}
    boxes = dict.fromkeys(settings, fallback)
    costs = {}
    edge_count = None
    if len(ids):
        points, rays = world[ids], scene.rays[ids]
        use_plain = any(plain for plain, _ in settings.values())
        scales = None
        for yaw in orientations(points, float(scene.upright[6]), "two"):
            problem = minmax_problem(scene, points, rays, yaw)
            image, rhs = problem[8:10]
            edge_count = len(image)
            if use_plain and edge_count and scales is None:
                scales = visual_scales(scene, rays)
            raw_image = (image, rhs) if scales is None else (image * scales[:, None], rhs * scales)
            for name, (plain, center) in settings.items():
                if plain:
                    result = fit_plain(problem, scene.prior, raw_image, center)
                else:
                    result, _ = fit(problem, scene.prior, ORIGINAL if center else NO_CENTER)
                if result is None:
                    continue
                box, cost = result
                if cost < costs.get(name, np.inf):
                    costs[name], boxes[name] = cost, list(box)
    return boxes, {name: name in costs for name in settings}, edge_count


def predict(frame, replies, variant="plain_no_center"):
    """Run the specified reconstruction through P4's ordinary sensor entry point."""
    scene, world, ids = bind_frame(frame, replies)
    return {"box": infer(scene, world, ids, (variant,))[0][variant]}


def predict_row(task):
    item, frozen, support = task
    assert item["uid"] == frozen["uid"] == support["uid"]
    scene, world, ids = support_frame(item, support)
    boxes, fitted, edges = infer(scene, world, ids)
    assert boxes[NAMES[0]] == frozen["boxes"]["pure_minmax"], item["uid"]
    assert fitted[NAMES[0]] == frozen["fitted"]
    return dict(uid=item["uid"], suffix=frozen["suffix"], boxes=boxes, fitted=fitted, edges=edges)


def build(workers):
    sys.addaudithook(BASE.blind)
    config = protocol()
    baseline = BASE.read(FROZEN / "seal.json")
    inputs, pins = read_inputs()
    assert len(PLATFORMS) == 3 and sum(len(inputs[p]) for p in PLATFORMS) == 9694
    assert not baseline["labels_read"]
    assert baseline["protocol"]["parent"] == BASE.digest(PARENT / "seal.json")
    assert BASE.read(PARENT / "seal.json")["inputs"] == {p: pins[p] for p in PLATFORMS}
    OUT.mkdir(parents=True, exist_ok=True)
    payloads = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            f = f"{p}.predictions.json"
            assert BASE.digest(FROZEN / f) == baseline["payloads"][p]
            src = archived(QP, f, "predictions.seal.json", "payload")
            jobs = zip(inputs[p], BASE.read(FROZEN / f), src, strict=True)
            rows = list(pool.map(predict_row, jobs, chunksize=12))
            BASE.write(OUT / f, rows)
            payloads[p] = BASE.digest(OUT / f)
            print(p, len(rows), "paired predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=config, inputs={p: pins[p] for p in PLATFORMS},
                                       payloads=payloads, labels_read=False))


def score_row(task):
    p, row, frozen, gt = task
    assert row["uid"] == frozen["uid"]
    scores = one_iou((p, row, gt["box"]))
    assert all(s[NAMES[0]] == frozen[metric]["pure_minmax"] for metric, s in scores.items())
    base_box = row["boxes"][NAMES[0]]
    centers = {}
    yaw_change = {}
    for name, box in row["boxes"].items():
        if row["fitted"][name] and row["fitted"][NAMES[0]]:
            centers[name] = float(np.linalg.norm(np.subtract(box[:3], base_box[:3])))
            yaw_change[name] = bool(abs(np.sin(box[-1] - base_box[-1])) > 1e-8)
    return dict(uid=row["uid"], recording=gt["recording"], platform=p, fitted=row["fitted"],
                missing={name: box is None for name, box in row["boxes"].items()}, edges=row["edges"],
                centers=centers, yaw_changes=yaw_change, **scores)


def summarize(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["platform"], row["recording"]].append(i)
    groups = list(groups.values())
    sizes = np.array([len(g) for g in groups])
    draws = np.random.default_rng(SEED).integers(len(groups), size=(DRAWS, len(groups)))
    denom = sizes[draws].sum(1)

    def paired(diff):
        total = np.array([diff[g].sum() for g in groups])
        return dict(pp=100 * float(diff.mean()),
                    ci95=(100 * np.quantile(total[draws].sum(1) / denom, [.025, .975])).tolist())

    result = dict(n=len(rows), recordings=len(groups),
                  support=sum(r["edges"] is not None for r in rows),
                  visual_edges={str(k): sum(r["edges"] == k for r in rows) for k in range(5)})
    result["coverage"] = {}
    for name in NAMES:
        shifts = [r["centers"][name] for r in rows if name in r["centers"]]
        result["coverage"][name] = dict(fitted=sum(r["fitted"][name] for r in rows),
            missing=sum(r["missing"][name] for r in rows), compared_centers=len(shifts),
            center_shift_median_m=float(np.median(shifts)) if shifts else None,
            center_shift_gt_5cm=sum(s > .05 for s in shifts),
            yaw_changes=sum(r["yaw_changes"].get(name, False) for r in rows))
    for metric in ("official", "oriented"):
        data = {name: np.array([r[metric][name] for r in rows]) for name in NAMES}
        fields = result[metric] = {name: {} for name in NAMES}
        for key, cutoff in (("miou", None), ("acc25", .25), ("acc50", .50)):
            values = data if cutoff is None else {name: (x > cutoff).astype(float) for name, x in data.items()}
            for name, val in values.items():
                fields[name][key] = 100 * float(val.mean())
                if name != NAMES[0]:
                    fields[name][key + "_vs_p4"] = paired(val - values[NAMES[0]])
    return result


def score(workers):
    seal_file = OUT / "seal.json"
    seal = BASE.read(seal_file)
    assert not seal["labels_read"] and seal["protocol"] == protocol()
    inputs, pins = read_inputs()
    assert seal["inputs"] == {p: pins[p] for p in PLATFORMS}
    assert all(BASE.digest(OUT / f"{p}.predictions.json") == seal["payloads"][p] for p in PLATFORMS)
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            gt = targets(p, inputs[p])
            rows = BASE.read(OUT / f"{p}.predictions.json")
            frozen = BASE.read(FROZEN / f"{p}.scored.json")
            jobs = ((p, row, old, gt[row["uid"]]) for row, old in zip(rows, frozen, strict=True))
            panels[p] = list(pool.map(score_row, jobs, chunksize=16))
            BASE.write(OUT / f"{p}.scored.json", panels[p])
            print(p, len(rows), "paired predictions scored", flush=True)
    panels["3EED"] = [row for p in PLATFORMS for row in panels[p]]
    BASE.write(HERE / "results.json", dict(protocol=seal["protocol"], seal=BASE.digest(seal_file),
                                           panels={p: summarize(rows) for p, rows in panels.items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
