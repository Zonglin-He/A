"""Paired deletions of the three geometry constraints in the frozen P3 reconstructor."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_no_ground_anchor_20261130"))
from p3_predict import bind, prepare
from run_p3 import BASE, OUT as FROZEN, QP, archived, init_worker, one_iou
from p2_predict import build_problem, fit, six
from p_reconstruction import no_enclosure
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = BASE.WORK / "runs/3eed-p3-constraint-ablation-20261130"
ARMS = ("P3", "no_envelope", "no_frustum", "no_size_prior")
METRICS = {"acc25": .25, "acc50": .50, "miou": None}
BOOTSTRAP_SEED = 20261130
BOOTSTRAP_DRAWS = 5000


def protocol():
    root = HERE.parents[1]
    registration = root / "QWEN_P3_CANDIDATE.json"
    reg = BASE.read(registration)
    for pin in (reg["entry"], *reg["dependency_pins"]):
        assert BASE.digest(root / pin["file"]) == pin["sha256"]
    return dict(code=BASE.digest(Path(__file__)), frozen_p3=BASE.digest(registration),
                frozen_predictions=BASE.digest(FROZEN / "seal.json"),
                frozen_support=BASE.digest(QP / "predictions.seal.json"),
                evaluator=BASE.digest(BASE.WORK / "assets/upstream-3eed/utils/eval_det.py"),
                qwen_revision=reg["qwen_revision"], prior_factor=1.0, new_qwen_calls=0, training_steps=0,
                arms={"P3": "Frozen P3 objective and candidate poses",
                      "no_envelope": "Positive widths (minimum 1e-5 m); drop only quantile enclosure bounds",
                      "no_frustum": "Drop visual frustum rows; keep original 2D ROI for binding",
                      "no_size_prior": "Zero the three size weights; keep Qwen heading and original fallback"},
                empty_fit="Use the original P3 fallback if no candidate can be scored. For the size deletion, "
                          "a query with zero visual rows has no scored geometric objective other than the shared gauge.",
                selection="Rerank identical yaw candidates by mean active fitting residual plus original ray residual",
                bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS, previous_exposure=True)


def local_faces(box, problem):
    axes, _, origin = problem[:3]
    center = (np.asarray(box[:3]) - origin) @ axes
    half = np.asarray(box[3:6]) / 2
    return np.column_stack((center - half, center + half)).ravel()


def envelope_free_fit(problem, prior, weights, rays, transform):
    from trace_pairs import clipped_residual, first_depth

    box = no_enclosure(problem, prior, weights)
    if box is None:
        return None
    # The existing unconstrained backend returns the fitted box. Evaluate it
    # using the same normalized objective and ray score as the frozen backend.
    f = local_faces(box, problem)
    bounds, a_image, b_image = problem[3], problem[8], problem[9]
    visual = a_image @ f - b_image
    vis_cost = np.sum(np.where(visual > 0, 1., six.INSIDE_WEIGHT) * visual ** 2)
    size_cost = np.square((six.WIDTH @ f - prior) / np.maximum(six.PRIOR_REL * prior, 1e-8)).sum()
    gauge_cost = np.square(six.GAUGE * (six.CENTER @ f - bounds.mean(axis=0))).sum()
    ray_cost = clipped_residual(first_depth(np.asarray(box), rays, transform), rays[:, 2], .50).mean()
    return dict(box=box, score=float((vis_cost + size_cost + gauge_cost) / (len(visual) + 3) + ray_cost))


def infer(scene, world, ids):
    fallback = None if scene is None else scene.fallback[0]
    if not len(ids):
        return (dict.fromkeys(ARMS, fallback), dict.fromkeys(ARMS, 0), dict.fromkeys(ARMS), 0)
    points, rays = world[ids], scene.rays[ids]
    prior, transform = scene.prior, scene.transform
    fits = {arm: [] for arm in ARMS}
    image_rows = 0
    orientations = six.yaw_candidates(points, float(scene.upright[6]))
    for yaw in orientations:
        problem, weights = build_problem(scene, points, rays, yaw, None, 0.)
        assert len(problem[6]) == 0
        image_rows = max(image_rows, len(problem[8]))
        no_visual = problem[:8] + (problem[8][:0], problem[9][:0]) + problem[10:]
        trials = {
            "P3": fit(problem, prior, weights, rays, transform),
            "no_envelope": envelope_free_fit(problem, prior, weights, rays, transform),
            "no_frustum": fit(no_visual, prior, (weights[0], weights[1][:0], weights[2]), rays, transform),
            "no_size_prior": fit(problem, prior, (weights[0], weights[1], np.zeros_like(weights[2])),
                                 rays, transform) if len(problem[8]) else None,
        }
        for arm, candidate in trials.items():
            if candidate is not None:
                assert np.isfinite(candidate["score"])
                fits[arm].append((candidate, problem))
    boxes, covers = dict.fromkeys(ARMS, fallback), dict.fromkeys(ARMS)
    for arm, candidates in fits.items():
        if candidates:
            best, problem = min(candidates, key=lambda pair: pair[0]["score"])
            box = boxes[arm] = best["box"]
            faces = local_faces(box, problem)
            covers[arm] = bool(np.all(faces >= problem[4] - 1e-7) and np.all(faces <= problem[5] + 1e-7))
    assert all(covers[arm] is not False for arm in ARMS if arm != "no_envelope")
    return boxes, {arm: len(candidates) for arm, candidates in fits.items()}, covers, image_rows


def predict_row(task):
    item, old, frozen_support = task
    assert item["uid"] == old["uid"] == frozen_support["uid"]
    scene, world = prepare(item["frame"], item["answers"])
    ids = np.empty(0, dtype=int) if world is None else bind(scene, world)[0]
    support_sha = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() if len(ids) else None
    assert len(ids) == old["support"] == frozen_support["support"]
    assert support_sha == frozen_support["support_digest"]
    boxes, fits, covers, image_rows = infer(scene, world, ids)
    assert boxes["P3"] == old["boxes"]["P3"] and (fits["P3"] == 0) == old["p3_fallback"]
    if image_rows == 0:
        assert boxes["P3"] == boxes["no_frustum"]
    return dict(uid=item["uid"], suffix=old["suffix"], support=len(ids), image_rows=image_rows,
                boxes=boxes, fitted_poses=fits, covers_envelope=covers)


def build(workers):
    sys.addaudithook(BASE.blind)
    spec = protocol()
    inputs, pins = read_inputs()
    old_seal = BASE.read(FROZEN / "seal.json")
    assert all(old_seal["inputs"][p] == pins[p] for p in PLATFORMS)
    OUT.mkdir(exist_ok=True, parents=True)
    payloads = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for platform in PLATFORMS:
            filename = f"{platform}.predictions.json"
            old = archived(FROZEN, filename, "seal.json", None)
            support = archived(QP, filename, "predictions.seal.json", "payload")
            jobs = zip(inputs[platform], old, support, strict=True)
            data = list(pool.map(predict_row, jobs, chunksize=12))
            path = OUT / filename
            BASE.write(path, data)
            payloads[platform] = BASE.digest(path)
            print(platform, len(data), "paired predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=spec, inputs={p: pins[p] for p in PLATFORMS},
                                       payloads=payloads, labels_read=False))


def score_row(task):
    platform, row, gt, old = task
    assert row["uid"] == old["uid"]
    results = one_iou((platform, row, gt["box"]))
    assert all(metrics["P3"] == old[scope]["P3"] for scope, metrics in results.items())
    p3 = row["boxes"]["P3"]
    return dict(uid=row["uid"], platform=platform, recording=gt["recording"], support=row["support"],
                image_rows=row["image_rows"], fitted_poses=row["fitted_poses"], covers=row["covers_envelope"],
                missing={arm: box is None for arm, box in row["boxes"].items()},
                changed_yaw={arm: bool(p3 is not None and box is not None and abs(np.sin(box[-1] - p3[-1])) > 1e-8)
                             for arm, box in row["boxes"].items()}, **results)


def summarize(rows):
    index = defaultdict(list)
    for i, row in enumerate(rows):
        index[row["platform"], row["recording"]].append(i)
    groups = list(index.values())
    sizes = np.array([len(group) for group in groups])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))
    denominator = sizes[draws].sum(1)

    def paired(difference):
        totals = np.array([difference[g].sum() for g in groups])
        return dict(pp=100 * float(difference.mean()),
                    ci95=(100 * np.quantile(totals[draws].sum(1) / denominator, [.025, .975])).tolist())

    out = dict(n=len(rows), recordings=len(groups), supported=sum(bool(row["support"]) for row in rows),
               image_rows=dict(Counter(row["image_rows"] for row in rows)), diagnostics={})
    for arm in ARMS:
        out["diagnostics"][arm] = dict(
            fitted=sum(bool(r["fitted_poses"][arm]) for r in rows),
            fallback=sum(not r["fitted_poses"][arm] for r in rows),
            newly_fallback=sum(bool(r["fitted_poses"]["P3"]) and not r["fitted_poses"][arm] for r in rows),
            missing=sum(r["missing"][arm] for r in rows), changed_yaw=sum(r["changed_yaw"][arm] for r in rows),
            outside_envelope=sum(r["covers"][arm] is False for r in rows))
    for scope in ("official", "oriented"):
        values = {arm: np.array([r[scope][arm] for r in rows]) for arm in ARMS}
        out[scope] = {arm: {} for arm in ARMS}
        for metric, threshold in METRICS.items():
            effective = values if threshold is None else {k: (x > threshold).astype(float) for k, x in values.items()}
            for arm, x in effective.items():
                out[scope][arm][metric] = 100 * float(x.mean())
                if arm != "P3":
                    out[scope][arm][metric + "_vs_p3"] = paired(x - effective["P3"])
    return out


def score(workers):
    seal_file = OUT / "seal.json"
    seal = BASE.read(seal_file)
    assert not seal["labels_read"] and seal["protocol"] == protocol()
    inputs, pins = read_inputs()
    assert {p: pins[p] for p in PLATFORMS} == seal["inputs"]
    assert all(BASE.digest(OUT / f"{p}.predictions.json") == seal["payloads"][p] for p in PLATFORMS)
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            gt = targets(p, inputs[p])
            rows = BASE.read(OUT / f"{p}.predictions.json")
            old = BASE.read(FROZEN / f"{p}.scored.json")
            jobs = ((p, row, gt[row["uid"]], ref) for row, ref in zip(rows, old, strict=True))
            panels[p] = list(pool.map(score_row, jobs, chunksize=16))
            BASE.write(OUT / f"{p}.scored.json", panels[p])
            print(p, len(rows), "official and oriented scores verified", flush=True)
    panels["3EED"] = [r for p in PLATFORMS for r in panels[p]]
    BASE.write(HERE / "results.json", dict(protocol=seal["protocol"], prediction_seal=BASE.digest(seal_file),
                                         panels={p: summarize(rows) for p, rows in panels.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
