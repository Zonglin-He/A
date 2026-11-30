"""Measure the value of ground-truth axis observability labels on fixed LiDAR support."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_evidence_centric_20261130"))

from panels import PLATFORMS, REG, RUN as PREVIOUS, install_scoring_geometry, read_inputs, targets
from reconstruct import FACTORS, TRIM, arm, base, boundary_box, traced
from mechanism_inputs import init_worker, one_iou

RUN = base.WORK / "runs/3eed-observability-oracle-20261130"
PREVIOUS_AGGREGATE = HERE.parent / "3eed_evidence_centric_20261130" / "reconstruction-results.json"
METHODS = ("Evidence", "Oracle-state", "Oracle-state+target-points")
ARMS = tuple(arm(m, f) for m in METHODS for f in FACTORS)
EDGE_FRACTION = 0.10
MIN_FACE_POINTS = 3
MIN_TARGET_POINTS = 5
SEED = 20261130
BOOTSTRAPS = 5000


def classify_faces(target_points, gt_bounds):
    """Identify observed extrema in the selected yaw's coordinate system."""
    count = np.zeros((2, 3), dtype=int)
    # A repeated return at the same 3D coordinate contributes once to evidence.
    samples = np.unique(target_points, axis=0)
    if len(samples) >= MIN_TARGET_POINTS:
        lo, hi = gt_bounds
        band = EDGE_FRACTION * (hi - lo)
        count[0] = (samples <= lo + band + 1e-8).sum(axis=0)
        count[1] = (samples >= hi - band - 1e-8).sum(axis=0)
    return count >= MIN_FACE_POINTS


def route(bounds, point_bounds, prior, observed, anchor, axes, yaw):
    """Use evidence for two measured faces, anchor one face, or retain the prior."""
    lo, hi = bounds
    point_lo, point_hi = point_bounds
    both = observed.all(axis=0)
    left_only = observed[0] & ~observed[1]
    right_only = ~observed[0] & observed[1]
    neither = ~observed.any(axis=0)
    span = point_hi - point_lo
    size = np.maximum(prior, span)
    size[both] = np.maximum(span[both], 1e-8)
    size[neither] = prior[neither]
    center = (lo + hi) / 2 + anchor * (size - (hi - lo)) / 2
    center[both] = (point_lo[both] + point_hi[both]) / 2
    center[left_only] = point_lo[left_only] + size[left_only] / 2
    center[right_only] = point_hi[right_only] - size[right_only] / 2
    return np.r_[axes @ center, size, yaw].tolist()


def evaluate(job):
    from metrics import box_geometry, oriented_iou
    from trace_pairs import box_axes

    p, item, known, label = job
    gt = label["box"]
    # Match the released evaluator's seven geometric fields on all three platforms.
    # Additional fields in the Drone and Quad records do not specify box rotation.
    gt_geometry = box_geometry(gt[:7])
    good = known["supported"]
    boxes = {arm("Evidence", f): known["boxes"][arm("Evidence", f)] for f in FACTORS}
    observed = precision = gt_bounds = target_count = None
    if good:
        actual, trace, region = traced(item["frame"], item["answers"])
        assert actual["boxes"]["D4"] == known["reference_d4"]
        assert actual["boxes"]["Lite-B"] == known["boxes"][arm("Lite-B", 1.)]
        proof, scene, _, _ = trace
        yaw = proof.reference[6]
        axes = box_axes(yaw)
        eye = np.linalg.inv(scene.transform)[:3, 3] @ axes
        support = scene.evidence.g.rigid_xyz(region.points, scene.raw_from_model)
        local = support @ axes
        raw_bounds = np.quantile(local, [TRIM, 1 - TRIM], axis=0)
        lo, hi = raw_bounds
        anchor = np.r_[(eye[:2] < lo[:2]).astype(float) - (eye[:2] > hi[:2]), 1.]
        gt_center, gt_half, gt_axes, gt_corners = gt_geometry
        inside = (np.abs((support - gt_center) @ gt_axes) <= gt_half + 1e-8).all(axis=1)
        target_points = local[inside]
        target_count = int(inside.sum())
        precision = float(inside.mean())
        corners = gt_corners @ axes
        gt_bounds = np.stack((corners.min(axis=0), corners.max(axis=0)))
        observed = classify_faces(target_points, gt_bounds)
        clean_bounds = (
            np.quantile(target_points, [TRIM, 1 - TRIM], axis=0) if observed.any() else raw_bounds
        )
        for f in FACTORS:
            prior = scene.prior * f
            assert np.allclose(
                boundary_box(raw_bounds, prior, eye, axes, yaw), boxes[arm("Evidence", f)],
                rtol=0., atol=1e-10,
            )
            boxes[arm("Oracle-state", f)] = route(raw_bounds, raw_bounds, prior, observed, anchor, axes, yaw)
            boxes[arm("Oracle-state+target-points", f)] = route(
                raw_bounds, clean_bounds, prior, observed, anchor, axes, yaw,
            )
    else:
        for method in METHODS[1:]:
            for f in FACTORS:
                boxes[arm(method, f)] = boxes[arm("Evidence", f)]
    if p in PLATFORMS:
        scored = one_iou((p, dict(boxes=boxes, suffix=known["suffix"]), gt))
    else:
        scored = {"oriented": {
            a: 0. if b is None else oriented_iou(gt_geometry, box_geometry(b))
            for a, b in boxes.items()
        }}
    errors = {}
    dimensions = {}
    if good:
        gt_size = gt_bounds[1] - gt_bounds[0]
        for a, b in boxes.items():
            errors[a] = dict(
                abs_log_size=np.abs(np.log(np.asarray(b[3:6]) / gt_size)).tolist(),
                signed_log_size=np.log(np.asarray(b[3:6]) / gt_size).tolist(),
                center_m=float(np.linalg.norm(np.asarray(b[:3]) - gt[:3])),
            )
            dimensions[a] = b[3:6]
    return dict(uid=item["uid"], recording=label["recording"], category=label["category"],
                sides=None if observed is None else observed.sum(axis=0).tolist(),
                support_purity=precision, target_points=target_count, dimensions=dimensions,
                errors=errors, **scored)


def metrics(rows, kind):
    values = np.asarray([[r[kind][a] for a in ARMS] for r in rows])
    by_recording = defaultdict(list)
    by_category = defaultdict(list)
    for i, r in enumerate(rows):
        by_recording[r["recording"]].append(i)
        by_category[r["category"]].append(i)
    result = {}
    for j, a in enumerate(ARMS):
        v = values[:, j]
        result[a] = dict(
            miou=100 * float(v.mean()), acc25=100 * float((v > .25).mean()),
            acc50=100 * float((v > .50).mean()),
            recording_macro_miou=100 * float(np.mean([v[idx].mean() for idx in by_recording.values()])),
            category_macro_miou=100 * float(np.mean([v[idx].mean() for idx in by_category.values()])),
        )

    groups = list(by_recording.values())
    bootstrap = np.random.default_rng(SEED).integers(len(groups), size=(BOOTSTRAPS, len(groups)))
    counts = np.asarray([len(g) for g in groups])
    result["paired_differences"] = {}
    control = {f: values[:, ARMS.index(arm("Evidence", f))] for f in FACTORS}
    for method in METHODS[1:]:
        for f in FACTORS:
            a = arm(method, f)
            dif = values[:, ARMS.index(a)] - control[f]
            result["paired_differences"][a] = paired(dif, groups, bootstrap, counts)
        size = {}
        mid = values[:, ARMS.index(arm(method, 1.))]
        for f in (.75, 1.25):
            # How much each Oracle reduces the mIoU penalty of moving off its own nominal score.
            dif = (values[:, ARMS.index(arm(method, f))] - mid) - (control[f] - control[1.])
            size[str(f)] = paired(dif, groups, bootstrap, counts)
        result["paired_differences"][method + "-penalty_reduction"] = size
    return result


def paired(dif, groups, bootstrap, counts):
    totals = np.asarray([dif[g].sum() for g in groups])
    distribution = 100 * totals[bootstrap].sum(1) / counts[bootstrap].sum(1)
    return dict(pp=100 * float(dif.mean()), ci95=np.quantile(distribution, [.025, .975]).tolist())


def geometry(rows):
    supported = [r for r in rows if r["sides"] is not None]
    if not supported:
        return dict(supported=0)
    sides = np.asarray([r["sides"] for r in supported])
    mask = {s: sides == s for s in range(3)}
    result = dict(
        supported=len(supported), axes_by_state_xyz=[m.sum(axis=0).tolist() for m in mask.values()],
        queries_by_double_axes=np.bincount(mask[2].sum(axis=1), minlength=4).tolist(),
        queries_no_observed_face=int((sides == 0).all(axis=1).sum()),
        queries_no_target_points=sum(r["target_points"] == 0 for r in supported),
        mean_support_purity=float(np.mean([r["support_purity"] for r in supported])), per_arm={},
    )
    for a in ARMS:
        absolute = np.asarray([r["errors"][a]["abs_log_size"] for r in supported])
        signed = np.asarray([r["errors"][a]["signed_log_size"] for r in supported])
        method, _ = a.split("@")
        dim = np.asarray([r["dimensions"][a] for r in supported])
        nominal = np.asarray([r["dimensions"][arm(method, 1.)] for r in supported])
        response = np.abs(np.log(dim / nominal))
        stats = dict(
            mean_abs_log_size_pct=100 * float(absolute.mean()),
            mean_abs_log_response_pct=100 * float(response.mean()),
            median_center_error_m=float(np.median([r["errors"][a]["center_m"] for r in supported])),
            by_state={},
        )
        for s, m in mask.items():
            stats["by_state"][str(s)] = None if not m.any() else dict(
                axes=int(m.sum()), mean_abs_log_size_pct=100 * float(absolute[m].mean()),
                median_signed_log_size_pct=100 * float(np.median(signed[m])),
                mean_abs_log_response_pct=100 * float(response[m].mean()),
            )
        result["per_arm"][a] = stats
    return result


def describe(rows, include_subsets=False):
    out = dict(n=len(rows), recordings=len({r["recording"] for r in rows}), geometry=geometry(rows))
    for kind in ("official", "oriented"):
        if all(kind in r for r in rows):
            out[kind] = metrics(rows, kind)
    if include_subsets:
        groups = {
            "at_least_one_double": [r for r in rows if r["sides"] is not None and 2 in r["sides"]],
            "supported_without_double": [r for r in rows if r["sides"] is not None and 2 not in r["sides"]],
        }
        out["subsets"] = {name: describe(q) for name, q in groups.items() if q}
    return out


def make_plan():
    from run_geometry import protocol

    _, pins = read_inputs()
    reference = base.read(PREVIOUS_AGGREGATE)
    assert protocol(pins) == reference["protocol"]
    for p in pins:
        assert base.digest(PREVIOUS / f"{p}.seal.json") == reference["receipts"][p]
    assert base.digest(REG) == reference["protocol"]["registration"]
    return dict(
        script_sha256=base.digest(Path(__file__)), previous_results_sha256=base.digest(PREVIOUS_AGGREGATE),
        previous_prediction_receipts=reference["receipts"], training_steps=0, new_model_calls=0,
        gt_geometry_fields=7,
        factors=FACTORS, quantiles=[TRIM, 1 - TRIM], edge_fraction=EDGE_FRACTION,
        min_face_points=MIN_FACE_POINTS, min_target_points=MIN_TARGET_POINTS, methods=METHODS,
        bootstraps=BOOTSTRAPS, seed=SEED,
    )


def run(workers):
    plan = make_plan()
    RUN.mkdir(parents=True, exist_ok=True)
    plan_path = RUN / "plan.json"
    # Record the oracle rules and cache identity before opening any diagnostic labels.
    base.write(plan_path, plan)
    install_scoring_geometry()
    inputs, _ = read_inputs()
    data = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in inputs.items():
            sealed = PREVIOUS / f"{p}.seal.json"
            assert base.digest(sealed) == plan["previous_prediction_receipts"][p]
            receipt = base.read(sealed)
            predictions = PREVIOUS / f"{p}.json"
            assert not receipt["labels_read"] and base.digest(predictions) == receipt["predictions"]
            known = base.read(predictions)
            assert [r["uid"] for r in known] == [r["uid"] for r in items]
            labels = targets(p, items)
            jobs = ((p, item, cached, labels[item["uid"]])
                    for item, cached in zip(items, known, strict=True))
            rows = list(pool.map(evaluate, jobs, chunksize=12))
            saved = PREVIOUS / f"{p}.scored.json"
            for row, old in zip(rows, base.read(saved), strict=True):
                assert row["uid"] == old["uid"] and (row["sides"] is not None) == old["supported"]
                for kind in ("oriented", "official"):
                    if kind in row:
                        for f in FACTORS:
                            a = arm("Evidence", f)
                            assert row[kind][a] == old[kind][a]
            data[p] = rows
            base.write(RUN / f"{p}.scored.json", rows)
            print(p, len(rows), "scored and matched to the fixed-support control", flush=True)
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"] + data["mono-train"]
    result = dict(protocol=base.read(plan_path), panels={p: describe(rows, True) for p, rows in data.items()})
    reports = result["panels"]
    result["panel_equal_oriented_miou"] = {
        a: float(np.mean([reports[p]["oriented"][a]["miou"] for p in ("3EED", "Mono3DRefer", "kitti")]))
        for a in ARMS
    }
    base.write(HERE / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.workers)
