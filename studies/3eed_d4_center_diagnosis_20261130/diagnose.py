"""Diagnose D4 with the original depth window and two offline GT support substitutions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for study in ("3eed_d4_external_baselines_20261130", "3eed_d4_paper_20261130"):
    sys.path.insert(0, str(HERE.parent / study))
from core_ablation import RUN as CORE, base, d3, one_iou
from depth_entry import prepare
from rescore import validate_rows
from run_qwen_3eed import D4_REGISTRATION
from score_table import summary
from standalone_d4 import UngroundedEvidence
from tf_regions import Region
from training_free_entry import depth_regions, fit_region

RUN = base.WORK / "runs/3eed-d4-center-diagnosis-20261130"
CENTER = base.WORK / "runs/3eed-d4-size-diagnosis-20261130"
ARMS = ("D4", "oracle_window", "oracle_support", "gt_center")
MIN_SUPPORT = 5
WIDTH_FACTOR = .8
INSIDE_EPS = 1e-8


def init_worker():
    d3.d2.init_worker({})
    d3.previous.init_eval()


def pick_window(depths, target, width):
    """Rank the D4 window family by GT count, then D4 count, then earliest start."""
    order = np.argsort(depths, kind="stable")
    depth = depths[order]
    left = np.arange(len(order))
    right = np.searchsorted(depth, depth + width, side="right")
    total = right - left
    valid = np.flatnonzero(total >= MIN_SUPPORT)
    if not len(valid):
        return None, None
    prefix = np.r_[0, np.cumsum(target[order], dtype=int)]
    hits = prefix[right] - prefix[left]
    best = int(valid[np.lexsort((valid, -total[valid], -hits[valid]))[0]])
    return order[best:right[best]], int(hits[best])


def center_error(box, center, transform):
    if box is None:
        return None
    difference = np.asarray(box[:3]) - center
    return dict(distance=float(np.linalg.norm(difference)),
                horizontal=float(np.linalg.norm(difference[:2])),
                vertical=float(abs(difference[2])),
                camera_depth_signed=float(transform[2, :3] @ difference))


def query(job):
    from metrics import box_geometry

    platform, item, reply, target, frozen, previous = job
    scene, span = prepare(item["frame"], reply, None)
    boxes = dict.fromkeys(ARMS)
    reference = None
    center, half, axes, _ = box_geometry(target[:7])
    selected_n = selected_gt = best_n = best_gt = roi_n = gt_n = 0
    width = gt_span = None
    support_applied = window_changed = False
    camera_transform = None

    if scene is not None:
        boxes = dict.fromkeys(ARMS, scene.fallback[0])
        camera_transform = scene.transform
        if scene.window is not None:
            evidence = UngroundedEvidence(item["frame"], None)
            evidence.raw = scene.evidence.raw
            scene = replace(scene, evidence=evidence)
            g = evidence.g
            indices = np.flatnonzero(g.inside(scene.uv, scene.window))
            roi_n = len(indices)
            depths = scene.rays[indices, 2]
            model = g.rigid_xyz(scene.rays[indices], evidence.raw["transform"])
            raw = g.rigid_xyz(model, scene.raw_from_model)
            membership = (np.abs((raw - center) @ axes) <= half + INSIDE_EPS).all(axis=1)
            gt_n = int(membership.sum())
            width = float(WIDTH_FACTOR * span)
            if gt_n:
                gt_span = float(np.ptp(depths[membership]))

            regions = depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
            winners, best_gt = pick_window(depths, membership, width)
            assert bool(regions) == (winners is not None)
            original = fit = None
            if regions:
                original = regions[0]
                fit = fit_region(scene, original)
                boxes = dict.fromkeys(ARMS, fit["box"])
                selected_n = len(original.associated)
                selected_gt = int(membership[np.searchsorted(indices, original.associated)].sum())
                best_n = len(winners)
                assert selected_gt <= best_gt <= gt_n and best_n <= selected_n
                winning_ids = indices[winners]
                window_changed = not np.array_equal(original.associated, winning_ids)
                if window_changed:
                    alternative = Region(model[winners], winning_ids, float(best_n))
                    boxes["oracle_window"] = fit_region(scene, alternative)["box"]
            else:
                best_gt = 0
            if gt_n >= MIN_SUPPORT:
                support_applied = True
                # D4 preserves increasing optical depth across the returns.
                positives = np.flatnonzero(membership)
                positives = positives[np.argsort(depths[positives], kind="stable")]
                support = Region(model[positives], indices[positives], float(gt_n))
                evidence.ground_scene(scene.spec, scene.size)
                pure = fit if original is not None and np.array_equal(support.associated, original.associated) else fit_region(scene, support)
                boxes["oracle_support"], reference = pure["box"], pure["reference"]

    assert boxes["D4"] == frozen["boxes"]["D4"], item["uid"]
    if boxes["D4"] is not None:
        boxes["gt_center"] = center.tolist() + boxes["D4"][3:]
    scores = one_iou((platform, dict(suffix=item["frame"]["suffix"], boxes=boxes), target))
    for kind in ("official", "oriented"):
        assert scores[kind]["D4"] == previous[kind]["D4"]
        assert scores[kind]["gt_center"] == previous[kind]["gt_center"]
    centers = {name: center_error(box, center, camera_transform) for name, box in boxes.items()}
    centers["oracle_support_reference"] = center_error(reference, center, camera_transform)
    return dict(uid=item["uid"], valid_roi=width is not None, roi=roi_n, gt=gt_n,
                selected=selected_n, selected_gt=selected_gt, best=best_n, best_gt=best_gt,
                width=width, gt_span=gt_span, window_changed=window_changed,
                support_applied=support_applied, centers=centers, **scores)


def ratio_summary(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)))


def support_stats(rows):
    selected = [r for r in rows if r["selected"]]
    visible = [r for r in selected if r["gt"]]
    eligible = [r for r in selected if r["support_applied"]]
    baseline_recall = [r["selected_gt"] / r["gt"] for r in eligible]
    optimum_recall = [r["best_gt"] / r["gt"] for r in eligible]
    return dict(
        queries=len(rows), valid_roi=sum(r["valid_roi"] for r in rows),
        valid_roi_has_target=sum(r["valid_roi"] and r["gt"] > 0 for r in rows),
        valid_roi_has_five_target=sum(r["valid_roi"] and r["gt"] >= MIN_SUPPORT for r in rows),
        selected=len(selected), selected_has_target=len(visible),
        selected_without_target=len(selected) - len(visible),
        selected_missed_all_target=sum(r["selected_gt"] == 0 for r in visible),
        selected_precision=ratio_summary([r["selected_gt"] / r["selected"] for r in selected]),
        selected_recall_with_target=ratio_summary([r["selected_gt"] / r["gt"] for r in visible]),
        eligible=len(eligible), oracle_support_applied=sum(r["support_applied"] for r in rows),
        window_changed=sum(r["window_changed"] for r in rows),
        eligible_window_changed=sum(r["window_changed"] for r in eligible),
        eligible_precision_D4=ratio_summary([r["selected_gt"] / r["selected"] for r in eligible]),
        eligible_precision_oracle=ratio_summary([r["best_gt"] / r["best"] for r in eligible]),
        eligible_recall_D4=ratio_summary(baseline_recall),
        eligible_recall_oracle=ratio_summary(optimum_recall),
        eligible_mean_recall_loss_ranking=float(np.mean(np.asarray(optimum_recall) - baseline_recall)),
        eligible_mean_recall_loss_width=float(1 - np.mean(optimum_recall)),
        eligible_truncated_by_width=sum(r["best_gt"] < r["gt"] for r in eligible),
        eligible_target_span_wider=sum(r["gt_span"] > r["width"] for r in eligible),
    )


def center_summary(rows):
    names = (*ARMS, "oracle_support_reference")
    out = {}
    for name in names:
        vectors = [r["centers"][name] for r in rows if r["centers"][name] is not None]
        if vectors:
            distances = np.array([v["distance"] for v in vectors])
            out[name] = dict(n=len(vectors), mean_m=float(distances.mean()), median_m=float(np.median(distances)),
                             p90_m=float(np.quantile(distances, .9)), over_1m=int((distances > 1.).sum()),
                             horizontal_median_m=float(np.median([v["horizontal"] for v in vectors])),
                             vertical_median_m=float(np.median([v["vertical"] for v in vectors])),
                             camera_depth_signed_median_m=float(np.median([v["camera_depth_signed"] for v in vectors])))
    return out


def run(workers):
    from qwen_cache import input_key

    seal = base.read(CORE / "core-seal.json")
    d4_plan = CORE / "plan.json"
    assert seal["plan"] == base.digest(d4_plan)
    assert seal["result"] == base.digest(CORE / "core-results.json")
    assert base.read(d4_plan)["registration"] == base.digest(D4_REGISTRATION)
    center_results = base.read(CENTER / "results.json")
    assert center_results["d4_registration"] == base.digest(D4_REGISTRATION)
    assert center_results["core"] == base.digest(CORE / "core-seal.json")
    roster, inventory = base.roster()
    replies, cached = base.replies(roster)
    assert cached == base.locked()["qwen"] and not any(cached["absent"].values())
    frozen = {}
    # Verify all prediction archives before opening offline labels.
    for platform, items in roster.items():
        path = CORE / "predictions" / f"{platform}.json"
        stamp = path.with_suffix(".seal.json")
        assert seal["predictions"][platform] == base.digest(stamp)
        receipt = base.read(stamp)
        assert receipt["payload"] == base.digest(path) and receipt["labels_read"] is False
        rows = base.read(path)
        validate_rows(rows, items)
        frozen[platform] = rows

    RUN.mkdir(parents=True, exist_ok=True)
    raw = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in roster.items():
            label_path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert base.digest(label_path) == inventory["labels"][f"{p}-val"]
            truth = {r["uid"]: r["box"] for r in base.read(label_path)}
            assert truth.keys() == {item["uid"] for item in items}
            prior = base.read(CENTER / f"{p}.diagnosis.json")
            assert [r["uid"] for r in prior] == [item["uid"] for item in items]
            jobs = ((p, item, None if item["missing"] else replies[input_key(item["frame"])],
                     truth[item["uid"]], prediction, prev)
                    for item, prediction, prev in zip(items, frozen[p], prior, strict=True))
            raw[p] = list(pool.map(query, jobs, chunksize=12))
            base.write(RUN / f"{p}.diagnosis.json", raw[p])
            print(p, len(raw[p]), "queries verified", flush=True)

    parts = dict(raw, pooled=[row for rows in raw.values() for row in rows])
    clusters = {p: [r["recording"] for r in items] for p, items in roster.items()}
    metrics = {}
    for kind in ("official", "oriented"):
        values = {p: {name: np.asarray([r[kind][name] for r in rows]) for name in ARMS}
                  for p, rows in parts.items()}
        scores = {p: {name: summary(v) for name, v in group.items()} for p, group in values.items()}
        for p in parts:
            assert all(scores[p][a] == center_results["metrics"][kind]["platform"][p][a]
                       for a in ("D4", "gt_center"))
        metrics[kind] = dict(platform=scores, paired={
            arm: d3.previous.paired({
                p: {"TF2": values[p][arm], "historical_F": values[p]["D4"]} for p in raw
            }, clusters) for arm in ARMS[1:]
        })
    supports = {p: support_stats(rows) for p, rows in parts.items()}
    for value in supports.values():
        assert value["eligible_truncated_by_width"] == value["eligible_target_span_wider"]
    base.write(RUN / "results.json", dict(
        method=base.digest(D4_REGISTRATION), core=base.digest(CORE / "core-seal.json"),
        previous_gt_center=base.digest(CENTER / "results.json"), code=base.digest(Path(__file__)),
        protocol=dict(min_support=MIN_SUPPORT, width_factor=WIDTH_FACTOR, no_new_model_calls=True),
        inputs={p: inventory["inputs"][f"{p}-val"] for p in raw},
        labels={p: inventory["labels"][f"{p}-val"] for p in raw},
        recordings={p: len(set(group)) for p, group in clusters.items()},
        support=supports,
        center_all_valid={p: center_summary(rows) for p, rows in parts.items()},
        center_with_gt_support={p: center_summary([r for r in rows if r["support_applied"]]) for p, rows in parts.items()},
        metrics=metrics,
    ))
    print(metrics["official"]["platform"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
