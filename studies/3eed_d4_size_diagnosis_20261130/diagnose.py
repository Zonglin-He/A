"""Diagnose size errors and paired GT interventions on the sealed D4 Val boxes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for study in ("3eed_d4_external_baselines_20261130", "3eed_d4_paper_20261130"):
    sys.path.insert(0, str(HERE.parent / study))
from core_ablation import RUN as CORE, base, d3, one_iou
from rescore import validate_rows
from run_qwen_3eed import D4_REGISTRATION
from score_table import summary

RUN = base.WORK / "runs/3eed-d4-size-diagnosis-20261130"
ARMS = ("D4", "expand_only", "shrink_only", "gt_dims", "volume_matched", "gt_center")
AXES = ("length", "width", "height")
EPS = 1e-6
LARGE = .10


def dimension_order(yaw_pred, yaw_gt):
    difference = yaw_pred - yaw_gt
    return [1, 0, 2] if abs(np.sin(difference)) > abs(np.cos(difference)) else [0, 1, 2]


def valid_box(box):
    return len(box) == 7 and np.isfinite(box).all() and np.all(np.asarray(box[3:6]) > 0)


def diagnose_one(task):
    platform, row, target = task
    gt = np.asarray(target[:7], dtype=float)
    assert valid_box(gt)
    pred = row["boxes"]["D4"]
    boxes = dict.fromkeys(ARMS, pred)
    errors = {}
    swap = projected = False
    if pred is not None:
        assert valid_box(pred)
        dims = np.asarray(pred[3:6], dtype=float)
        order = dimension_order(pred[6], gt[6])
        swap = order[0] == 1
        dims_gt = gt[3:6][order]
        for name in ("D4", "reference_size", "frozen_qwen"):
            source = row["boxes"][name]
            assert valid_box(source)
            source_order = dimension_order(source[6], gt[6])
            matched = np.asarray(source[3:6])[source_order]
            errors[name] = (matched / gt[3:6] - 1).tolist()
        reference = row["boxes"]["reference_size"]
        assert reference[6:] == pred[6:] and np.all(dims <= np.asarray(reference[3:6]) + EPS)
        projected = np.any(dims < np.asarray(reference[3:6]) - EPS)
        # Hold the predicted center and yaw fixed for every size modification.
        for arm, replacement in (
            ("expand_only", np.maximum(dims, dims_gt)),
            ("shrink_only", np.minimum(dims, dims_gt)),
            ("gt_dims", dims_gt),
            ("volume_matched", dims * np.exp(np.log(dims_gt / dims).mean())),
        ):
            boxes[arm] = pred[:3] + replacement.tolist() + pred[6:]
        boxes["gt_center"] = gt[:3].tolist() + pred[3:]
    values = one_iou((platform, dict(suffix=row["suffix"], boxes=boxes), target))
    return dict(uid=row["uid"], errors=errors, swapped=bool(swap), clipped=bool(projected), **values)


def errors_by_axis(error):
    n = len(error)
    axes = {}
    for j, label in enumerate(AXES):
        e = error[:, j]
        axes[label] = dict(
            median_pct=float(100 * np.median(e)), under=int((e < -EPS).sum()),
            over=int((e > EPS).sum()), within_10pct=int((abs(e) <= LARGE).sum()),
            under_gt_10pct=int((e < -LARGE).sum()), over_gt_10pct=int((e > LARGE).sum()),
            under_gt_20pct=int((e < -.20).sum()), over_gt_20pct=int((e > .20).sum()),
        )
        axes[label]["equal"] = n - axes[label]["under"] - axes[label]["over"]
    return dict(axes=axes, median_volume_ratio=float(np.median(np.prod(1 + error, axis=1))),
                n=n, any_under_gt_10pct=int((error < -LARGE).any(1).sum()),
                any_over_gt_10pct=int((error > LARGE).any(1).sum()),
                both_gt_10pct=int(((error < -LARGE).any(1) & (error > LARGE).any(1)).sum()))


def score_changes(new, old):
    return dict(
        improved=int((new > old + EPS).sum()), worsened=int((new < old - EPS).sum()),
        net_acc50_hits=int((new > .5).sum() - (old > .5).sum()),
        gained_acc50=int(((new > .5) & (old <= .5)).sum()),
        lost_acc50=int(((new <= .5) & (old > .5)).sum()),
    )


def run(workers):
    seal = base.read(CORE / "core-seal.json")
    d4_plan = CORE / "plan.json"
    core_result = CORE / "core-results.json"
    assert seal["plan"] == base.digest(d4_plan)
    assert seal["result"] == base.digest(core_result)
    assert base.read(d4_plan)["registration"] == base.digest(D4_REGISTRATION)
    roster, inventory = base.roster()
    sealed = {}
    for platform, queries in roster.items():
        path = CORE / "predictions" / f"{platform}.json"
        stamp = path.with_suffix(".seal.json")
        assert seal["predictions"][platform] == base.digest(stamp)
        receipt = base.read(stamp)
        assert receipt["payload"] == base.digest(path) and receipt["labels_read"] is False
        rows = base.read(path)
        validate_rows(rows, queries)
        sealed[platform] = rows

    RUN.mkdir(parents=True, exist_ok=True)
    results = {}
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for platform, rows in sealed.items():
            path = base.TABLE / "labels-offline" / f"{platform}-val.json"
            assert base.digest(path) == inventory["labels"][f"{platform}-val"]
            gt = {item["uid"]: item["box"] for item in base.read(path)}
            assert gt.keys() == {r["uid"] for r in rows}
            tasks = ((platform, row, gt[row["uid"]]) for row in rows)
            out = list(pool.map(diagnose_one, tasks, chunksize=32))
            previous = base.read((CORE / "predictions" / f"{platform}.scores.json"))
            for new, old in zip(out, previous, strict=True):
                assert new["uid"] == old["uid"]
                assert all(new[kind]["D4"] == old[kind]["D4"] for kind in ("official", "oriented"))
            results[platform] = out
            base.write(RUN / f"{platform}.diagnosis.json", out)
            print(f"Verified {platform}: {len(out)} queries", flush=True)

    parts = dict(results, pooled=[row for rows in results.values() for row in rows])
    counts = {p: dict(queries=len(rows), valid=sum(bool(r["errors"]) for r in rows),
                      swapped=sum(r["swapped"] for r in rows), clipped=sum(r["clipped"] for r in rows))
              for p, rows in parts.items()}
    errors = {p: {name: errors_by_axis(np.asarray([r["errors"][name] for r in rows if r["errors"]]))
                  for name in ("D4", "reference_size", "frozen_qwen")} for p, rows in parts.items()}
    clusters = {p: [r["recording"] for r in group] for p, group in roster.items()}
    metrics = {}
    for kind in ("official", "oriented"):
        values = {p: {arm: np.array([r[kind][arm] for r in rows]) for arm in ARMS} for p, rows in parts.items()}
        metrics[kind] = dict(
            platform={p: {a: summary(v) for a, v in vals.items()} for p, vals in values.items()},
            changes={p: {a: score_changes(v, vals["D4"]) for a, v in vals.items() if a != "D4"}
                     for p, vals in values.items()},
            paired={arm: d3.previous.paired({
                p: {"TF2": values[p][arm], "historical_F": values[p]["D4"]} for p in roster
            }, clusters) for arm in ARMS if arm != "D4"},
        )
    out = dict(description="Offline GT substitutions on the sealed D4 boxes",
               d4_registration=base.digest(D4_REGISTRATION), core=base.digest(CORE / "core-seal.json"),
               protocol_code_sha256=base.digest(Path(__file__)),
               input_sha256={p: inventory["inputs"][f"{p}-val"] for p in roster},
               label_sha256={p: inventory["labels"][f"{p}-val"] for p in roster},
               recordings={p: len(set(labels)) for p, labels in clusters.items()}, counts=counts,
               error_tolerance=EPS, errors=errors, metrics=metrics, models_called=0, training_steps=0)
    base.write(RUN / "results.json", out)
    print(metrics["official"]["platform"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
