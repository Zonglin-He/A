"""Seal predictions before paired scoring of the six-face reconstruction study."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from six_face import FACTORS, HERE, PRIOR_REL, WIDTH, base, predict_set
from panels import PLATFORMS, REG, RUN as PREVIOUS, install_scoring_geometry, read_inputs, targets
from reconstruct import arm
from run_geometry import protocol as previous_protocol
from mechanism_inputs import init_worker, one_iou

RUN = base.WORK / "runs/3eed-six-face-qp-20261130"
BASELINE = HERE.parent / "3eed_evidence_centric_20261130" / "reconstruction-results.json"
PANELS = ("3EED", "Mono3DRefer", "kitti")
METHODS = ("Lite-B", "Evidence", "Six-face QP")
CONTROL = "QP on Lite-B support"
ARMS = tuple(arm(m, f) for m in METHODS for f in FACTORS) + (CONTROL,)


def plan(pins):
    old = base.read(BASELINE)
    assert old["protocol"] == previous_protocol(pins)
    assert old["protocol"]["registration"] == base.digest(REG)
    return dict(code={n: base.digest(HERE / n) for n in ("six_face.py", "evaluate.py")},
                reference_results=base.digest(BASELINE), reference_receipts=old["receipts"],
                factors=list(FACTORS), new_model_calls=0, training_steps=0, bootstrap_draws=5000,
                score_definition="standardized asymmetric residual mean + capped 0.50 m ray-error mean",
                nominal_high_axis="marginal observation precision >= nominal size-prior precision")


def predict_row(item):
    data = predict_set(item["frame"], item["answers"], legacy_control=True)
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], **data)


def build(workers):
    sys.addaudithook(base.blind)
    manifests, pins = read_inputs()
    config = plan(pins)
    RUN.mkdir(parents=True, exist_ok=True)
    base.write(RUN / "plan.json", config)
    receipts = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for name, cases in manifests.items():
            rows = list(pool.map(predict_row, cases, chunksize=8))
            out = RUN / f"{name}.predictions.json"
            base.write(out, rows)
            receipt = dict(n=len(rows), payload=base.digest(out), labels_read=False)
            receipts[name] = receipt
            print(name, len(rows), "predictions sealed", flush=True)
    base.write(RUN / "predictions.seal.json", dict(plan=base.digest(RUN / "plan.json"), panels=receipts))


def score_row(job):
    from metrics import box_geometry, oriented_iou

    name, row, old, old_score, target = job
    gt = target["box"]
    true = box_geometry(gt[:7])
    boxes = {arm(m, f): old["boxes"][arm(m, f)] for m in METHODS[:2] for f in FACTORS}
    boxes.update({arm("Six-face QP", f): row["boxes"][str(f)] for f in FACTORS})
    boxes[CONTROL] = row["legacy_box"]
    if name in PLATFORMS:
        measures = one_iou((name, dict(boxes=boxes, suffix=row["suffix"]), gt))
    else:
        measures = {"oriented": {
            k: 0. if box is None else oriented_iou(true, box_geometry(box))
            for k, box in boxes.items()
        }}
    for metric, values in measures.items():
        for m in METHODS[:2]:
            for f in FACTORS:
                a = arm(m, f)
                assert values[a] == old_score[metric][a], (name, row["uid"], a)
    spec = row["spectral"]
    axial_abs = axial_response = high = null = rank = fixed_stable = None
    if spec and all(b is not None for b in spec["boxes"].values()):
        narrow = np.asarray(spec["precision"])
        high = (narrow >= 1 / (PRIOR_REL * np.asarray(spec["prior"])) ** 2).tolist()
        null = (narrow == 0).tolist()
        rank = spec["rank"]
        fixed_stable = spec["reweight_stable"]
        nominal = np.asarray(spec["boxes"]["1.0"])
        projection = true[3] @ box_geometry(nominal)[2]
        truth_dims = np.ptp(projection, axis=0)
        pred_dims = np.asarray([spec["boxes"][str(f)][3:6] for f in FACTORS])
        axial_abs = (100 * np.abs(np.log(pred_dims / truth_dims))).tolist()
        axial_response = (100 * np.abs(np.log(pred_dims / nominal[3:6]))).tolist()
    center_error = {a: None if b is None else float(np.linalg.norm(np.asarray(b[:3]) - true[0]))
                    for a, b in boxes.items()}
    return dict(row, recording=target["recording"], category=target["category"], high=high, null=null,
                rank=rank, fixed_stable=fixed_stable, axial_absolute_error=axial_abs,
                axial_response=axial_response, center_error=center_error, **measures)


def evaluate_metrics(rows, kind):
    values = np.asarray([[r[kind][a] for a in ARMS] for r in rows])
    groups = defaultdict(list)
    for j, row in enumerate(rows):
        groups[row["recording"]].append(j)
    blocks = list(groups.values())
    bootstrap = np.random.default_rng(20261130).integers(len(blocks), size=(5000, len(blocks)))
    counts = np.asarray([len(b) for b in blocks])
    out = {}
    for i, a in enumerate(ARMS):
        v = values[:, i]
        out[a] = dict(miou=100 * float(v.mean()), acc25=100 * float((v > .25).mean()),
                      acc50=100 * float((v > .50).mean()),
                      recording_macro_miou=100 * float(np.mean([v[b].mean() for b in blocks])))

    def paired(difference):
        totals = np.asarray([difference[b].sum() for b in blocks])
        dist = totals[bootstrap].sum(axis=1) / counts[bootstrap].sum(axis=1)
        return dict(pp=100 * float(difference.mean()), ci95=(100 * np.quantile(dist, [.025, .975])).tolist())

    def column(m, f):
        return values[:, ARMS.index(arm(m, f))]

    out["paired_vs_lite"] = {}
    out["penalty_reduction_vs_lite"] = {}
    for f in FACTORS:
        diff = column("Six-face QP", f) - column("Lite-B", f)
        out["paired_vs_lite"][str(f)] = paired(diff)
        if f != 1.:
            out["penalty_reduction_vs_lite"][str(f)] = paired(
                diff - (column("Six-face QP", 1.) - column("Lite-B", 1.)),
            )
    out["legacy_control_diff"] = paired(values[:, -1] - column("Lite-B", 1.))
    out["new_minus_legacy_binding"] = paired(column("Six-face QP", 1.) - values[:, -1])
    return out


def describe(rows):
    summary = dict(n=len(rows), recordings=len({r["recording"] for r in rows}))
    for kind in ("official", "oriented"):
        if all(kind in r for r in rows):
            summary[kind] = evaluate_metrics(rows, kind)
    qps = sum(r["qps"] for r in rows)
    summary["numerics"] = dict(support=sum(bool(r["support"]) for r in rows),
                               old_support=sum(bool(r["legacy_support"]) for r in rows),
                               ground=sum(r["ground"] for r in rows), qps=qps,
                               mean_qp_ms=1000 * sum(r["solver_seconds"] for r in rows) / max(1, qps),
                               rejections=dict(sum((Counter(r["rejections"]) for r in rows), Counter())),
                               rank_histogram=dict(Counter(r["rank"] for r in rows if r["rank"] is not None)),
                               complete_nominal_yaw_sweeps=sum(r["high"] is not None for r in rows),
                               stable_sign_patterns=sum(r["fixed_stable"] is True for r in rows),
                               ray_loss_mean={str(f): float(np.mean(v)) for f in FACTORS
                                              if (v := [r["ray_loss"][str(f)] for r in rows
                                                        if str(f) in r["ray_loss"]])},
                               solved_by_factor={str(f): sum(str(f) in r["ray_loss"] for r in rows) for f in FACTORS},
                               center_error_m={a: float(np.median(v)) for a in ARMS
                                               if (v := [r["center_error"][a] for r in rows
                                                         if r["center_error"][a] is not None])})
    spectral = [r for r in rows if r["high"] is not None]
    if spectral:
        high = np.asarray([r["high"] for r in spectral])
        null = np.asarray([r["null"] for r in spectral])
        axial = np.asarray([r["axial_absolute_error"] for r in spectral])
        response = np.asarray([r["axial_response"] for r in spectral])
        summary["spectral"] = {}
        for label, mask in (("high", high), ("weak_or_null", ~high), ("null", null)):
            if mask.any():
                summary["spectral"][label] = dict(
                    axes=int(mask.sum()), axes_xyz=mask.sum(axis=0).tolist(),
                    median_abs_log_error_pct=[float(np.median(axial[:, i][mask])) for i in range(3)],
                    mean_abs_log_response_pct=[float(np.mean(response[:, i][mask])) for i in range(3)],
                )
    return summary


def score(workers):
    groups, pins = read_inputs()
    current = plan(pins)
    plan_path = RUN / "plan.json"
    assert base.read(plan_path) == current
    seal = base.read(RUN / "predictions.seal.json")
    assert seal["plan"] == base.digest(plan_path) and seal["panels"].keys() == groups.keys()
    bank = {}
    for name, cases in groups.items():
        path = RUN / f"{name}.predictions.json"
        receipt = seal["panels"][name]
        assert receipt["n"] == len(cases) and not receipt["labels_read"] and base.digest(path) == receipt["payload"]
        bank[name] = base.read(path)
    install_scoring_geometry()
    data = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for name, cases in groups.items():
            stamp = PREVIOUS / f"{name}.seal.json"
            assert base.digest(stamp) == current["reference_receipts"][name]
            baseline = PREVIOUS / f"{name}.json"
            assert base.digest(baseline) == base.read(stamp)["predictions"]
            old, evaluated = base.read(baseline), base.read(PREVIOUS / f"{name}.scored.json")
            assert all(a["uid"] == b["uid"] == c["uid"] == d["uid"]
                       for a, b, c, d in zip(cases, bank[name], old, evaluated, strict=True))
            truth = targets(name, cases)
            jobs = ((name, a, b, c, truth[a["uid"]]) for a, b, c in zip(bank[name], old, evaluated, strict=True))
            data[name] = list(pool.map(score_row, jobs, chunksize=16))
            base.write(RUN / f"{name}.scored.json", data[name])
            print(name, len(data[name]), "paired queries scored", flush=True)
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"] + data["mono-train"]
    panels = {p: describe(rows) for p, rows in data.items()}
    aggregate = {a: float(np.mean([panels[p]["oriented"][a]["miou"] for p in PANELS])) for a in ARMS}
    base.write(HERE / "results.json", dict(protocol=current, seal=base.digest(RUN / "predictions.seal.json"),
                                          panels=panels, panel_equal_oriented_miou=aggregate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
