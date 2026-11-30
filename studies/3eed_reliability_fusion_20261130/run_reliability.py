"""Seal reliability-weighted predictions, then evaluate on paired frozen input panels."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fusion import CONTROLS, FACTOR_KEYS, HERE, MIN_WEIGHT, readout, six
from panels import PLATFORMS, RUN as EVIDENCE, install_scoring_geometry, read_inputs, targets
from reconstruct import arm
from mechanism_inputs import init_worker, one_iou

base = six.base
RUN = base.WORK / "runs/3eed-reliability-fusion-20261130"
QP = base.WORK / "runs/3eed-six-face-qp-20261130"
PREVIOUS = HERE.parent / "3eed_six_face_qp_20261130" / "results.json"
METHODS = ("Lite-B", "Fixed QP", "Adaptive QP")
CONTROLS = (*CONTROLS, "fixed-yaw")
ARMS = tuple(arm(m, f) for m in METHODS for f in six.FACTORS) + CONTROLS


def archive():
    result = base.read(PREVIOUS)
    assert result["seal"] == base.digest(QP / "predictions.seal.json")
    seal = base.read(QP / "predictions.seal.json")
    assert seal["plan"] == base.digest(QP / "plan.json")
    assert result["protocol"]["code"]["six_face.py"] == base.digest(PREVIOUS.with_name("six_face.py"))
    for key, report in seal["panels"].items():
        assert not report["labels_read"] and report["payload"] == base.digest(QP / f"{key}.predictions.json")
    return seal


def plan():
    return dict(code={n: base.digest(HERE / n) for n in ("fusion.py", Path(__file__).name)},
                qp_seal=base.digest(QP / "predictions.seal.json"), qp_results=base.digest(PREVIOUS),
                factors=list(six.FACTORS), minimum_weight=MIN_WEIGHT, training_steps=0, new_model_calls=0,
                controls=list(CONTROLS), cues_evaluated_on="frozen nominal QP yaw")


def predict_row(pair):
    item, before = pair
    assert item["uid"] == before["uid"]
    box = before["boxes"]["1.0"]
    yaw = None if box is None or not before["support"] else box[6]
    result = readout(item["frame"], item["answers"], controls=True, fixed_yaw=yaw, audit=True)
    assert (result["support"], result["support_digest"]) == (before["support"], before["support_digest"])
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], **result)


def build(workers):
    import sys

    sys.addaudithook(base.blind)
    before = archive()
    inputs, _ = read_inputs()
    RUN.mkdir(parents=True, exist_ok=True)
    base.write(RUN / "plan.json", plan())
    receipts = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, cases in inputs.items():
            previous = base.read(QP / f"{p}.predictions.json")
            assert len(cases) == before["panels"][p]["n"]
            rows = list(pool.map(predict_row, zip(cases, previous, strict=True), chunksize=8))
            path = RUN / f"{p}.predictions.json"
            base.write(path, rows)
            receipts[p] = dict(n=len(rows), payload=base.digest(path), matched_support=len(rows))
            print(p, len(rows), "sealed with exactly matched LiDAR supports", flush=True)
    base.write(RUN / "predictions.seal.json", dict(plan=base.digest(RUN / "plan.json"), panels=receipts,
                                                 labels_read=False))


def measure_cues(cues, gt_corners):
    from trace_pairs import box_axes

    axes = box_axes(cues["yaw"])
    projected = gt_corners @ axes
    extent = np.ptp(projected, axis=0)
    limits = np.stack((projected.min(axis=0), projected.max(axis=0)), axis=1).ravel()
    face_ids = cues["face_ids"]
    face_error = np.abs(np.asarray(cues["face_target"]) - limits[face_ids])
    prior_error = np.abs(np.log(np.asarray(cues["prior"]) / extent))
    groups = {"LiDAR faces": list(zip(face_ids, cues["face_weight"], face_error.tolist(), strict=True)),
              "Qwen sizes": list(zip(range(3), cues["prior_weight"], prior_error.tolist(), strict=True))}
    if cues["image_ids"] and not cues["camera_distorted"]:
        matrix = np.asarray(cues["camera"])
        pixels = gt_corners @ matrix[:, :3].T + matrix[:, 3]
        if (pixels[:, 2] > six.NEAR_DEPTH).all():
            uv = pixels[:, :2] / pixels[:, 2:3]
            rect = np.clip(np.r_[uv.min(0), uv.max(0)], 0, np.tile(cues["size"], 2))
            if (rect[2:] - rect[:2] > 2).all():
                indices = cues["image_ids"]
                relative_error = np.abs(rect - cues["roi"]) / np.tile(rect[2:] - rect[:2], 2)
                groups["RGB edges"] = list(zip(indices, cues["image_weight"], relative_error[indices].tolist(),
                                               strict=True))
    return groups


def score_row(job):
    from metrics import box_geometry, oriented_iou

    p, new, old, frozen, previous, target = job
    assert new["uid"] == old["uid"] == frozen["uid"] == previous["uid"]
    boxes = {}
    for f in six.FACTORS:
        boxes.update({arm("Lite-B", f): frozen["boxes"][arm("Lite-B", f)],
                      arm("Fixed QP", f): old["boxes"][str(f)], arm("Adaptive QP", f): new["boxes"][str(f)]})
    boxes.update({k: new["boxes"][k] for k in CONTROLS if k != "fixed-yaw"})
    boxes["fixed-yaw"] = new["fixed_yaw"]
    gt = target["box"]
    true = box_geometry(gt[:7])
    if p in PLATFORMS:
        metrics = one_iou((p, dict(boxes=boxes, suffix=new["suffix"]), gt))
    else:
        metrics = {"oriented": {k: 0. if b is None else oriented_iou(true, box_geometry(b))
                                 for k, b in boxes.items()}}
    for kind, score in metrics.items():
        for f in six.FACTORS:
            assert score[arm("Fixed QP", f)] == previous[kind][arm("Six-face QP", f)]
            assert score[arm("Lite-B", f)] == previous[kind][arm("Lite-B", f)]
    errors = measure_cues(new["cues"], true[3]) if new["cues"] else {}
    baseline, treatment = boxes["Fixed QP@1"], boxes["Adaptive QP@1"]
    changed = baseline is not None and treatment is not None and abs(np.sin(baseline[6] - treatment[6])) > 1e-8
    center = {k: float(np.linalg.norm(np.asarray(v[:3]) - true[0])) for k, v in boxes.items() if v is not None}
    return dict(uid=new["uid"], platform=p, recording=target["recording"], evidence=errors,
                yaw_changed=bool(changed), supported=bool(new["support"]), solved=new["solved"],
                center=center, **metrics)


def aggregate(rows, kind):
    scores = np.asarray([[r[kind][a] for a in ARMS] for r in rows])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["platform"], r["recording"]].append(i)
    recordings = list(groups.values())
    counts = np.asarray([len(g) for g in recordings])
    samples = np.random.default_rng(20261130).integers(len(recordings), size=(5000, len(recordings)))
    result = {k: dict(miou=100 * float(v.mean()), acc25=100 * float((v > .25).mean()),
                      acc50=100 * float((v > .5).mean()),
                      median_center_error_m=float(np.median([r["center"][k] for r in rows if k in r["center"]])))
              for k, v in zip(ARMS, scores.T, strict=True)}

    def paired(delta):
        totals = np.asarray([delta[g].sum() for g in recordings])
        boot = totals[samples].sum(axis=1) / counts[samples].sum(axis=1)
        return dict(pp=100 * float(delta.mean()), ci95=(100 * np.quantile(boot, [.025, .975])).tolist())

    result["pairs"] = {}
    for f in six.FACTORS:
        a = scores[:, ARMS.index(arm("Adaptive QP", f))]
        for ref in ("Fixed QP", "Lite-B"):
            b = scores[:, ARMS.index(arm(ref, f))]
            report = result["pairs"][arm(ref, f)] = dict(miou=paired(a - b))
            if f == 1.:
                report["acc50"] = paired((a > .50).astype(float) - (b > .50))
    return result


def summarize_cues(rows):
    strata = defaultdict(list)
    for r in rows:
        for group, evidence in r["evidence"].items():
            for side, weight, error in evidence:
                strata[group, r["platform"], side].append((weight, error))
    groups = defaultdict(list)
    for (kind, platform, side), values in strata.items():
        if len(values) < 20:
            continue
        w, error = np.asarray(values).T
        bottom, top = np.quantile(w, [.25, .75])
        if bottom == top:
            continue
        groups[kind].append(dict(platform=platform, face=side, n=len(w), median_weight=float(np.median(w)),
            low_count=int((w <= bottom).sum()), high_count=int((w >= top).sum()),
            low_weight_error=float(np.median(error[w <= bottom])),
            high_weight_error=float(np.median(error[w >= top]))))
    return {kind: dict(groups=values,
                       low_weight_error=float(np.mean([g["low_weight_error"] for g in values])),
                       high_weight_error=float(np.mean([g["high_weight_error"] for g in values])))
            for kind, values in groups.items()}


def describe(rows):
    result = dict(n=len(rows), supported=sum(r["supported"] for r in rows),
                  all_solved=sum(r["solved"] == 6 for r in rows),
                  yaw_changed=sum(r["yaw_changed"] for r in rows), cues=summarize_cues(rows))
    for metric in ("official", "oriented"):
        if metric in rows[0]:
            result[metric] = aggregate(rows, metric)
    return result


def score(workers):
    archive()
    inputs, _ = read_inputs()
    assert base.read(RUN / "plan.json") == plan()
    seal = base.read(RUN / "predictions.seal.json")
    assert not seal["labels_read"] and seal["plan"] == base.digest(RUN / "plan.json")
    for p, cases in inputs.items():
        r = seal["panels"][p]
        assert r["n"] == r["matched_support"] == len(cases)
        assert r["payload"] == base.digest(RUN / f"{p}.predictions.json")
    install_scoring_geometry()
    data = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in inputs.items():
            new = base.read(RUN / f"{p}.predictions.json")
            prev = base.read(QP / f"{p}.predictions.json")
            prev_scores = base.read(QP / f"{p}.scored.json")
            file = EVIDENCE / f"{p}.json"
            assert base.read(EVIDENCE / f"{p}.seal.json")["predictions"] == base.digest(file)
            frozen = base.read(file)
            labels = targets(p, items)
            jobs = ((p, a, b, c, d, labels[a["uid"]]) for a, b, c, d in zip(
                    new, prev, frozen, prev_scores, strict=True))
            rows = list(pool.map(score_row, jobs, chunksize=16))
            data[p] = rows
            base.write(RUN / f"{p}.scored.json", rows)
            print(p, len(rows), "scored", flush=True)
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"] + data["mono-train"]
    metrics = {p: describe(rows) for p, rows in data.items()}
    macro = {a: float(np.mean([metrics[p]["oriented"][a]["miou"] for p in ("3EED", "Mono3DRefer", "kitti")]))
             for a in ARMS}
    base.write(HERE / "results.json", dict(protocol=plan(), seal=base.digest(RUN / "predictions.seal.json"),
                                         panels=metrics, panel_equal_oriented_miou=macro))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
