"""Sealed geometry interventions and orientation-fixed oracle decomposition."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from p_reconstruction import BACKEND_ARMS, HERE, TERM_ARMS, examine, six
from panels import PLATFORMS, RUN as EVIDENCE, install_scoring_geometry, read_inputs, targets
from run_reliability import QP, archive
from mechanism_inputs import init_worker, one_iou

BASE = six.base
RUN = BASE.WORK / "runs/3eed-p-geometry-diagnosis-20261130"
PREVIOUS = BASE.WORK / "runs/3eed-ray-checked-reconstruction-20261130"
PRIOR_REPORT = HERE.parent / "3eed_ray_checked_reconstruction_20261130" / "results.json"
AXES = ("x", "y", "z")
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
ORACLES = ("GT center", "GT projected size", "GT center and projected size",
           *(f"GT center {x}" for x in AXES), *(f"GT size {x}" for x in AXES), *(f"GT face {x}" for x in FACES))
METHODS = ("Lite-B", "P", "QP", *BACKEND_ARMS, *TERM_ARMS)


def manifest():
    archive()
    older = BASE.read(PRIOR_REPORT)
    old_seal = PREVIOUS / "predictions.seal.json"
    assert older["seal"] == BASE.digest(old_seal)
    for p, receipt in BASE.read(old_seal)["panels"].items():
        assert receipt["payload"] == BASE.digest(PREVIOUS / f"{p}.predictions.json")
    return dict(code={s: BASE.digest(HERE / s) for s in ("p_reconstruction.py", "run_p_diagnosis.py")},
                six_face_seal=BASE.digest(QP / "predictions.seal.json"), p_seal=BASE.digest(old_seal),
                solver_terms=list(TERM_ARMS), oracle_substitutions=list(ORACLES),
                prior_factor=1., new_model_calls=0, training_steps=0)


def build(workers):
    sys.addaudithook(BASE.blind)
    groups, _ = read_inputs()
    RUN.mkdir(parents=True, exist_ok=True)
    BASE.write(RUN / "plan.json", manifest())
    reports = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in groups.items():
            frozen_file = EVIDENCE / f"{p}.json"
            assert BASE.read(EVIDENCE / f"{p}.seal.json")["predictions"] == BASE.digest(frozen_file)
            q = BASE.read(QP / f"{p}.predictions.json")
            previous = BASE.read(PREVIOUS / f"{p}.predictions.json")
            args = zip(items, q, previous, BASE.read(frozen_file), strict=True)
            rows = list(pool.map(examine, args, chunksize=12))
            path = RUN / f"{p}.predictions.json"
            BASE.write(path, rows)
            reports[p] = dict(n=len(rows), payload=BASE.digest(path))
            print(p, len(rows), "same-support geometry sealed", flush=True)
    BASE.write(RUN / "seal.json", dict(protocol=BASE.digest(RUN / "plan.json"), panels=reports, labels_read=False))


def bounds_of(box, axes):
    mid = np.asarray(box[:3]) @ axes
    half = np.asarray(box[3:6]) / 2.
    return np.column_stack((mid - half, mid + half))


def from_bounds(bounds, axes, yaw):
    return np.r_[axes @ bounds.mean(axis=1), np.diff(bounds, axis=1)[:, 0], yaw].tolist()


def oracle_boxes(pred, true, axes):
    yaw = pred[6]
    source = bounds_of(pred, axes)
    mid = source.mean(axis=1)
    gt_mid = true.mean(axis=1)
    scale = np.diff(true, axis=1)
    box = dict.fromkeys(ORACLES, pred)
    box["GT center"] = from_bounds(source + (gt_mid - mid)[:, None], axes, yaw)
    box["GT projected size"] = from_bounds(mid[:, None] + scale * [-.5, .5], axes, yaw)
    box["GT center and projected size"] = from_bounds(true, axes, yaw)
    for i, axis in enumerate(AXES):
        centered, rescaled = source.copy(), source.copy()
        centered[i] += gt_mid[i] - mid[i]
        rescaled[i] = mid[i] + scale[i] * np.array([-.5, .5])
        box[f"GT center {axis}"] = from_bounds(centered, axes, yaw)
        box[f"GT size {axis}"] = from_bounds(rescaled, axes, yaw)
    skipped = []
    for i, jaw in enumerate(FACES):
        faces = source.copy()
        faces.flat[i] = true.flat[i]
        if np.diff(faces, axis=1).min() <= 1e-5:
            skipped.append(jaw)
        else:
            box[f"GT face {jaw}"] = from_bounds(faces, axes, yaw)
    return box, skipped


def score_query(args):
    from metrics import box_geometry, oriented_iou
    from trace_pairs import box_axes

    p, row, previous, label = args
    assert row["uid"] == previous["uid"]
    gt = label["box"]
    truth = box_geometry(gt[:7])
    boxes = row["boxes"]
    e = {}
    bad_faces = []
    limit = None
    if row["supported"]:
        y = boxes["P"][6]
        axes = box_axes(y)
        projection = truth[3] @ axes
        interval = np.column_stack((projection.min(axis=0), projection.max(axis=0)))
        oracle, bad_faces = oracle_boxes(boxes["P"], interval, axes)
        boxes.update(oracle)
        for name in ("P", "same-support Lite-B", *TERM_ARMS):
            b = bounds_of(boxes[name], axes)
            e[name] = dict(center=(b.mean(axis=1) - interval.mean(axis=1)).tolist(),
                           width_log=np.log(np.diff(b, axis=1)[:, 0] / np.diff(interval, axis=1)[:, 0]).tolist(),
                           face=(b - interval).ravel().tolist())
        points = np.asarray(row["point_span"])
        limit = (np.c_[interval[:, 0] - points[:, 0], points[:, 1] - interval[:, 1]] > .05).ravel().tolist()
    else:
        boxes.update(dict.fromkeys(ORACLES, boxes["P"]))
    if p in PLATFORMS:
        vals = one_iou((p, dict(boxes=boxes, suffix=row["suffix"]), gt))
    else:
        vals = {"oriented": {k: 0. if b is None else oriented_iou(truth, box_geometry(b)) for k, b in boxes.items()}}
    for method, scores in vals.items():
        assert scores["P"] == previous[method]["P@1.0"] and scores["QP"] == previous[method]["Fixed@1.0"]
    return dict(uid=row["uid"], platform=p, recording=label["recording"], category=label["category"],
                supported=row["supported"], old_support=row["old_support"], eligible=row["eligible"],
                invalid_face=bad_faces, active_rows=row["rows"], envelope_outside_gt=limit, errors=e, **vals)


def stats(rows, kind):
    names = METHODS + ORACLES
    val = np.asarray([[r[kind][n] for n in names] for r in rows])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["platform"], r["recording"]].append(i)
    blocks = list(groups.values())
    count = np.asarray([len(b) for b in blocks])
    rng = np.random.default_rng(20261130)
    samples = rng.integers(len(count), size=(5000, len(count)))
    base = val[:, names.index("P")]
    out = {}
    for n, score in zip(names, val.T, strict=True):
        var = score - base
        amt = np.asarray([var[b].sum() for b in blocks])
        dist = amt[samples].sum(1) / count[samples].sum(1)
        out[n] = dict(miou=100 * float(score.mean()), acc25=100 * float((score > .25).mean()),
                      acc50=100 * float((score > .50).mean()), delta=100 * float(var.mean()),
                      ci95=(100 * np.quantile(dist, [.025, .975])).tolist())
    return out


def geometry(rows):
    e = [r for r in rows if r["supported"]]
    result = {}
    for key in e[0]["errors"]:
        fields = {}
        for group in e[0]["errors"][key]:
            v = np.asarray([r["errors"][key][group] for r in e])
            fields[group] = dict(median_signed=np.median(v, axis=0).tolist(),
                                 median_absolute=np.median(abs(v), axis=0).tolist())
            if group == "center":
                fields[group]["median_norm"] = float(np.median(np.linalg.norm(v, axis=1)))
        result[key] = fields
    return result


def summary(rows, subsets=True):
    out = dict(n=len(rows), supported=sum(r["supported"] for r in rows),
               both_support=sum(r["old_support"] for r in rows),
               recordings=len({(r["platform"], r["recording"]) for r in rows}),
               eligible={k: sum(k in r["eligible"] for r in rows) for k in TERM_ARMS},
               skipped_oracle_faces={f: sum(f in r["invalid_face"] for r in rows) for f in FACES})
    if out["supported"]:
        out["geometry"] = geometry(rows)
        out["out_of_gt_enclosure_face_counts"] = np.sum(
            [r["envelope_outside_gt"] for r in rows if r["supported"]], axis=0,
        ).tolist()
    for m in ("official", "oriented"):
        if m in rows[0]:
            out[m] = stats(rows, m)
    if subsets:
        sets = {"both_support": [r for r in rows if r["old_support"]],
                "P_loses_to_matched_lite_10pp": [r for r in rows if r["supported"] and
                    r["oriented"]["same-support Lite-B"] - r["oriented"]["P"] >= .10]}
        out["subsets"] = {k: summary(v, False) for k, v in sets.items() if v}
    return out


def score(workers):
    groups, _ = read_inputs()
    seal = BASE.read(RUN / "seal.json")
    assert not seal["labels_read"] and seal["protocol"] == BASE.digest(RUN / "plan.json")
    assert BASE.read(RUN / "plan.json") == manifest()
    all_rows = {}
    install_scoring_geometry()
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in groups.items():
            file = RUN / f"{p}.predictions.json"
            record = seal["panels"][p]
            assert record["n"] == len(items) and record["payload"] == BASE.digest(file)
            previous = BASE.read(PREVIOUS / f"{p}.scored.json")
            labels = targets(p, items)
            args = ((p, r, old, labels[r["uid"]]) for r, old in zip(BASE.read(file), previous, strict=True))
            rows = list(pool.map(score_query, args, chunksize=14))
            all_rows[p] = rows
            BASE.write(RUN / f"{p}.scored.json", rows)
            print(p, len(rows), "geometry scored", flush=True)
    all_rows["3EED"] = [r for p in PLATFORMS for r in all_rows[p]]
    all_rows["Mono3DRefer"] = all_rows["mono-test"] + all_rows["mono-train"]
    BASE.write(HERE / "results.json", dict(protocol=manifest(), seal=BASE.digest(RUN / "seal.json"),
                                          panels={p: summary(q) for p, q in all_rows.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
