"""Audit archived face anchors and isolate the P1 KITTI orientation × support interaction."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from p1_predict import HERE, design, fit_p1, prepare, six
from mechanism_inputs import init_worker
from panels import install_scoring_geometry, read_inputs, targets
from run_p_diagnosis import BASE, RUN as P_ARCHIVE, oracle_boxes
from verify_p1 import ARCHIVE

OUT = BASE.WORK / "runs/3eed-p1-paper-candidate-20261130"
POSE_ARMS = ("P1", "P1 old support", "P1 Lite-B yaw", "P1 old support and Lite-B yaw")
FACE_NAMES = {0: "x−", 1: "x+", 2: "y−", 3: "y+", 5: "z+"}


def rows(panel, root):
    receipt = BASE.read(root / "seal.json")
    entry = receipt["panels"][panel]
    if isinstance(entry, dict):
        entry = entry["payload"]
    file = root / f"{panel}.predictions.json"
    assert not receipt["labels_read"] and BASE.digest(file) == entry
    return BASE.read(file)


def variants(task):
    item, p, p1_record = task
    assert item["uid"] == p["uid"] == p1_record["uid"]
    p1 = p1_record["boxes"]["1.0"]["no top"]
    lite = p["boxes"]["Lite-B"]
    boxes = dict.fromkeys(POSE_ARMS, p1)
    available = False
    if p["supported"] and p1 is not None and lite is not None:
        frame = item["frame"]
        scene, span, world, ids, plane = prepare(frame, item["answers"])
        assert len(ids)
        evidence = six.lite.UngroundedEvidence(frame, None)
        evidence.raw = scene.evidence.raw
        windows = six.lite.legacy.depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
        old_ids = windows[0].associated if windows else None
        for side, yaw, old in ((POSE_ARMS[0], p1[6], False), (POSE_ARMS[1], p1[6], True),
                               (POSE_ARMS[2], lite[6], False), (POSE_ARMS[3], lite[6], True)):
            support = old_ids if old else ids
            if support is None:
                continue
            problem, weights, rays, _ = design(scene, world, support, plane, yaw)
            solution = fit_p1(scene, problem, weights, rays, scene.prior, None)
            if solution is not None:
                boxes[side] = solution
        assert boxes["P1"] == p1
        available = old_ids is not None
    boxes["Lite-B"] = lite
    return dict(uid=item["uid"], boxes=boxes, matched_support=available)


def plan():
    return dict(source={k: BASE.digest(HERE / k) for k in ("diagnose_p1.py", "p1_predict.py")},
                data={k: BASE.digest(p / "seal.json") for k, p in (("P", P_ARCHIVE), ("P1", ARCHIVE))},
                annotations_read=False, train_steps=0, extra_qwen_calls=0)


def build():
    sys.addaudithook(BASE.blind)
    inputs, _ = read_inputs()
    jobs = zip(inputs["kitti"], rows("kitti", P_ARCHIVE), rows("kitti", ARCHIVE), strict=True)
    with ProcessPoolExecutor(7, initializer=init_worker) as pool:
        values = list(pool.map(variants, jobs, chunksize=6))
    OUT.mkdir(parents=True, exist_ok=True)
    BASE.write(OUT / "kitti-poses.json", values)
    BASE.write(OUT / "seal.json", dict(plan=plan(), predictions=BASE.digest(OUT / "kitti-poses.json")))


def aggregate_faces(errors):
    result = {}
    for j, values in errors.items():
        a = np.asarray(values)
        result[FACE_NAMES[j]] = dict(n=len(a), signed_interior_median_m=float(np.median(a)),
                                    inward_over_5cm_fraction=float((a > .05).mean()))
    return result


def scores(rows):
    vals = {name: np.asarray([x["iou"][name] for x in rows]) for name in rows[0]["iou"]}
    base = vals["P1"]
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[row["recording"]].append(i)
    blocks = list(buckets.values())
    draws = np.random.default_rng(20261130).integers(len(blocks), size=(5000, len(blocks)))
    sizes = np.array([len(v) for v in blocks])

    def paired(delta):
        grouped = np.asarray([delta[v].sum() for v in blocks])
        boot = grouped[draws].sum(1) / sizes[draws].sum(1)
        return dict(pp=100 * float(delta.mean()), ci95=(100 * np.quantile(boot, [.025, .975])).tolist())

    measurements = {name: dict(miou=100 * float(v.mean()), acc50=100 * float((v > .50).mean()),
                               versus_p1=paired(v - base)) for name, v in vals.items()}
    interaction = (vals[POSE_ARMS[3]] - vals[POSE_ARMS[2]]) - (vals[POSE_ARMS[1]] - base)
    return dict(n=len(rows), recordings=len(blocks), metrics=measurements,
                yaw_support_interaction=paired(interaction))


def score():
    receipt = BASE.read(OUT / "seal.json")
    assert receipt["plan"] == plan() and receipt["predictions"] == BASE.digest(OUT / "kitti-poses.json")
    install_scoring_geometry()
    sys.path.insert(0, str(HERE.parent / "3eed_qwen_cray_identifiability_audit_20261121"))
    from metrics import box_geometry, oriented_iou
    from trace_pairs import box_axes

    inputs, _ = read_inputs()
    altered = BASE.read(OUT / "kitti-poses.json")
    kitti_values = []
    anchoring = {}
    pooled = defaultdict(list)
    for panel, units in inputs.items():
        labels = targets(panel, units)
        errors = defaultdict(list)
        for i, (p, p1) in enumerate(zip(rows(panel, P_ARCHIVE), rows(panel, ARCHIVE), strict=True)):
            assert p["uid"] == p1["uid"]
            label = labels[p["uid"]]
            truth = box_geometry(label["box"][:7])
            p1_box = p1["boxes"]["1.0"]["no top"]
            if p["supported"]:
                axes = box_axes(p1_box[6])
                projected = truth[3] @ axes
                bounds = np.column_stack((projected.min(0), projected.max(0)))
                difference = (np.asarray(p["point_span"]) - bounds).ravel() * np.tile([1., -1.], 3)
                for face in p["rows"]:
                    if face in FACE_NAMES:
                        errors[face].append(float(difference[face]))
            if panel != "kitti":
                continue
            alt = altered[i]
            assert p["uid"] == alt["uid"]
            outer = dict(alt["boxes"])
            center_axes = ("GT center x", "GT center y", "GT center z", "GT center", "GT projected size",
                           "GT center and projected size")
            if p1_box is not None:
                axes = box_axes(p1_box[6])
                projected = truth[3] @ axes
                bounds = np.column_stack((projected.min(0), projected.max(0)))
                oracle, _ = oracle_boxes(p1_box, bounds, axes)
                outer.update({k: oracle[k] for k in center_axes})
            else:
                outer.update(dict.fromkeys(center_axes))
            values = {k: oriented_iou(truth, box_geometry(v)) if v is not None else 0. for k, v in outer.items()}
            kitti_values.append(dict(iou=values, recording=label["recording"], matched=alt["matched_support"]))
        anchoring[panel] = aggregate_faces(errors)
        if panel in ("waymo", "drone", "quad"):
            for face, values in errors.items():
                pooled[face].extend(values)
    anchoring["3EED"] = aggregate_faces(pooled)
    for row, saved in zip(kitti_values, BASE.read(ARCHIVE / "kitti.scored.json"), strict=True):
        assert row["iou"]["P1"] == saved["oriented"]["no top@1.0"]
        assert row["iou"]["Lite-B"] == saved["oriented"]["Lite-B@1.0"]
    BASE.write(HERE / "mechanism-results.json", dict(
        seal_sha256=BASE.digest(OUT / "seal.json"), kitti=scores(kitti_values),
        kitti_both_support=scores([r for r in kitti_values if r["matched"]]),
        face_anchors=anchoring, note="GT substitution and replay only. All panels previously exposed."))
    print("Verified KITTI geometry contrasts and archived face anchors.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    {"build": build, "score": score}[cli.parse_args().stage]()
