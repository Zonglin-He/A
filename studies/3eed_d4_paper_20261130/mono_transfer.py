"""Apply the registered D4 to the archived KITTI-paired Mono3DRefer Test panel."""
import argparse
from pathlib import Path
import sys

import numpy as np

from core_ablation import RUN, base
from run_qwen_3eed import D4_REGISTRATION, input_frames, registered_predictor

HERE = Path(__file__).resolve().parent
ORIGINAL = RUN.parent / "2d-pose-finalization-20261128"
sys.path.insert(0, str(HERE.parent / "3eed_2d_pose_finalization_20261128"))
from run_mono import block_annotations, labels_for_panel


def predict():
    sys.addaudithook(base.blind)
    sys.addaudithook(block_annotations)
    base.source_paths(base.WORK / "assets/upstream-3eed")
    infer = registered_predictor(base.read(D4_REGISTRATION))
    assert not hasattr(infer, "prepare_auxiliary")
    manifest = ORIGINAL / "mono-inputs.json"
    inputs = base.read(ORIGINAL / "mono-input-seal.json")
    assert inputs["manifest"] == base.digest(manifest) and not inputs["target_labels_read"]
    sensors = ORIGINAL / "mono-sensor-hashes.json"
    assert inputs["sensor_bank"] == base.digest(sensors)
    assert all(base.digest(Path(f)) == h for f, h in base.read(sensors).items())
    archived = ORIGINAL / "mono-raw-predictions-private.json"
    earlier = base.read(ORIGINAL / "mono-prediction-seal.json")
    model = base.read(D4_REGISTRATION)["model"]["revision"]
    assert earlier["payload"] == base.digest(archived) and earlier["model_revision"] == model
    frames = input_frames(manifest)
    answers = base.read(archived)["predictions"]
    assert list(frames) == [r["uid"] for r in answers]
    rows = []
    for record in answers:
        uid = record["uid"]
        prediction = infer(frames[uid], record["replies"])
        rows.append(dict(uid=uid, D4=prediction["box"], frozen_qwen=record["outputs"]["native"]))
    path = RUN / "mono-predictions.json"
    base.write(path, rows)
    base.write(RUN / "mono-seal.json", dict(payload=base.digest(path), manifest=base.digest(manifest),
              source_replies=earlier["payload"], registration=base.digest(D4_REGISTRATION),
              code=base.digest(Path(__file__)), n=len(rows), labels_read=False,
              model_calls=0, previous_project_exposure=True))
    print("Sealed Mono3DRefer", len(rows), flush=True)


def score():
    from score_table import summary
    from metrics import box_geometry, oriented_iou

    base.source_paths(base.WORK / "assets/upstream-3eed")
    path = RUN / "mono-predictions.json"
    seal = base.read(RUN / "mono-seal.json")
    assert not seal["labels_read"] and seal["payload"] == base.digest(path)
    assert seal["registration"] == base.digest(D4_REGISTRATION) and seal["code"] == base.digest(Path(__file__))
    rows = base.read(path)
    group = ORIGINAL / "mono-strict-roster-private.json"
    strict_proof = base.read(ORIGINAL / "mono-strict-roster-seal.json")
    assert strict_proof["file"] == base.digest(group)
    subset = set(base.read(group))
    assert len(subset) == strict_proof["n"] and subset < {r["uid"] for r in rows}
    labels, archive = labels_for_panel(base.read(ORIGINAL / "mono-input-seal.json"))
    assert labels.keys() == {r["uid"] for r in rows}
    results = {}
    for name, ids in (("paired_panel", labels.keys()), ("recording_filtered_subset", subset)):
        values = {a: [] for a in ("D4", "frozen_qwen")}
        for r in rows:
            if r["uid"] not in ids:
                continue
            truth = box_geometry(labels[r["uid"]]["box"])
            for arm in values:
                values[arm].append(0. if r[arm] is None else oriented_iou(truth, box_geometry(r[arm])))
        results[name] = dict(queries=len(ids), recordings=len({labels[k]["recording"] for k in ids}),
                             scores={a: summary(np.array(v)) for a, v in values.items()})
    base.write(RUN / "mono-results.json", dict(results=results, official_kitti_labels=archive, prediction_seal=seal,
              protocol="Mono3DRefer Test paired with KITTI Object Velodyne; one cached expression per image; oriented 3D IoU",
              independent_of_project_development=False))
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    {"predict": predict, "score": score}[parser.parse_args().phase]()
