#!/usr/bin/env python3
"""Run the locked single-frame 3EED readouts and score sealed predictions."""

import argparse
from collections import Counter
from functools import partial
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "studies"
FRONTEND = STUDIES / "3eed_qwen_full_ordinary_validation_20261121"
QWEN = STUDIES / "3eed_frozen_qwen_metric_grounding_20261120"
ROOF = STUDIES / "3eed_qwen_extent_height_only_20261122"
ARCHIVE = STUDIES / "3eed_single_frame_crossplatform_grounding_20261118" / "own_code"
CANDIDATE_LOCK = STUDIES / "3eed_pose_recording_exposure_audit_20261121/CANDIDATE_LOCK.json"
POINT_HELPER = "crossplatform/round7/experiment/runner_helpers.py"
WAYMO_TRANSFORM_SHA256 = "574760753be97ba86b9e8b1e6e88a69ffa25520460790acb06099ee2aaa17683"
PLATFORMS = ("waymo", "drone", "quad")
VIEWS = ("F", "FL", "FR", "SL", "SR")
HISTORIC_ARMS = ("C_ray_simple", "ray_equivalent_height_only", "ray_equivalent_extent")
ARMS = HISTORIC_ARMS  # Imported by historical study runners.
# Historical studies bind the Minimal-D registration by exact path and SHA.
REGISTRATION = ROOT / "QWEN_CURRENT_METHOD.json"
PAPER_REGISTRATION = ROOT / "QWEN_PAPER_METHOD.json"
FINAL_PAPER_REGISTRATION = ROOT / "QWEN_FINAL_METHOD.json"
TRAINING_FREE_REGISTRATION = ROOT / "QWEN_TRAINING_FREE_METHOD.json"
D4_REGISTRATION = ROOT / "QWEN_D4_METHOD.json"
PAPER_CANDIDATE_REGISTRATION = ROOT / "QWEN_PAPER_CANDIDATE.json"
S5_REGISTRATION = STUDIES / "3eed_minimal_verifier_20261128/S5_PASS_REGISTRATION.json"
LIGHT_REGISTRATION = STUDIES / "3eed_s5_simplification_20261128/EXTENT_ANCHOR8_REGISTRATION.json"
EXTENT_ATTENTION_REGISTRATION = STUDIES / "3eed_s5_simplification_20261128/EXTENT_ATTENTION1_REGISTRATION.json"
PREDICTION_REGISTRATIONS = {
    "paper": FINAL_PAPER_REGISTRATION if FINAL_PAPER_REGISTRATION.exists() else PAPER_REGISTRATION,
    "lean-a": PAPER_REGISTRATION, "extent-attention1": EXTENT_ATTENTION_REGISTRATION,
    "extent-anchor8": LIGHT_REGISTRATION,
    "s5-pass": S5_REGISTRATION, "minimal-d": REGISTRATION,
}
if FINAL_PAPER_REGISTRATION.exists():
    PREDICTION_REGISTRATIONS["learned-f"] = FINAL_PAPER_REGISTRATION
if TRAINING_FREE_REGISTRATION.exists():
    PREDICTION_REGISTRATIONS.update(paper=TRAINING_FREE_REGISTRATION)
    PREDICTION_REGISTRATIONS["training-free"] = TRAINING_FREE_REGISTRATION
    PREDICTION_REGISTRATIONS["tf2"] = TRAINING_FREE_REGISTRATION
if D4_REGISTRATION.exists():
    PREDICTION_REGISTRATIONS.update(paper=D4_REGISTRATION, d4=D4_REGISTRATION)
    PREDICTION_REGISTRATIONS["training-free"] = D4_REGISTRATION
if PAPER_CANDIDATE_REGISTRATION.exists():
    PREDICTION_REGISTRATIONS["lean-d"] = PAPER_CANDIDATE_REGISTRATION
INPUT_FIELDS = {"uid", "target", "text", "rgb", "points", "calibration", "suffix", "seed"}
CAMERA_FIELDS = {"image_intrinsic", "image_extrinsic", "camera_distortion"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def source_paths(upstream):
    view_transform = upstream / "utils/transform_waymo.py"
    if not view_transform.is_file() or digest(view_transform) != WAYMO_TRANSFORM_SHA256:
        raise ValueError(f"Missing pinned 3EED source at {upstream}")
    source = ROOT / "v1"
    sys.path[:0] = list(map(str, (
        FRONTEND, ROOF, QWEN, source, (ARCHIVE / POINT_HELPER).parent,
        source / "crossplatform/round7", source / "ablation/own_code",
        STUDIES / "3eed_v2_ordinary_val_subject_ranking_20261119/own_code",
        ARCHIVE / "research/round6/source_validation_scoring", ARCHIVE / "tools", upstream,
    )))


def check_geometry():
    import runner_helpers

    for name, expected in read(CANDIDATE_LOCK)["local_dependency_sha256"].items():
        if name == POINT_HELPER:
            path = Path(runner_helpers.__file__)
        else:
            path = (ROOT / "v1" if name.startswith("crossplatform/") else ROOT) / name
        if digest(path) != expected:
            raise ValueError(f"Geometric dependency differs from the candidate lock: {path}")


def checked_file(ref):
    path = ROOT / ref["file"]
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Locked file differs from its registered hash: {ref['file']}")
    return path


def height_2d_registration(current):
    control = current["controls"]["height_2d"]
    path = checked_file(control["registration"])
    previous = read(path)
    if previous["method"] != control["method"]:
        raise ValueError("The archived height-plus-2D method differs from its registration")
    return path, previous


def verifier_checkpoint(method, lock, source):
    if source is None:
        return lock.get("checkpoint")
    if source not in lock.get("source_checkpoints", {}):
        raise ValueError(f"{method['method']} has no locked {source} Verifier")
    return lock["source_checkpoints"][source]


def registered_predictor(method, *, verifier_weights=None, verifier_source=None):
    """Load a locked geometry readout after source_paths has set up the environment."""
    entry = method["prediction_entry"]
    path = checked_file(entry)
    lock = read(checked_file(method["method_lock"]))
    if lock["method"] != method["method"] or lock["entry"] != entry:
        raise ValueError("The registered readout differs from its method lock")
    for filename, expected in lock["config"]["historical_geometry"].items():
        checked_file(dict(file=filename, sha256=expected))
    kwargs = dict(entry["kwargs"])
    checkpoint = verifier_checkpoint(method, lock, verifier_source)
    if checkpoint is not None:
        path_override = Path(verifier_weights) if verifier_weights is not None else ROOT.parent / checkpoint["workspace_path"]
        if not path_override.is_file():
            raise FileNotFoundError(f"Missing registered Verifier checkpoint: {path_override}. Use --verifier-weights to supply the locked file.")
        if digest(path_override) != checkpoint["sha256"]:
            raise ValueError(f"Verifier checkpoint SHA-256 differs from the method lock: {path_override}")
        kwargs["checkpoint"] = str(path_override.resolve())
    elif verifier_weights is not None:
        raise ValueError("--verifier-weights requires a method with a registered Verifier")

    directory = str(path.parent)
    sys.path.insert(0, directory)
    try:
        module = import_module(path.stem)
    finally:
        sys.path.remove(directory)
    if Path(module.__file__).resolve() != path.resolve():
        raise ValueError("The registered prediction module was not loaded")
    reader = partial(getattr(module, entry["function"]), **kwargs)
    if "batch_function" in entry:
        reader.batch_predict = partial(getattr(module, entry["batch_function"]), **kwargs)
        reader.batch_size = entry["batch_size"]
    if "auxiliary_function" in entry:
        reader.prepare_auxiliary = getattr(module, entry["auxiliary_function"])
    return reader


def input_frames(manifest):
    rows = read(manifest)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must contain a nonempty JSON list")
    frames = {}
    for row in rows:
        if set(row) != INPUT_FIELDS or row["target"] not in PLATFORMS:
            raise ValueError("Expected only the documented inference fields and a supported platform")
        uid = row["uid"]
        if not isinstance(uid, str) or not uid or uid in frames or not row["text"].strip():
            raise ValueError("Each frame must have a unique UID and a nonempty expression")
        suffix = row["suffix"]
        if type(suffix) is not int or suffix not in range(5) or (row["target"] != "waymo" and suffix != 0):
            raise ValueError(f"Invalid 3EED camera suffix for {uid}")
        if type(row["seed"]) is not int or row["seed"] < 0:
            raise ValueError(f"Invalid sampling seed for {uid}")
        for field in ("rgb", "points", "calibration"):
            row[field] = str((manifest.parent / row[field]).resolve(strict=True))
        camera = read(Path(row["calibration"]))
        if not {"image_intrinsic", "image_extrinsic"} <= camera.keys() <= CAMERA_FIELDS:
            raise ValueError(f"Camera JSON for {uid} must contain only camera fields")
        frames[uid] = dict(row, waymo_view=VIEWS[suffix])
    return frames


def predict(args):
    import torch
    import transformers

    frames = list(input_frames(args.manifest).values())
    if len(frames) % 2:
        raise ValueError("An even number of descriptions is required for complete four-query batches")
    registration = PREDICTION_REGISTRATIONS[getattr(args, "method", "paper")]
    registration_bytes = registration.read_bytes()
    method = json.loads(registration_bytes)
    from run_original_schedule import load_model, predict as qwen_predict

    weights = getattr(args, "verifier_weights", None)
    source = getattr(args, "verifier_source", None)
    standalone = method.get("standalone", False) or registration == PAPER_CANDIDATE_REGISTRATION
    checkpoint_receipt = {}
    if standalone:
        current = registered_predictor(method, verifier_weights=weights, verifier_source=source)
        checkpoint = verifier_checkpoint(method, read(checked_file(method["method_lock"])), source)
        if checkpoint is not None:
            checkpoint_receipt["verifier_checkpoint_sha256"] = checkpoint["sha256"]
            if source is not None:
                checkpoint_receipt["verifier_source"] = source
        arms = (method["method"],)
    else:
        if source is not None:
            raise ValueError("--verifier-source requires a standalone registered Verifier")
        baseline = read(REGISTRATION)
        _, previous = height_2d_registration(baseline)
        frozen = read(ROOT / baseline["controls"]["frozen"]["method_lock"])["entry"]
        checked_file(frozen)
        check_geometry()
        from live import predict as roof_predict, frozen_predict

        old_2d = registered_predictor(previous)
        minimal_d = registered_predictor(baseline)
        current = None if registration == REGISTRATION else registered_predictor(method, verifier_weights=weights)
        if current is None and weights is not None:
            raise ValueError("--verifier-weights requires a method with a registered Verifier")
        arms = (*HISTORIC_ARMS, previous["method"], baseline["method"])
        if current is not None:
            arms = (*arms, method["method"])
            checkpoint = read(checked_file(method["method_lock"]))["checkpoint"]
            checkpoint_receipt["verifier_checkpoint_sha256"] = checkpoint["sha256"]
            if hasattr(current, "batch_predict"):
                checkpoint_receipt["verifier_batch_size"] = current.batch_size

    started = perf_counter()
    files = {Path(frame[field]) for frame in frames for field in ("rgb", "points", "calibration")}
    hashes = {str(path): digest(path) for path in sorted(files)}
    for frame in frames:
        frame["rgb_sha"] = hashes[frame["rgb"]]
    args.output.mkdir(parents=True, mode=0o700)
    rows = []
    pending = []

    def finish_batch():
        if current is None:
            primary = [()] * len(pending)
        elif hasattr(current, "batch_predict"):
            primary = [(value,) for value in current.batch_predict([(f, r, a) for f, r, a, _ in pending])]
        else:
            primary = [(current(frame, replies, baseline=anchor),) for frame, replies, anchor, _ in pending]
        for (frame, replies, _, predictions), value in zip(pending, primary, strict=True):
            rows.append(dict(uid=frame["uid"], target=frame["target"], replies=replies,
                             predictions=dict(zip(arms, (*predictions, *value), strict=True))))
        pending.clear()

    with torch.inference_mode():
        processor, model, limit = load_model(args.model_dir)
        for start in range(0, len(frames), 2):
            group = frames[start:start + 2]
            jobs = [(frame, task) for frame in group for task in ("3d", "2d")]
            answers = qwen_predict(processor, model, limit, jobs)
            auxiliary = current.prepare_auxiliary(processor, model, group) if hasattr(current, "prepare_auxiliary") else None
            for index, frame in enumerate(group):
                replies = dict(zip(("3d", "2d"), answers[2*index:2*index + 2], strict=True))
                if standalone:
                    if auxiliary is not None:
                        data = auxiliary[frame["rgb_sha"]]
                        prediction = current(frame, replies, auxiliary=data)
                        replies["ground"] = data[1]
                    else:
                        prediction = current(frame, replies)
                    rows.append(dict(uid=frame["uid"], target=frame["target"], replies=replies,
                                     predictions={method["method"]: prediction}))
                    continue
                anchor = minimal_d(frame, replies)
                predictions = (
                    frozen_predict(frame, replies),
                    roof_predict(frame, replies, height_only=True),
                    roof_predict(frame, replies, height_only=False),
                    old_2d(frame, replies),
                    anchor,
                )
                pending.append((frame, replies, anchor, predictions))
            if standalone or len(pending) == getattr(current, "batch_size", 2) or start + 2 == len(frames):
                if pending:
                    finish_batch()
                if start == 0 or len(rows) % 128 == 0 or len(rows) == len(frames):
                    print(f"Predicted {len(rows)}/{len(frames)} descriptions", flush=True)

    payload = args.output / "predictions.json"
    publish(payload, rows)
    publish(args.output / "seal.json", dict(
        predictions_sha256=digest(payload), manifest_sha256=digest(args.manifest),
        method_sha256=hashlib.sha256(registration_bytes).hexdigest(), input_file_sha256=hashes, arms=arms,
        primary_arm=method["method"],
        candidate_lock_sha256=digest(CANDIDATE_LOCK),
        model_revision=method["model"]["revision"], descriptions=len(rows),
        counts=Counter(row["target"] for row in rows), target_labels_read=False,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        transformers=transformers.__version__, python=sys.version.split()[0],
        peak_gpu_bytes=torch.cuda.max_memory_allocated(), seconds=perf_counter() - started, **checkpoint_receipt,
    ))


def score(args):
    import numpy as np
    import score_ablation
    from score import canonical_box, score_boxes, truth_for_slot

    seal_path = args.run / "seal.json"
    seal = read(seal_path)
    payload = args.run / "predictions.json"
    registration_bytes = REGISTRATION.read_bytes()
    method = json.loads(registration_bytes)
    archived_path, previous = height_2d_registration(method)
    legacy = ROOT / method["legacy_registration"]
    old_arms = (*HISTORIC_ARMS, previous["method"])
    current_arms = (*old_arms, method["method"])
    registered_arms = {
        digest(legacy): (HISTORIC_ARMS, None),
        digest(archived_path): (old_arms, None),
        hashlib.sha256(registration_bytes).hexdigest(): (current_arms, method["method"]),
    }
    if "extent_2d" in method["controls"]:
        control = method["controls"]["extent_2d"]
        extent_path = checked_file(control["registration"])
        extent = read(extent_path)
        if extent["method"] != control["method"]:
            raise ValueError("The archived extent-plus-2D method differs from its registration")
        registered_arms[digest(extent_path)] = ((*old_arms, extent["method"]), extent["method"])
    for path in set(PREDICTION_REGISTRATIONS.values()) - {REGISTRATION}:
        registered = read(path)
        sha = digest(path)
        name = registered["method"]
        standalone = registered.get("standalone", False) or path == PAPER_CANDIDATE_REGISTRATION
        registered_arms[sha] = ((name,) if standalone else (*current_arms, name), name)
        if seal["method_sha256"] == sha:
            checkpoint = verifier_checkpoint(registered, read(checked_file(registered["method_lock"])), seal.get("verifier_source"))
            if seal.get("verifier_checkpoint_sha256") != (checkpoint["sha256"] if checkpoint else None):
                raise ValueError("Verifier checkpoint in the prediction seal differs from the method lock")
            entry = registered["prediction_entry"]
            if "batch_size" in entry and seal.get("verifier_batch_size") != entry["batch_size"]:
                raise ValueError("Verifier batch size in the prediction seal differs from the method lock")
    arms = tuple(seal.get("arms", HISTORIC_ARMS))
    expected = registered_arms.get(seal["method_sha256"])
    if (expected is None or arms != expected[0]
            or (expected[1] is not None and seal.get("primary_arm") != expected[1])):
        raise ValueError("Scoring arms differ from the supported registered readouts")
    if (seal["target_labels_read"] or digest(payload) != seal["predictions_sha256"]
            or digest(args.manifest) != seal["manifest_sha256"]
            or digest(CANDIDATE_LOCK) != seal["candidate_lock_sha256"]):
        raise ValueError("Prediction seal or manifest does not match")
    if args.output.exists():
        raise FileExistsError(args.output)
    frames = input_frames(args.manifest)
    predictions = read(payload)
    if [row["uid"] for row in predictions] != list(frames) or len(frames) != seal["descriptions"]:
        raise ValueError("Sealed predictions do not cover the manifest in order")

    score_ablation.DATA = args.dataset.resolve(strict=True)
    labels = read(args.labels)
    by_uid = {row["uid"]: row for row in labels}
    if len(labels) != len(by_uid) or by_uid.keys() != frames.keys():
        raise ValueError("Offline labels and sealed predictions must have the same unique UIDs")
    rows = []
    max_error = 0.0
    for row in predictions:
        uid = row["uid"]
        frame = frames[uid]
        label = by_uid[uid]
        if set(label) != {"uid", "metadata", "slot"} or type(label["slot"]) is not int or label["slot"] < 0:
            raise ValueError(f"Invalid offline label reference: {uid}")
        metadata = (args.labels.parent / label["metadata"]).resolve(strict=True)
        if (metadata.name != "meta_info.json" or metadata.parents[2] != score_ablation.DATA / frame["target"]
                or metadata.parent != Path(frame["rgb"]).parent or metadata.parent != Path(frame["points"]).parent):
            raise ValueError(f"Offline label path is outside the dataset platform: {uid}")
        label_frame = dict(frame, calibration=str(metadata), slot=label["slot"])
        truth = canonical_box(truth_for_slot(label_frame, read(metadata)["ground_info"]))
        boxes = {arm: row["predictions"][arm]["box"] for arm in arms}
        valid = {arm: box for arm, box in boxes.items() if box is not None}
        ious = dict.fromkeys(arms, 0.0)
        if valid:
            values, error = score_boxes(np.array(list(valid.values())), truth)
            ious.update(zip(valid, map(float, values), strict=True))
            max_error = max(max_error, error)
        height = row["predictions"].get(HISTORIC_ARMS[1], {})
        rows.append(dict(uid=uid, target=frame["target"], iou=ious,
                         height_corrected=height.get("extent_corrected", False)))

    per_platform = {}
    for platform in PLATFORMS:
        current = [row for row in rows if row["target"] == platform]
        if current:
            metrics = {}
            for arm in arms:
                values = np.array([row["iou"][arm] for row in current])
                metrics[arm] = dict(acc25=100*float((values > .25).mean()),
                                    acc50=100*float((values > .50).mean()), miou=100*float(values.mean()))
            per_platform[platform] = dict(n=len(current), metrics=metrics)
    macro = {arm: {key: float(np.mean([group["metrics"][arm][key] for group in per_platform.values()]))
                   for key in ("acc25", "acc50", "miou")} for arm in arms}
    publish(args.output, dict(seal_sha256=digest(seal_path), n=len(rows), max_iou_check_error=max_error,
                              height_corrections=sum(row["height_corrected"] for row in rows),
                              macro=macro, per_platform=per_platform, rows=rows))
    print(json.dumps(dict(n=len(rows), macro=macro), indent=2), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("The locked model and scoring checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    infer = subparsers.add_parser("predict")
    infer.add_argument("--model-dir", required=True, type=Path)
    infer.add_argument("--method", choices=PREDICTION_REGISTRATIONS, default="paper")
    infer.add_argument("--verifier-weights", type=Path)
    infer.add_argument("--verifier-source", choices=(*PLATFORMS, "union"))
    evaluate = subparsers.add_parser("score")
    evaluate.add_argument("--run", required=True, type=Path)
    evaluate.add_argument("--dataset", required=True, type=Path)
    evaluate.add_argument("--labels", required=True, type=Path)
    for command in (infer, evaluate):
        command.add_argument("--manifest", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source_paths(args.upstream.resolve())
    (predict if args.phase == "predict" else score)(args)


if __name__ == "__main__":
    main()
