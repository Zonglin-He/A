"""Seal P4 constraint interventions, then score and stratify the fixed 3EED panel."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from constraint_variants import ARMS, HERE, bind_frame, infer, six
from run_p3 import BASE, QP, archived, init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets

OUT = BASE.WORK / "runs/3eed-p4-evidence-constraints-20261201"
FROZEN = BASE.WORK / "runs/3eed-p3-reconstruction-ablation-20261130"
SEED = 20261201
DRAWS = 5000


def protocol():
    root = HERE.parents[1]
    registry = root / "QWEN_P4_CANDIDATE.json"
    reg = BASE.read(registry)
    for d in (reg["entry"], *reg["dependency_pins"]):
        assert BASE.digest(root / d["file"]) == d["sha256"]
    return dict(code={name: BASE.digest(HERE / name) for name in ("constraint_variants.py", "experiment.py")},
                p4_registry=BASE.digest(registry), p4_seal=BASE.digest(FROZEN / "seal.json"),
                qwen_revision=reg["qwen_revision"], support_seal=BASE.digest(QP / "predictions.seal.json"),
                arms=list(ARMS), official_evaluator=BASE.digest(BASE.WORK / "assets/upstream-3eed/utils/eval_det.py"),
                scope="9694 previously exposed 3EED Val queries; unchanged registered P4 support, yaw set and fallback",
                hard_visual="Add one-sided frustum containment to the original objective",
                hard_size="Add exact equality of every side length to the original objective",
                soft_envelope=f"Squared outward face-bound violations on scale {six.FACE_SIGMA} m; fixed from older face term",
                direct_box_ranking="Select among two raw point boxes by P4 objective, with no geometry fitting",
                bootstrap_seed=SEED, bootstrap_draws=DRAWS, new_qwen_calls=0, training_steps=0)


def predict_row(task):
    item, frozen, support = task
    assert item["uid"] == frozen["uid"] == support["uid"]
    scene, world, ids = bind_frame(item["frame"], item["answers"])
    support_hash = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() if len(ids) else None
    assert len(ids) == frozen["support"] == support["support"] and support_hash == support["support_digest"]
    boxes, fitted, conditions = infer(scene, world, ids)
    assert boxes["P4"] == frozen["boxes"]["joint_two"]
    assert fitted["P4"] == frozen["trace"]["joint_two"][1]
    elevation = None
    if len(ids):
        camera = np.linalg.inv(scene.transform)[:3, 3]
        relative = camera - np.median(world[ids], axis=0)
        elevation = float(np.degrees(np.arctan2(relative[2], np.linalg.norm(relative[:2]))))
    return dict(uid=item["uid"], suffix=frozen["suffix"], boxes=boxes, support=len(ids),
                elevation_deg=elevation, fitted=fitted, conditions=conditions)


def build(workers):
    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    frozen = BASE.read(FROZEN / "seal.json")
    config = protocol()
    assert all(pins[p] == frozen["inputs"][p] for p in PLATFORMS)
    OUT.mkdir(parents=True, exist_ok=True)
    payloads = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            filename = f"{p}.predictions.json"
            old = BASE.read(FROZEN / filename)
            assert BASE.digest(FROZEN / filename) == frozen["payloads"][p]
            support = archived(QP, filename, "predictions.seal.json", "payload")
            rows = list(pool.map(predict_row, zip(inputs[p], old, support, strict=True), chunksize=10))
            path = OUT / filename
            BASE.write(path, rows)
            payloads[p] = BASE.digest(path)
            print(p, len(rows), "paired predictions sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=config, inputs={p: pins[p] for p in PLATFORMS},
                                       payloads=payloads, labels_read=False))


def score_row(task):
    p, row, reference, gt = task
    assert row["uid"] == reference["uid"]
    scores = one_iou((p, row, gt["box"]))
    assert all(v["P4"] == reference[k]["joint_two"] for k, v in scores.items())
    center, volume_error = {}, {}
    for arm, box in row["boxes"].items():
        if box is not None:
            center[arm] = float(np.linalg.norm(np.subtract(box[:3], gt["box"][:3])))
            volume_error[arm] = float(abs(np.log(np.asarray(box[3:6]) / gt["box"][3:6]).sum()))
    return dict(uid=row["uid"], platform=p, recording=gt["recording"], category=gt["category"],
                support=row["support"], conditions=row["conditions"], elevation=row["elevation_deg"],
                fitted=row["fitted"], center_error=center, abs_log_volume_error=volume_error, **scores)


def metrics(rows, bootstrap):
    output = dict(n=len(rows))
    if not rows:
        return output
    if bootstrap:
        buckets = defaultdict(list)
        for i, r in enumerate(rows):
            buckets[r["platform"], r["recording"]].append(i)
        groups = list(buckets.values())
        sizes = np.array([len(g) for g in groups])
        draw = np.random.default_rng(SEED).integers(len(groups), size=(DRAWS, len(groups)))
        denominators = sizes[draw].sum(1)
        output["recordings"] = len(groups)

        def effect(d):
            sums = np.asarray([d[g].sum() for g in groups])
            return dict(pp=100 * float(d.mean()),
                        ci95=(100 * np.quantile(sums[draw].sum(1) / denominators, [.025, .975])).tolist())

    for scope in ("official", "oriented"):
        data = {name: np.asarray([r[scope][name] for r in rows]) for name in ARMS}
        output[scope] = {name: {} for name in ARMS}
        for label, cutoff in (("acc25", .25), ("acc50", .50), ("miou", None)):
            values = data if cutoff is None else {k: (x > cutoff).astype(float) for k, x in data.items()}
            for arm, x in values.items():
                output[scope][arm][label] = 100 * float(x.mean())
                if arm != "P4" and bootstrap:
                    output[scope][arm][label + "_vs_p4"] = effect(x - values["P4"])
    return output


def summarize(rows):
    supported = [r for r in rows if r["conditions"]]
    visual = [r for r in supported if r["conditions"][0]["visual_conflict"] is not None]
    assert all(all(c["visual_conflict"] is not None for c in r["conditions"]) for r in visual)
    output = metrics(rows, True)
    output["coverage"] = dict(support=len(supported), visual_rows=len(visual),
        fitted={k: sum(bool(r["fitted"][k]) for r in supported) for k in ARMS})
    output["conflict"] = {}
    output["matched_fit"] = {}
    for key, eligible in (("visual", visual), ("size", supported)):
        name = key + "_conflict"
        feasible = [r for r in eligible if any(not c[name] for c in r["conditions"])]
        conflicting = [r for r in eligible if all(c[name] for c in r["conditions"])]
        output["conflict"][key] = dict(eligible=len(eligible), all_yaws=len(conflicting),
            any_yaw=sum(any(c[name] for c in r["conditions"]) for r in eligible),
            all_yaws_conflict=metrics(conflicting, False), at_least_one_feasible=metrics(feasible, False))
    for arm in ("no_envelope", "no_visual", "hard_visual", "no_size", "hard_size", "hard_minmax", "soft_envelope"):
        paired = [r for r in supported if r["fitted"]["P4"] and r["fitted"][arm]]
        output["matched_fit"][arm] = {"n": len(paired), **{
            k: {name: float(np.median([r[k][name] for r in paired])) for name in ("P4", arm)}
            for k in ("center_error", "abs_log_volume_error")}}
    output["elevation_strata"] = {}
    for name, predicate in (("from_below", lambda t: t < -5), ("near_level", lambda t: -5 <= t <= 5),
                            ("from_above", lambda t: t > 5)):
        chosen = [r for r in supported if predicate(r["elevation"])]
        output["elevation_strata"][name] = dict(n=len(chosen),
            visual_eligible=sum(r["conditions"][0]["visual_conflict"] is not None for r in chosen),
            visual_conflict=sum(all(c["visual_conflict"] for c in r["conditions"]) for r in chosen),
            size_conflict=sum(all(c["size_conflict"] for c in r["conditions"]) for r in chosen))
    return output


def score(workers):
    seal_file = OUT / "seal.json"
    seal = BASE.read(seal_file)
    assert not seal["labels_read"] and seal["protocol"] == protocol()
    inputs, pins = read_inputs()
    assert seal["inputs"] == {p: pins[p] for p in PLATFORMS}
    assert all(BASE.digest(OUT / f"{p}.predictions.json") == seal["payloads"][p] for p in PLATFORMS)
    install_scoring_geometry()
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            gt = targets(p, inputs[p])
            rows = BASE.read(OUT / f"{p}.predictions.json")
            old = BASE.read(FROZEN / f"{p}.scored.json")
            jobs = ((p, r, previous, gt[r["uid"]]) for r, previous in zip(rows, old, strict=True))
            panels[p] = list(pool.map(score_row, jobs, chunksize=16))
            BASE.write(OUT / f"{p}.scored.json", panels[p])
            print(p, len(rows), "same-query scores complete", flush=True)
    panels["3EED"] = [r for p in PLATFORMS for r in panels[p]]
    BASE.write(HERE / "results.json", dict(protocol=seal["protocol"], seal=BASE.digest(seal_file),
                                           panels={p: summarize(rows) for p, rows in panels.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
