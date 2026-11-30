"""Match the template budget while restricting center offsets to optical depth."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import run_templates as trial
import template_binding as geometry
from run_templates import ARMS, HERE, RUN, base, center, init_worker, metrics, subsets, targets

NAME = "depth_axis"
SPATIAL = "translate_templates"
ALT = RUN / "depth-axis"
ORIGINAL_CENTERS = geometry.proposal_centers


def depth_centers(rays, seeds, rotation, dims):
    nominal = ORIGINAL_CENTERS(rays, seeds, rotation, dims)[:, 0, :]
    full_span = float(np.abs(rotation[2]) @ dims)
    steps = np.arange(1, 4) * (geometry.STEP_FRACTION * full_span / 3)
    offsets = np.zeros((7, 3), dtype=float)
    offsets[:, 2] = np.r_[0., steps, -steps]
    return nominal[:, None] + offsets


def predict_row(job):
    with patch.object(geometry, "proposal_centers", depth_centers):
        return trial.predict_row(job)


def scored_row(job):
    out = trial.scored_row(job)
    for field in ("errors", "support", "proposals", "official", "oriented"):
        if SPATIAL in out[field]:
            out[field][NAME] = out[field].pop(SPATIAL)
    return out


def run(phase, workers):
    from qwen_cache import input_key

    if phase == "predict":
        sys.addaudithook(base.blind)
    roster, inventory, replies, frozen = trial.data()
    main_seal = RUN / "predictions.seal.json"
    previous = base.read(main_seal)
    assert previous["protocol"] == base.digest(RUN / "protocol.json")
    assert previous["labels_read"] is False
    lock = dict(primary=base.digest(main_seal), code=base.digest(Path(__file__)),
                offsets="optical z only, signed Qwen optical span times 1/12, 1/6, 1/4",
                budget="same seeds and 7 proposals per seed", method=NAME,
                purpose="same-budget control added after primary run")
    ALT.mkdir(parents=True, exist_ok=True)
    lock_file = ALT / "protocol.json"
    if not lock_file.exists():
        base.write(lock_file, lock)
    assert base.read(lock_file) == lock
    inputs = {p: RUN / f"{p}.predictions.json" for p in roster}
    outputs = {p: ALT / f"{p}.predictions.json" for p in roster}
    for p, path in inputs.items():
        assert base.digest(path) == previous["payloads"][p]
    receipt = ALT / "prediction-seal.json"
    if phase == "predict":
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            for p, group in roster.items():
                tasks = ((row, None if row["missing"] else replies[input_key(row["frame"])], pred)
                         for row, pred in zip(group, frozen[p], strict=True))
                rows = list(pool.map(predict_row, tasks, chunksize=12))
                old = base.read(inputs[p])
                for a, b in zip(rows, old, strict=True):
                    assert a["uid"] == b["uid"] and a["trials"] == b["trials"]
                    for name in ARMS[:-1]:
                        assert a["proposals"].get(name) == b["proposals"].get(name)
                        assert a["boxes"][name] == b["boxes"][name]
                base.write(outputs[p], rows)
                print(p, "equal budgets and identical nominal controls", len(rows), flush=True)
        base.write(receipt, dict(lock=base.digest(lock_file), labels_read=False,
                                 payloads={p: base.digest(f) for p, f in outputs.items()}))
        return

    proof = base.read(receipt)
    assert proof["lock"] == base.digest(lock_file) and proof["labels_read"] is False
    for p, path in outputs.items():
        assert base.digest(path) == proof["payloads"][p]
    language = HERE.parent / "3eed_d4_language_selection_20261130"
    sys.path.insert(0, str(language))
    from evaluate import truth_membership
    assert Path(sys.modules[truth_membership.__module__].__file__).resolve().parent == language
    raw = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, group in roster.items():
            rows = base.read(outputs[p])
            assert [r["uid"] for r in rows] == [r["uid"] for r in group]
            labels = targets(p, inventory, rows)
            jobs = ((p, q, None if q["missing"] else replies[input_key(q["frame"])], r, labels[r["uid"]])
                    for q, r in zip(group, rows, strict=True))
            entries = list(pool.map(scored_row, jobs, chunksize=12))
            previous_scores = base.read(RUN / f"{p}.scores.json")
            for new, old in zip(entries, previous_scores, strict=True):
                assert new["uid"] == old["uid"]
                for kind in ("official", "oriented"):
                    assert all(new[kind][a] == old[kind][a] for a in ARMS[:-1])
                    new[kind][SPATIAL] = old[kind][SPATIAL]
            raw[p] = entries
            base.write(ALT / f"{p}.scores.json", entries)
            print(p, "control scored", len(entries), flush=True)
    diagnostic = {}
    for p, rows in subsets(raw).items():
        active = [r for r in rows if r["support"]]
        visible = [r for r in active if r["gt_roi"]]
        diagnostic[p] = dict(
            center=center([r["errors"][NAME] for r in rows]),
            precision=trial.mean(r["support"][NAME][1]/r["support"][NAME][0] for r in active),
            recall=trial.mean(r["support"][NAME][1]/r["gt_roi"] for r in visible),
            translated=sum(r["proposals"].get(NAME, {}).get("move", 0) != 0 for r in active),
        )
    results = dict(metrics=metrics(raw, roster, ("D4", NAME, SPATIAL), ((SPATIAL, NAME),)),
                   support=diagnostic, protocol=lock, seal=base.digest(receipt))
    base.write(ALT / "results.json", results)
    base.write(HERE / "depth_axis_results.json", results)
    print(results["metrics"]["official"]["scores"]["pooled"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("predict", "score"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    run(args.phase, args.workers)
