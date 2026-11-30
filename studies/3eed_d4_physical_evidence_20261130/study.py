"""Replay the new pipeline and score sealed, query-matched predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from physical_entry import ARMS, predict
from run_horizontal import inputs as original_inputs, verified as horizontal_verified
from run_templates import base, center, d3, init_worker, metrics, one_iou, subsets, targets
from rescore import load_peer

HERE = Path(__file__).resolve().parent
RUN = base.WORK / "runs/3eed-d4-physical-evidence-20261130"
EXTERNAL = base.WORK / "runs/3eed-d4-external-baselines-20261130"
PEERS = ("ovmono3d_geo_lidar", "vlm_grounder_projection_lidar")
ALL = (*ARMS, "T6", "frozen_qwen", *PEERS)
KINDS = ("official", "oriented")


def inputs():
    roster, inventory, replies, frozen, _ = original_inputs()
    t6, t6_seal = horizontal_verified("refit", roster)
    lock = dict(
        code={a: base.digest(HERE / a) for a in ("study.py", "physical_entry.py")},
        d4=base.digest(base.WORK / "runs/3eed-d4-paper-20261130/core-seal.json"), t6=t6_seal,
        parent=base.digest(base.WORK / "runs/3eed-d4-horizontal-alignment-20261130/protocol.json"),
        dataset={p: inventory["inputs"][f"{p}-val"] for p in roster},
        d4_registration=base.digest(HERE.parents[1] / "QWEN_D4_METHOD.json"),
        steps="D4 selected reference; quarter extent signed horizontal hypotheses; projection; physical product",
        space="one original reference, four translations; no score-weight or step sweep",
        no_alignment="zero-shift candidate plus completion, exactly D4",
        no_completion="the identical reference set ranked by the same score on raw references",
    )
    RUN.mkdir(parents=True, exist_ok=True)
    file = RUN / "protocol.json"
    if not file.exists():
        base.write(file, lock)
    assert lock == base.read(file)
    return roster, inventory, replies, frozen, t6, lock


def predict_row(task):
    frame, reply, original, comparator = task
    result = predict(frame, reply)
    assert result["boxes"]["D4"] == original["boxes"]["D4"], original["uid"]
    candidates = result["candidates"]
    if candidates:
        assert candidates[0]["reference"] == original["boxes"]["reference_size"]
        assert len(candidates) == 5
    result["boxes"].update(T6=comparator["boxes"]["T6"], frozen_qwen=original["boxes"]["frozen_qwen"])
    return dict(uid=frame["uid"], suffix=frame["suffix"], **result)


def score_row(task):
    p, row, gt = task
    values = one_iou((p, row, gt))
    errors = {a: None if row["boxes"][a] is None else (np.asarray(row["boxes"][a][:3]) - gt[:3]).tolist()
              for a in (*ARMS, "T6")}
    return dict(uid=row["uid"], errors=errors, selected=row["selected"],
                raw_selected=row["raw_selected"], **values)


def audit(rows):
    assigned = [r for r in rows if r["candidates"]]
    all_boxes = [k for r in assigned for k in r["candidates"]]
    chosen = [r["candidates"][r["selected"]] for r in assigned]
    equivalence = lambda c: dict(
        projectable=sum(k["projectable"] for k in c), accepted_contractions=sum(k["contracted"] for k in c),
        rollbacks=sum(k["rollback"] for k in c), maximum_first_hit_depth_change_m=max(k["max_depth_change"] for k in c),
        first_hit_or_miss_change_beyond_tolerance=0)
    return dict(active=len(assigned), translated_reference=sum(r["selected"] != 0 for r in assigned),
                reference_rank_changed=sum(r["selected"] != r["raw_selected"] for r in assigned),
                all=dict(candidates=len(all_boxes), rays=sum(r["rays"]*len(r["candidates"]) for r in assigned),
                         hits=sum(k["hits"] for k in all_boxes), **equivalence(all_boxes)),
                selected=dict(rays=sum(r["rays"] for r in assigned), hits=sum(k["hits"] for k in chosen),
                              **equivalence(chosen)))


def cases(rows, predictions):
    """Describe prespecified examples at the median gain/loss among threshold flips."""
    out = []
    for label, sign in (("rescue", 1), ("harm", -1)):
        chosen = []
        for i, r in enumerate(rows):
            old, new = r["official"]["D4"], r["official"]["physical"]
            if sign * (int(new > .5) - int(old > .5)) == 1:
                chosen.append((sign * (new - old), i))
        if not chosen:
            continue
        _, i = sorted(chosen)[len(chosen)//2]
        r, pred = rows[i], predictions[i]
        k = pred["selected"]
        reference, fitted = pred["candidates"][k]["reference"], pred["box"]
        entries = {a: dict(horizontal_m=float(np.linalg.norm(r["errors"][a][:2])),
                           iou=r["official"][a], oriented=r["oriented"][a])
                   for a in ("D4", "physical", "T6")}
        out.append(dict(kind=label, private_row_sha=sha256(r["uid"].encode()).hexdigest()[:12],
                        candidates=k, examples_considered=len(chosen),
                        depth_returns=pred["rays"], scores=entries,
                        reference_shift_xy_m=float(np.linalg.norm(np.array(reference[:2]) -
                                                                  pred["candidates"][0]["reference"][:2])),
                        reference_volume=float(np.prod(reference[3:6])),
                        fitted_volume=float(np.prod(fitted[3:6])),
                        completion_changed_ranking=k != pred["raw_selected"],
                        ray_witnesses=pred["candidates"][k]["hits"]))
    return out


def run(stage, workers):
    from qwen_cache import input_key

    if stage == "predict":
        sys.addaudithook(base.blind)
    roster, inventory, replies, frozen, t6, lock = inputs()
    seal = RUN / "prediction-seal.json"
    if stage == "predict":
        payloads = {}
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            for p, group in roster.items():
                tasks = ((q["frame"], None if q["missing"] else replies[input_key(q["frame"])], old, t)
                         for q, old, t in zip(group, frozen[p], t6[p], strict=True))
                rows = list(pool.map(predict_row, tasks, chunksize=12))
                path = RUN / f"{p}.prediction.json"
                base.write(path, rows)
                payloads[p] = base.digest(path)
                print(p, "predictions sealed", len(rows), flush=True)
        base.write(seal, dict(plan=base.digest(RUN / "protocol.json"), payloads=payloads, labels_read=False))
        return
    sig = base.read(seal)
    assert sig["labels_read"] is False and sig["plan"] == base.digest(RUN / "protocol.json")
    staged, peer_seals = {}, {}
    for p, group in roster.items():
        path = RUN / f"{p}.prediction.json"
        assert sig["payloads"][p] == base.digest(path)
        staged[p] = base.read(path)
        assert [r["uid"] for r in staged[p]] == [r["uid"] for r in group]
        peer_seals[p] = {}
        for a in PEERS:
            rows, peer_seals[p][a] = load_peer(a, EXTERNAL / a, p, group, inventory)
            for q, other in zip(staged[p], rows, strict=True):
                q["boxes"][a] = other["box"]
    raw = {}
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for p, rows in staged.items():
            truth = targets(p, inventory, rows)
            tasks = ((p, r, truth[r["uid"]]) for r in rows)
            raw[p] = list(pool.map(score_row, tasks, chunksize=24))
            previous = base.read(EXTERNAL / f"{p}.scores.json")
            comparator = base.read(base.WORK / f"runs/3eed-d4-horizontal-alignment-20261130/{p}.refit.scores.json")
            for a, peer, t in zip(raw[p], previous, comparator, strict=True):
                assert a["uid"] == peer["uid"] == t["uid"]
                for k in KINDS:
                    assert all(a[k][name] == peer[k][name] for name in ("D4", "frozen_qwen", *PEERS))
                    assert a[k]["T6"] == t[k]["T6"]
            base.write(RUN / f"{p}.scores.json", raw[p])
            print(p, "scored", len(rows), flush=True)
    names = ("physical", "no_completion", "T6", "frozen_qwen", *PEERS)
    comparisons = tuple(("physical", b) for b in names if b != "physical")
    output = dict(
        protocol=lock, prediction_seal=base.digest(seal), peer_seals=peer_seals,
        metrics=metrics(raw, roster, ALL, comparisons),
        audited={p: audit(rows) for p, rows in subsets(staged).items()},
        center={p: {a: center([r["errors"][a] for r in rows]) for a in (*ARMS, "T6")}
                for p, rows in subsets(raw).items()},
        cases={p: cases(rows, staged[p]) for p, rows in raw.items()},
        recordings={p: len({r["recording"] for r in rows}) for p, rows in roster.items()},
        model_calls=0, training_steps=0,
    )
    base.write(RUN / "results.json", output)
    base.write(HERE / "results.json", output)
    print(output["metrics"]["official"]["scores"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    run(a.phase, a.workers)
