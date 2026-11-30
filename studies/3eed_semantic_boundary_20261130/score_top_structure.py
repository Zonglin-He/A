"""Score top-boundary discrimination before considering any solver integration."""
from collections import Counter
from pathlib import Path

import numpy as np

from boundary_geometry import ASSESS_CM, BASE, HERE, RUN
from localize_top_structure import OUT, ROLES
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets
from run_top_robustness import OUT as REPLAY


RESULT = HERE / "top-structure-results.json"
SCORES = ("geometry", "semantic", "mismatch")


def discrimination(rows, tolerance, include_high=False):
    eligible = [r for r in rows if r["mismatch"] is not None
                and (include_high or r["error_m"] <= tolerance)]
    y = np.array([abs(r["error_m"]) <= tolerance for r in eligible], dtype=bool)
    summary = dict(n=len(y), valid=int(y.sum()), low=int(sum(r["error_m"] < -tolerance for r in eligible)),
                   high=int(sum(r["error_m"] > tolerance for r in eligible)))
    if not y.any() or y.all():
        return summary | {"auc": None}
    clusters = sorted({(r["panel"], r["recording"]) for r in eligible})
    assignment = np.array([clusters.index((r["panel"], r["recording"])) for r in eligible])
    membership = np.eye(len(clusters), dtype=float)[assignment]
    pos, neg = membership[y], membership[~y]
    draws = np.random.default_rng(20261130).multinomial(
        len(clusters), np.full(len(clusters), 1 / len(clusters)), 5000)
    size = (draws @ pos.sum(0)) * (draws @ neg.sum(0))
    sampled = size > 0
    sampled_draws = draws[sampled]
    boot = {}
    auc = {}
    for key in SCORES:
        scores = np.array([r[key] for r in eligible])
        delta = scores[y, None] - scores[None, ~y]
        wins = (delta > 0) + .5 * (delta == 0)
        by_group = pos.T @ wins @ neg
        boot[key] = ((sampled_draws @ by_group) * sampled_draws).sum(1) / size[sampled]
        auc[key] = float(wins.mean())
    summary["auc"] = auc
    summary.update(recordings=len(clusters), bootstrap_usable=int(sampled.sum()))
    summary["paired_difference"] = {
        k: dict(auc_delta=auc["semantic"] - auc[k], ci95=np.quantile(boot["semantic"] - boot[k], [.025, .975]).tolist())
        for k in ("geometry", "mismatch")}
    return summary


def agreement(rows, tolerance):
    evaluated = [r for r in rows if r["mismatch"] is not None]
    y = np.array([abs(r["error_m"]) <= tolerance for r in evaluated], dtype=bool)
    if not len(y):
        return None
    matched = {
        "P always top": np.ones(len(y), dtype=bool),
        "P1 never top": np.zeros(len(y), dtype=bool),
        "geometry equal rate": np.asarray([r["geometry_keep"] for r in evaluated]),
        "semantic": np.asarray([r["semantic"] > 0 for r in evaluated]),
        "mismatch": np.asarray([r["mismatch"] > 0 for r in evaluated]),
    }
    out = {}
    for k, selected in matched.items():
        tp = int((selected & y).sum())
        fp = int((selected & ~y).sum())
        precision = None if not selected.any() else tp / int(selected.sum())
        recall = None if not y.any() else tp / int(y.sum())
        out[k] = dict(keep=int(selected.sum()), reliable=tp, unreliable=fp,
                      precision=precision, recall=recall)
    return dict(n=len(y), valid=int(y.sum()), comparisons=out)


def summarize(rows):
    coverage = Counter("invalid format" if r["structures"] is None else
                       "+".join(k for k in ROLES if r["structures"][k] is not None) or "both uncertain"
                       for r in rows)
    metric = "official" if rows[0]["panel"] in PLATFORMS else "oriented"
    performance = {}
    for name in ("P", "P1"):
        values = np.array([r["iou"][name] for r in rows])
        performance[name] = dict(miou=100 * float(values.mean()), acc50=100 * float((values > .50).mean()))
    return dict(n=len(rows), coverage=dict(coverage), associations=sum(r["semantic"] is not None for r in rows),
                matched=sum(r["mismatch"] is not None for r in rows), endpoint=metric, frozen_reconstruction=performance,
                ground_truth_proxy={str(t): dict(within=int(sum(abs(r["error_m"]) <= t for r in rows)),
                    below=int(sum(r["error_m"] < -t for r in rows)), above=int(sum(r["error_m"] > t for r in rows)))
                    for t in ASSESS_CM},
                primary_auc={str(t): discrimination(rows, t) for t in ASSESS_CM},
                all_errors_auc_10cm=discrimination(rows, .10, include_high=True),
                top_evidence_decision_10cm=agreement(rows, .10))


def score():
    from metrics import box_geometry

    seal = BASE.read(OUT / "alignment-seal.json")
    assert not seal["labels_read"] and seal["payload"] == BASE.digest(OUT / "aligned.json")
    assert seal["code"] == BASE.digest(HERE / "localize_top_structure.py")
    assert seal["answer"] == BASE.digest(OUT / "answer-seal.json")
    aligned = {(r["panel"], r["uid"]): r for r in BASE.read(OUT / "aligned.json")}
    answers = {(r["panel"], r["uid"]): r["structures"] for r in BASE.read(OUT / "answers.json")}
    assert aligned.keys() == answers.keys()
    inputs, _ = read_inputs()
    install_scoring_geometry()
    panels = {}
    for p, cases in inputs.items():
        chosen = [r for r in cases if (p, r["uid"]) in aligned]
        gt = targets(p, chosen)
        replay = {r["uid"]: r for r in BASE.read(REPLAY / f"{p}.scored.json") if r["uid"] in gt}
        rows = []
        for key, truth in gt.items():
            r = aligned[p, key]
            max_z = float(box_geometry(truth["box"][:7])[3][:, 2].max())
            scores = replay[key]["official" if p in PLATFORMS else "oriented"]
            rows.append(r | {"error_m": r["anchor"] - max_z, "recording": truth["recording"],
                             "structures": answers[p, key], "iou": {"P": scores["P@1.0"], "P1": scores["no top@1.0"]}})
        panels[p] = rows
    assert sum(map(len, panels.values())) == len(aligned)
    panels["3EED"] = [r for p in PLATFORMS for r in panels[p]]
    panels["Mono3DRefer"] = panels["mono-test"] + panels["mono-train"]
    BASE.write(RESULT, dict(protocol=dict(code=BASE.digest(Path(__file__)), revision=BASE.read(
        OUT / "answer-seal.json")["revision"], tolerance_m=.10, bootstrap_seed=20261130, draws=5000,
        mismatch="different image, same input panel, matched decoded response support",
        qp_integration=False, task_training_steps=0, added_models=0, new_structured_reads_per_query=1),
        alignment_seal=BASE.digest(OUT / "alignment-seal.json"),
        panels={p: summarize(rows) for p, rows in panels.items() if rows}))
    print(f"Scored {len(aligned)} sealed localizations, saved {RESULT}", flush=True)


if __name__ == "__main__":
    score()
