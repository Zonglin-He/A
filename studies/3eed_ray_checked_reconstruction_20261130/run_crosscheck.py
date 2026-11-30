"""Seal cross-checked geometric interventions before the paired benchmark."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from cross_check import ARMS, CELL_PX, EPS, HERE, MIN_FOLD_CELLS, PROPOSALS, infer, six
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets
from run_reliability import QP, archive
from mechanism_inputs import init_worker, one_iou

BASE = six.base
RUN = BASE.WORK / "runs/3eed-ray-checked-reconstruction-20261130"
FACTORS = six.FACTORS


def manifest():
    return dict(code={p: BASE.digest(HERE / p) for p in ("cross_check.py", "run_crosscheck.py")},
                frozen_qp=BASE.digest(QP / "predictions.seal.json"), scales=list(FACTORS),
                cell_px=CELL_PX, min_fold_cells=MIN_FOLD_CELLS, epsilon=EPS,
                optics="camera-origin proxy rays through LiDAR returns",
                models=0, training_steps=0, proposals=list(PROPOSALS), bootstraps=5000,
                budget="one full CPU comparison over the three existing panels, up to 10 workers, 600 s per stage")


def predict_row(group):
    item, previous = group
    assert item["uid"] == previous["uid"]
    row = infer(item["frame"], item["answers"], previous)
    return dict(row, uid=item["uid"], suffix=item["frame"]["suffix"])


def build(workers):
    sys.addaudithook(BASE.blind)
    old = archive()
    panels, _ = read_inputs()
    RUN.mkdir(parents=True, exist_ok=True)
    BASE.write(RUN / "plan.json", manifest())
    receipts = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for panel, items in panels.items():
            prev = BASE.read(QP / f"{panel}.predictions.json")
            assert len(items) == old["panels"][panel]["n"]
            rows = list(pool.map(predict_row, zip(items, prev, strict=True), chunksize=12))
            path = RUN / f"{panel}.predictions.json"
            BASE.write(path, rows)
            receipts[panel] = dict(payload=BASE.digest(path), n=len(rows))
            print(panel, len(rows), "predictions sealed", flush=True)
    BASE.write(RUN / "predictions.seal.json", dict(plan=BASE.digest(RUN / "plan.json"), panels=receipts,
                                                 labels_read=False))


def score_row(task):
    from metrics import box_geometry, oriented_iou

    panel, row, previous, label = task
    assert row["uid"] == previous["uid"]
    gt = label["box"]
    # Score unique reference/proposal boxes once, then materialize the matched selectors.
    candidates = {f"{arm}@{factor}": box for factor, boxes in row["boxes"].items()
                  for arm, box in boxes.items() if arm in ("Fixed", *PROPOSALS)}
    if panel in PLATFORMS:
        scored = one_iou((panel, dict(boxes=candidates, suffix=row["suffix"]), gt))
    else:
        truth = box_geometry(gt[:7])
        scored = {"oriented": {arm: 0. if box is None else oriented_iou(truth, box_geometry(box))
                               for arm, box in candidates.items()}}
    for metric, outcomes in scored.items():
        for factor in FACTORS:
            key = str(factor)
            assert outcomes[f"Fixed@{key}"] == previous[metric][f"Six-face QP@{factor:g}"]
            picks = row["decisions"][key]
            outcomes.update({f"{mode}@{key}": outcomes[f"{chosen}@{key}"] for mode, chosen in picks.items()})
            outcomes[f"Oracle@{key}"] = max(outcomes[f"{k}@{key}"] for k in ("Fixed", *PROPOSALS))
    return dict(row, boxes=None, recording=label["recording"], platform=panel, **scored)


def paired(delta, rows, seed=20261130):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["platform"], r["recording"]].append(i)
    blocks = list(groups.values())
    totals = np.asarray([delta[v].sum() for v in blocks])
    n = np.asarray([len(v) for v in blocks])
    boot = np.random.default_rng(seed).integers(len(n), size=(5000, len(n)))
    interval = 100 * np.quantile(totals[boot].sum(axis=1) / n[boot].sum(axis=1), [.025, .975])
    return dict(pp=100 * float(delta.mean()), ci95=interval.tolist())


def metrics(rows, metric):
    result = {}
    for scale in FACTORS:
        f = str(scale)
        fixed = np.asarray([r[metric][f"Fixed@{f}"] for r in rows])
        result[f] = {}
        for k in (*ARMS, "Oracle"):
            scores = np.asarray([r[metric][f"{k}@{f}"] for r in rows])
            delta = scores - fixed
            out = dict(miou=100 * float(scores.mean()), acc25=100 * float((scores > .25).mean()),
                       acc50=100 * float((scores > .50).mean()), versus_fixed=paired(delta, rows),
                       improved_1pp=int(np.count_nonzero(delta > .01)),
                       harmed_1pp=int(np.count_nonzero(delta < -.01)))
            if k in ARMS[3:]:
                accept = np.asarray([r["decisions"][f][k] != "Fixed" for r in rows])
                out.update(changed=int(accept.sum()),
                           chosen=dict(Counter(r["decisions"][f][k] for r in rows)),
                           accept_mean_iou_delta=100 * float(delta[accept].mean()) if accept.any() else None)
            result[f][k] = out
    return result


def ambiguity(rows):
    result = {}
    for f in map(str, FACTORS):
        out = {}
        for name in PROPOSALS:
            groups = defaultdict(list)
            for row in rows:
                if name not in row["audit"].get(f, {}):
                    continue
                e = row["audit"][f][name]["full"]
                base = row["oriented"][f"Fixed@{f}"]
                change = row["oriented"][f"{name}@{f}"] - base
                key = "exact" if e["exact"] else "near_98pct" if e["near_agreement"] >= .98 else "distinct"
                groups[key].append(change)
            out[name] = {k: dict(n=len(d), median_absolute_iou_points=100 * float(np.median(np.abs(d))),
                                  at_least_5pp=int(np.count_nonzero(np.abs(d) >= .05)))
                         for k, d in sorted(groups.items())}
        result[f] = out
    return result


def describe(rows):
    out = dict(n=len(rows), support=sum(bool(r["support"]) for r in rows),
               crosscheck_possible=sum(any(e["folded"] is not None for e in
                                           r["audit"].get("1.0", {}).values()) for r in rows),
               ambiguity=ambiguity(rows))
    for metric in ("official", "oriented"):
        if metric in rows[0]:
            out[metric] = metrics(rows, metric)
    for row in rows:
        for f, picks in row["decisions"].items():
            for mode, choice in picks.items():
                if choice != "Fixed":
                    evidence = row["audit"][f][choice]
                    assert not evidence["full"]["exact"] and evidence["full"]["gain"] > EPS
                    if mode == "Cross-both":
                        assert min(evidence["folded"]) > EPS
    return out


def score(workers):
    archive()
    panels, _ = read_inputs()
    seal = BASE.read(RUN / "predictions.seal.json")
    assert not seal["labels_read"] and seal["plan"] == BASE.digest(RUN / "plan.json")
    assert BASE.read(RUN / "plan.json") == manifest()
    for p, cases in panels.items():
        stamp = seal["panels"][p]
        assert len(cases) == stamp["n"] and stamp["payload"] == BASE.digest(RUN / f"{p}.predictions.json")
    install_scoring_geometry()
    data = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, cases in panels.items():
            new = BASE.read(RUN / f"{p}.predictions.json")
            old = BASE.read(QP / f"{p}.scored.json")
            gt = targets(p, cases)
            jobs = ((p, a, b, gt[a["uid"]]) for a, b in zip(new, old, strict=True))
            data[p] = list(pool.map(score_row, jobs, chunksize=16))
            BASE.write(RUN / f"{p}.scored.json", data[p])
            print(p, len(data[p]), "paired queries scored", flush=True)
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"] + data["mono-train"]
    summaries = {p: describe(rows) for p, rows in data.items()}
    BASE.write(HERE / "results.json", dict(protocol=manifest(), seal=BASE.digest(RUN / "predictions.seal.json"),
                                          panels=summaries))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("build", "score"))
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
