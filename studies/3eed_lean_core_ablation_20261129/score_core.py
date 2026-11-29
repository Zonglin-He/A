"""Score only sealed Val predictions and report paired comparisons."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core_run import (HERE, PLATFORMS, RUN, SETTINGS, TABLE, TRAINS, VAL_ARMS, configure_features,
                      digest, driver, learned_checkpoints, lock, prev, read, write)

MODELS = (*TRAINS, "single")
COMPARISONS = {
    "equivalent_vs_perturbation": ("equivalent_attention", "ordinary_attention"),
    "multiple_vs_single": ("equivalent_attention", "single"),
    "attention_vs_mlp": ("equivalent_attention", "equivalent_mlp"),
}


def measure(job):
    from metrics import ious
    from run import EVALUATOR

    platform, row, gt = job
    unique = {}
    indices = {name: [unique.setdefault(None if box is None else tuple(box), len(unique))
                      for box in boxes] for name, boxes in row["pool"].items()}
    values = ious(gt, {i: b for b, i in unique.items()}, platform, row["suffix"], EVALUATOR)
    out = {}
    for kind, scores in values.items():
        candidate = {a: [scores[i] for i in ids] for a, ids in indices.items()}
        out[kind] = dict(oracle={a: max(v) for a, v in candidate.items()},
                         actual={m: {s: candidate[TRAINS.get(m, "single")][i] for s, i in selected.items()}
                                 for m, selected in row["selected"].items()})
    return out


def aggregate(values, recordings):
    answer = {}
    for kind in ("official", "oriented"):
        result, per_query = {}, {}
        for m in MODELS:
            per_query[m] = {s: {p: np.array([v[kind]["actual"][m][s] for v in values[p]]) for p in PLATFORMS}
                            for s in SETTINGS}
            result[m] = {s: driver.combined(per_query[m][s]) for s in SETTINGS}
        pairs = {}
        for tag, (a,b) in COMPARISONS.items():
            pairs[tag] = {}
            for s in SETTINGS:
                x, y = per_query[b][s], per_query[a][s]
                rescued = sum(int(((x[p] <= .5) & (y[p] > .5)).sum()) for p in PLATFORMS)
                lost = sum(int(((x[p] > .5) & (y[p] <= .5)).sum()) for p in PLATFORMS)
                pairs[tag][s] = dict(rescued=rescued, lost=lost,
                                     **driver.interval({p: (x[p], y[p]) for p in PLATFORMS}, recordings))
        oracle = {a: driver.combined({p: np.array([v[kind]["oracle"][a] for v in values[p]]) for p in PLATFORMS})
                  for a in VAL_ARMS}
        for p, rows in values.items():
            assert all(r[kind]["oracle"]["single"] <= r[kind]["oracle"]["equivalent"] + 1.e-8 for r in rows), p
        from score_table import avg

        cross = {m: avg([result[m][s]["per_platform"][p] for s in PLATFORMS for p in PLATFORMS if p != s])
                 for m in MODELS}
        answer[kind] = dict(scored=result, oracle=oracle, paired=pairs, six_cross_macro=cross)
    return answer


def counts(rows):
    hist, audit = Counter(), Counter()
    for row in rows:
        n = len(row["pool"]["equivalent"])
        assert n == len(row["pool"]["ordinary"]) and len(row["pool"]["single"]) == 1
        hist[n] += 1
        audit.update(row["audit"])
    used = sum(n*k for k,n in hist.items())
    assert audit["selection_equivalent_changes"] == 0
    return dict(histogram=dict(sorted(hist.items())), total_candidates=used,
                mean_candidates=used/len(rows), queries=len(rows), single_candidate_rows=hist[1], **audit)


def main():
    from run import init_worker

    pins = lock()
    configure_features(False)
    path = RUN / "predictions"
    inventory = read(TABLE / "inventory.json")
    expected = {m: {s: v[1] for s,v in z.items()} for m,z in learned_checkpoints(pins).items()}
    values, recordings, releases, seals, diagnostics = {}, {}, {}, {}, {}
    # Validate all platforms before opening the first Val label file.
    for p in PLATFORMS:
        payload, stamp = path/f"{p}.json", path/f"{p}.seal.json"
        seal = read(stamp)
        assert not seal["labels_read"] and seal["checkpoints"] == expected
        assert seal["lock"] == digest(RUN/"lock.json") and seal["payload"] == digest(payload)
        rows = read(payload)
        assert len(rows) == len({r["uid"] for r in rows}) == seal["n"] == inventory["platforms"][p]["val"]["official_queries"]
        releases[p], seals[p], diagnostics[p] = rows, digest(stamp), counts(rows)
    with ProcessPoolExecutor(14, initializer=init_worker) as executor:
        for p, rows in releases.items():
            labels = TABLE / "labels-offline" / f"{p}-val.json"
            roster = TABLE / "inputs" / f"{p}-val.json"
            assert digest(labels) == inventory["labels"][f"{p}-val"]
            assert digest(roster) == inventory["inputs"][f"{p}-val"]
            truth = {r["uid"]: r["box"] for r in read(labels)}
            rec = {r["uid"]: r["recording"] for r in read(roster)}
            assert truth.keys() == rec.keys() == {r["uid"] for r in rows}
            values[p] = list(executor.map(measure, ((p,row,truth[row["uid"]]) for row in rows), chunksize=12))
            recordings[p] = [rec[row["uid"]] for row in rows]
            print("Scored matched Val", p, len(rows), flush=True)
    diagnostics["pooled"] = counts([row for rows in releases.values() for row in rows])
    answer = aggregate(values, recordings)
    baseline = read(prev.RUN/"results.json")["metrics"]
    for kind, result in answer.items():
        for s in ("quad", "union"):
            assert result["scored"]["equivalent_attention"][s] == baseline[kind][s]["tuned"]
            assert result["oracle"]["equivalent"] == baseline[kind][s]["oracle"]
    write(RUN/"results.json", dict(metrics=answer, diagnostics=diagnostics, seals=seals, checkpoints=expected,
                                   exposure="previously exposed official Val", labels_after_freeze=True))
    write(RUN/"release-seal.json", dict(lock=read(RUN/"lock.json"), results=digest(RUN/"results.json"),
          code={p.name:digest(p) for p in HERE.glob("*.py")}, scorer=digest(Path(__file__)),
          predictions=seals, checkpoints=expected))


if __name__ == "__main__":
    main()
