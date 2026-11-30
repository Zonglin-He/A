"""Aggregate paired text-mismatch controls from the sealed study's scored queries."""
import json

import numpy as np

from evaluate import HERE, RUN, base, d3


def build():
    results = base.read(RUN / "results.json")
    assert results["language_seal"] == base.digest(RUN / "language.seal.json")
    full, _ = base.roster()
    rows = {p: base.read(RUN / f"{p}.scores.json") for p in full}
    record = {p: {r["uid"]: r["recording"] for r in roster} for p, roster in full.items()}
    pooled = [r for group in rows.values() for r in group]
    recoverable = [r for r in pooled if r["k"] and not r["candidate_hits"][0] and max(r["candidate_hits"]) > 0]
    unrepresented = [r for r in pooled if r["k"] and r["roi_gt"] and max(r["candidate_hits"]) == 0]

    def difference(method, source):
        data, groups = {}, {}
        for p, batch in rows.items():
            valid = [r for r in batch if method in r[source] and method + "-shuffled" in r[source]]
            groups[p] = [record[p][r["uid"]] for r in valid]
            data[p] = {
                "TF2": np.array([r[source][method] for r in valid]),
                "historical_F": np.array([r[source][method + "-shuffled"] for r in valid]),
            }
        deltas = np.concatenate([v["TF2"] - v["historical_F"] for v in data.values()])
        return dict(n=len(deltas), delta_pp=float(100 * deltas.mean()),
                    paired_95ci_pp=d3.previous.paired(data, groups)["pooled"]["miou"])

    results["text_controls"] = {
        "official_miou_true_minus_shuffled": {a: difference(a, "official") for a in ("E1", "E3")},
        "point_auroc_true_minus_shuffled": difference("E3", "point_auroc"),
        "recoverable_by_k3": {
            "n": len(recoverable),
            "with_any_target_return": {a: sum(r["support"][a][1] > 0 for r in recoverable)
                                       for a in results["results"]["pooled"]["support"]},
        },
        "baseline_misses_outside_k3": {
            "n": len(unrepresented), "e3_with_any_target_return": sum(r["support"]["E3"][1] > 0 for r in unrepresented),
        },
    }
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(results["text_controls"])


if __name__ == "__main__":
    build()
