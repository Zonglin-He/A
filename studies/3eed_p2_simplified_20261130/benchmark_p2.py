"""Paired CPU geometry timing for two cached-Qwen inference entries."""
from hashlib import sha256
import sys
from time import process_time_ns

import numpy as np

from p2_predict import HERE, predict
from run_p2 import BASE, OUT, read_inputs

sys.path.insert(0, str(HERE.parent / "3eed_p1_paper_candidate_20261130"))
from p1_predict import predict as predict_p1


def measure():
    sys.addaudithook(BASE.blind)
    panels, _ = read_inputs()
    entries = {"P1": predict_p1, "P2": predict}
    timing = {}
    for panel, items in panels.items():
        file = OUT / f"{panel}.predictions.json"
        assert BASE.digest(file) == BASE.read(OUT / "seal.json")["panels"][panel]
        expected = {r["uid"]: r["boxes"] for r in BASE.read(file)}
        ranked = sorted(items, key=lambda q: sha256(q["uid"].encode()).hexdigest())
        for item in ranked[:2]:
            for entry in entries.values():
                entry(item["frame"], item["answers"])
        timings = []
        for i, q in enumerate(ranked[2:34]):
            order = list(entries)
            if i % 2:
                order.reverse()
            row = {}
            for name in order:
                t0 = process_time_ns()
                actual = entries[name](q["frame"], q["answers"])
                row[name] = (process_time_ns() - t0) / 1e6
                assert actual["box"] == expected[q["uid"]][f"{name}@1.0"]
            timings.append(row)
        timing[panel] = timings
    timing["all"] = [r for group in timing.values() for r in group]
    results = {}
    for panel, rows in timing.items():
        results[panel] = dict(n=len(rows), cpu_ms={
            name: dict(median=float(np.median([r[name] for r in rows])),
                       mean=float(np.mean([r[name] for r in rows])))
            for name in entries})
    BASE.write(HERE / "timing-results.json", dict(nominal_only=True, warm_cache=True, labels_read=False,
        entry_cpu_time="process CPU milliseconds with one BLAS thread, includes reading and preprocessing LiDAR",
        verification_sha256=BASE.digest(OUT / "seal.json"), results=results))
    print(results["all"], flush=True)


if __name__ == "__main__":
    measure()
