"""Measure cached-Qwen CPU time for the combined standalone entries."""
from functools import partial
from hashlib import sha256
import sys
from time import process_time_ns

import numpy as np

from combined_p3 import HERE, predict
from evaluate_combined import ARMS, BASE, OUT
from p3_predict import predict as predict_p3
from lean_p3 import predict as predict_lean
from panels import PLATFORMS, read_inputs


def measure():
    sys.addaudithook(BASE.blind)
    inputs, _ = read_inputs()
    seal = BASE.read(OUT / "seal.json")
    assert not seal["labels_read"]
    entries = {"P3": predict_p3, ARMS[2]: predict, ARMS[3]: partial(predict, two_yaws=True), ARMS[4]: predict_lean}
    timings = {}
    for p in PLATFORMS:
        path = OUT / f"{p}.predictions.json"
        assert BASE.digest(path) == seal["panels"][p]
        expected = {r["uid"]: r["boxes"] for r in BASE.read(path)}
        items = sorted(inputs[p], key=lambda r: sha256(r["uid"].encode()).hexdigest())
        for e in entries.values():
            for item in items[:2]:
                e(item["frame"], item["answers"])
        rows = []
        for i, item in enumerate(items[2:62]):
            order = list(entries)
            order = order[i % len(order):] + order[:i % len(order)]
            row = {}
            for label in order:
                t0 = process_time_ns()
                value = entries[label](item["frame"], item["answers"])
                row[label] = (process_time_ns() - t0) / 1e6
                assert value == {"box": expected[item["uid"]][label]}
            rows.append(row)
        timings[p] = rows
    timings["all"] = [row for p in PLATFORMS for row in timings[p]]
    results = {p: dict(n=len(rows), median_ms={a: float(np.median([r[a] for r in rows])) for a in entries},
                       mean_ms={a: float(np.mean([r[a] for r in rows])) for a in entries})
               for p, rows in timings.items()}
    BASE.write(HERE / "timing-results.json", dict(results=results, prior_factor=1.0,
        cpu_process_ms=True, one_blas_thread=True, warm_cache=True, qwen_calls=0, labels_read=False,
        predictions=BASE.digest(OUT / "seal.json"), source_sha256=BASE.digest(HERE / "benchmark.py")))
    print(results["all"], flush=True)


if __name__ == "__main__":
    measure()
