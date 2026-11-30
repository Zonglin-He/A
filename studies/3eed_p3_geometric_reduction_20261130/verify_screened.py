"""Verify the pose screen and compare cached-input execution time on matched queries."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys
from time import process_time_ns

import numpy as np

from screened_yaw import readout
from evaluate_joint import OUT, BASE, plan, init_worker
from reduced_p3 import HERE, BASELINE
from lean_p3 import predict as lean_predict
from panels import PLATFORMS, read_inputs

KEY = "bounded fit at projected yaw"


def check(task):
    item, frozen = task
    assert item["uid"] == frozen["uid"]
    output, fits, fallback = readout(item["frame"], item["answers"])
    assert output == {"box": frozen["boxes"][KEY]}
    return fits, fallback


def run():
    sys.addaudithook(BASE.blind)
    seal = BASE.read(OUT / "seal.json")
    assert not seal["labels_read"] and seal["protocol"] == plan()
    inputs, _ = read_inputs()
    counts = {}
    samples = []
    with ProcessPoolExecutor(10, initializer=init_worker) as pool:
        for p in PLATFORMS:
            fname = OUT / f"{p}.predictions.json"
            assert BASE.digest(fname) == seal["bank"][p]
            references = BASE.read(fname)
            rows = list(pool.map(check, zip(inputs[p], references, strict=True), chunksize=12))
            counts[p] = dict(n=len(rows), num_bounded_calls=sum(a[0] for a in rows), fallback_count=sum(a[1] for a in rows),
                             over_one_bounded_call=sum(a[0] > 1 for a in rows), zero_bounded_calls=sum(a[0] == 0 for a in rows))
            order = sorted(range(len(references)), key=lambda i: sha256(references[i]["uid"].encode()).hexdigest())
            samples.extend((inputs[p][i], references[i]) for i in order[:60])
    timing = {BASELINE: [], KEY: []}
    for i, (r, expected) in enumerate(samples):
        order = [(BASELINE, lean_predict), (KEY, lambda x, y: readout(x, y)[0])]
        if i % 2:
            order.reverse()
        for name, predict in order:
            t = process_time_ns()
            found = predict(r["frame"], r["answers"])
            timing[name].append((process_time_ns() - t) / 1e6)
            assert found == {"box": expected["boxes"][name]}
    results = dict(exact=counts, timing={a: dict(n=len(v), median_cpu_ms=float(np.median(v)),
                    mean_cpu_ms=float(np.mean(v))) for a, v in timing.items()},
                   source=BASE.digest(HERE / "screened_yaw.py"), verify_code=BASE.digest(HERE / "verify_screened.py"),
                   source_predictions=BASE.digest(OUT / "seal.json"), qwen_calls=0, labels_read=False)
    BASE.write(HERE / "screening-verification.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    run()
