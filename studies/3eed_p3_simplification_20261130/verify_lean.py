"""Verify that the concise inference entry reproduces the complete dev result."""
from concurrent.futures import ProcessPoolExecutor
import sys

from combined_p3 import HERE
from evaluate_combined import ARMS, BASE, OUT, init_worker, plan
from lean_p3 import predict
from panels import PLATFORMS, read_inputs


def check(task):
    item, expected = task
    assert item["uid"] == expected["uid"]
    obtained = predict(item["frame"], item["answers"])
    if obtained != {"box": expected["boxes"][ARMS[4]]}:
        raise ValueError(f"Standalone Lean P3 disagrees with sealed experiment: {item['uid']}")
    return int(obtained["box"] is None)


def run():
    sys.addaudithook(BASE.blind)
    inputs, _ = read_inputs()
    seal = BASE.read(OUT / "seal.json")
    assert not seal["labels_read"] and seal["protocol"] == plan()
    counts = {}
    with ProcessPoolExecutor(10, initializer=init_worker) as pool:
        for p in PLATFORMS:
            file = OUT / f"{p}.predictions.json"
            assert BASE.digest(file) == seal["panels"][p]
            rows = list(pool.map(check, zip(inputs[p], BASE.read(file), strict=True), chunksize=12))
            counts[p] = {"exact_replays": len(rows), "missing_boxes": sum(rows)}
            print(p, counts[p], flush=True)
    BASE.write(HERE / "lean-verification.json", dict(panels=counts,
        entry_sha256=BASE.digest(HERE / "lean_p3.py"), source_sha256=BASE.digest(HERE / "verify_lean.py"),
        sealed_results_sha256=BASE.digest(OUT / "seal.json"), labels_read=False, qwen_calls=0))


if __name__ == "__main__":
    run()
