"""Replay the public P3 inference entry against all nominal sealed boxes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from p3_predict import HERE, predict
from run_p3 import BASE, OUT, read_inputs
from mechanism_inputs import init_worker


def check(pair):
    item, expected = pair
    assert item["uid"] == expected["uid"]
    actual = predict(item["frame"], item["answers"])
    if actual != {"box": expected["boxes"]["P3"]}:
        raise ValueError(f"P3 standalone prediction does not reproduce {item['uid']}")
    return actual["box"] is None


def verify(workers):
    sys.addaudithook(BASE.blind)
    panels, inputs = read_inputs()
    seal_file = OUT / "seal.json"
    seal = BASE.read(seal_file)
    metrics = BASE.read(HERE / "results.json")
    assert not seal["labels_read"] and seal["inputs"] == inputs
    assert seal["plan"] == metrics["protocol"] and metrics["seal_sha256"] == BASE.digest(seal_file)

    entry = BASE.digest(HERE / "p3_predict.py")
    shared = BASE.digest(HERE.parent / "3eed_p2_simplified_20261130" / "p2_predict.py")
    assert entry == seal["plan"]["code"]["p3_predict.py"]
    assert shared == seal["plan"]["code"]["p2_predict.py"]

    counts = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for panel, cases in panels.items():
            file = OUT / f"{panel}.predictions.json"
            digest = BASE.digest(file)
            assert digest == seal["panels"][panel]
            pairs = zip(cases, BASE.read(file), strict=True)
            missing = list(pool.map(check, pairs, chunksize=12))
            counts[panel] = dict(queries=len(cases), exact_replays=len(missing),
                                 missing_predictions=sum(missing), predictions_sha256=digest)
            print(panel, counts[panel], flush=True)
    totals = sum(row["exact_replays"] for row in counts.values())
    BASE.write(HERE / "freeze-verification.json", dict(
        entry_sha256=entry, shared_geometry_sha256=shared, verifier_sha256=BASE.digest(Path(__file__)),
        accuracy_results_sha256=BASE.digest(HERE / "results.json"), archived_seal_sha256=BASE.digest(seal_file),
        exact_replays=totals, prior_factor=1.0, labels_read=False, new_qwen_calls=0, panels=counts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    verify(cli.parse_args().workers)
