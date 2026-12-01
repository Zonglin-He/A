"""Match the P4 inference entry against all evaluated min–max boxes without labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from p4_minmax_predict import HERE, predict
from panels import PLATFORMS, read_inputs
from run_p3 import BASE, init_worker

RUN = BASE.WORK / "runs/3eed-p4-pure-minmax-20261201"
PARENT = BASE.WORK / "runs/3eed-p4-evidence-constraints-20261201"


def check(pair):
    item, sealed = pair
    assert item["uid"] == sealed["uid"]
    actual = predict(item["frame"], item["answers"])
    assert actual == {"box": sealed["boxes"]["pure_minmax"]}, item["uid"]
    return int(actual["box"] is None)


def verify(workers):
    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    path = RUN / "seal.json"
    seal = BASE.read(path)
    results = BASE.read(HERE / "pure-minmax-results.json")
    old = BASE.read(PARENT / "seal.json")
    digest = BASE.digest(path)
    assert not seal["labels_read"] and not old["labels_read"]
    assert seal["protocol"]["parent"] == BASE.digest(PARENT / "seal.json")
    assert seal["protocol"]["code"] == BASE.digest(HERE / "pure_minmax.py")
    assert results["seal"] == digest and results["protocol"] == seal["protocol"]
    assert old["inputs"] == {p: pins[p] for p in PLATFORMS}
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            f = RUN / f"{p}.predictions.json"
            assert BASE.digest(f) == seal["payloads"][p]
            missing = list(pool.map(check, zip(inputs[p], BASE.read(f), strict=True), chunksize=12))
            panels[p] = dict(exact_replays=len(missing), missing_predictions=sum(missing),
                             sealed_payload_sha256=seal["payloads"][p])
            print(p, panels[p]["exact_replays"], "exact min–max P4 replays", flush=True)
    total = sum(x["exact_replays"] for x in panels.values())
    assert total == results["panels"]["3EED"]["n"] == 9694
    BASE.write(HERE / "p4-minmax-verification.json", dict(
        entry_sha256=BASE.digest(HERE / "p4_minmax_predict.py"), verifier_sha256=BASE.digest(Path(__file__)),
        prior_registry_sha256=seal["protocol"]["frozen_p4"], prediction_seal_sha256=digest,
        results_sha256=BASE.digest(HERE / "pure-minmax-results.json"), exact_replays=total,
        new_qwen_calls=0, labels_read=False, panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    verify(parser.parse_args().workers)
