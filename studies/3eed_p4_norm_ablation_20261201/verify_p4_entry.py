"""Verify the P4 entry against every sealed unweighted, unregularized prediction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from p4_predict import predict
from norm_ablation import BASE, HERE, OUT, PLATFORMS, init_worker, read_inputs


def compare(pair):
    item, archived = pair
    assert item["uid"] == archived["uid"]
    box = predict(item["frame"], item["answers"])["box"]
    assert box == archived["boxes"]["plain_no_center"], item["uid"]
    return int(box is None)


def verify(workers):
    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    seal_path = OUT / "seal.json"
    seal = BASE.read(seal_path)
    results_path = HERE / "results.json"
    results = BASE.read(results_path)
    assert not seal["labels_read"] and seal["inputs"] == {p: pins[p] for p in PLATFORMS}
    assert results["seal"] == BASE.digest(seal_path) and results["protocol"] == seal["protocol"]
    assert BASE.digest(HERE / "norm_ablation.py") == seal["protocol"]["code"]["norm_ablation.py"]

    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for platform in PLATFORMS:
            payload = OUT / f"{platform}.predictions.json"
            assert BASE.digest(payload) == seal["payloads"][platform]
            jobs = zip(inputs[platform], BASE.read(payload), strict=True)
            missing = list(pool.map(compare, jobs, chunksize=12))
            panels[platform] = dict(exact_replays=len(missing), missing_predictions=sum(missing),
                                    sealed_payload_sha256=seal["payloads"][platform])
            print(platform, len(missing), "exact replays", flush=True)
    total = sum(p["exact_replays"] for p in panels.values())
    assert total == results["panels"]["3EED"]["n"] == 9694
    assert sum(p["missing_predictions"] for p in panels.values()) == 209
    BASE.write(HERE / "p4-verification.json", dict(
        entry_sha256=BASE.digest(HERE / "p4_predict.py"),
        verifier_sha256=BASE.digest(Path(__file__)),
        theory_variant="plain_no_center",
        prediction_seal_sha256=BASE.digest(seal_path),
        results_sha256=BASE.digest(results_path),
        archived_weighted_registry_sha256=seal["protocol"]["registry"],
        exact_replays=total, qwen_calls=0, labels_read=False, panels=panels))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=12)
    verify(cli.parse_args().workers)
