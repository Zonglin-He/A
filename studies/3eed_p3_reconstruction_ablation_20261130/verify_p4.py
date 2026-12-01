"""Compare the P4 inference entry with the sealed two-yaw ablation, without labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from p4_predict import predict
from run_p3 import BASE, init_worker
from panels import PLATFORMS, read_inputs

HERE = Path(__file__).resolve().parent
OUT = BASE.WORK / "runs/3eed-p3-reconstruction-ablation-20261130"


def check(pair):
    item, expected = pair
    assert item["uid"] == expected["uid"]
    box = predict(item["frame"], item["answers"])["box"]
    assert box == expected["boxes"]["joint_two"], item["uid"]
    attempts, _, calls, rays = expected["trace"]["joint_two"]
    assert attempts <= 2 and attempts == calls and rays == 0
    return int(box is None)


def verify(workers):
    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    seal_file = OUT / "seal.json"
    digest = BASE.digest(seal_file)
    seal = BASE.read(seal_file)
    assert not seal["labels_read"] and seal["inputs"] == {p: pins[p] for p in PLATFORMS}
    for name, expected in seal["protocol"]["code"].items():
        assert BASE.digest(HERE / name) == expected
    for evidence in ("results.json", "timing.json"):
        record = BASE.read(HERE / evidence)
        assert record["seal"] == digest and record["protocol"] == seal["protocol"]
    panels = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for platform in PLATFORMS:
            path = OUT / f"{platform}.predictions.json"
            assert BASE.digest(path) == seal["payloads"][platform]
            expected = BASE.read(path)
            missing = list(pool.map(check, zip(inputs[platform], expected, strict=True), chunksize=12))
            panels[platform] = dict(queries=len(expected), exact_replays=len(missing), missing_predictions=sum(missing),
                                    sealed_payload_sha256=BASE.digest(path))
            print(platform, len(missing), "exact P4 replays", flush=True)
    assert sum(p["queries"] for p in panels.values()) == 9694
    BASE.write(HERE / "p4-verification.json", dict(
        entry_sha256=BASE.digest(HERE / "p4_predict.py"), verifier_sha256=BASE.digest(Path(__file__)),
        prediction_seal_sha256=digest, results_sha256=BASE.digest(HERE / "results.json"),
        timing_sha256=BASE.digest(HERE / "timing.json"), exact_replays=9694, new_qwen_calls=0,
        labels_read=False, panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    verify(parser.parse_args().workers)
