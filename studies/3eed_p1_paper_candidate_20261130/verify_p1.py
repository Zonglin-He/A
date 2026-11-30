"""Verify the standalone candidate against all freeze inputs without base predictions in inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from p1_predict import HERE, predict, predict_set
from mechanism_inputs import init_worker
from panels import read_inputs
from run_p_diagnosis import BASE, QP

ARCHIVE = BASE.WORK / "runs/3eed-semantic-boundary-20261130/no-top-robustness"


def check(task):
    item, sealed, qp = task
    assert item["uid"] == sealed["uid"] == qp["uid"]
    actual = predict_set(item["frame"], item["answers"])
    expected = {k: v["no top"] for k, v in sealed["boxes"].items()}
    if actual["boxes"] != expected:
        mismatch = [k for k in expected if actual["boxes"][k] != expected[k]]
        raise ValueError(f"Frozen P1 output differs on {item['uid']} at {mismatch}")
    assert actual["support"] == qp["support"] and actual["support_digest"] == qp["support_digest"]
    return len(expected), bool(actual["support"])


def verify(workers):
    import sys

    sys.addaudithook(BASE.blind)
    inputs, pins = read_inputs()
    receipt = BASE.read(ARCHIVE / "seal.json")
    original = BASE.read(QP / "predictions.seal.json")
    assert not receipt["labels_read"]
    result = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for panel, items in inputs.items():
            name = f"{panel}.predictions.json"
            path = ARCHIVE / name
            orig = QP / name
            assert BASE.digest(path) == receipt["panels"][panel]
            assert BASE.digest(orig) == original["panels"][panel]["payload"]
            archived, legacy = BASE.read(path), BASE.read(orig)
            assert predict(items[0]["frame"], items[0]["answers"]) == {"box": archived[0]["boxes"]["1.0"]["no top"]}
            pairs = list(pool.map(check, zip(items, archived, legacy, strict=True), chunksize=10))
            result[panel] = dict(queries=len(pairs), exact_predictions=sum(n for n, _ in pairs),
                                 nonempty_support=sum(available for _, available in pairs),
                                 reference_sha256=receipt["panels"][panel])
            print(panel, result[panel], flush=True)
    BASE.write(HERE / "freeze-verification.json", dict(
        archive_sha256=BASE.digest(ARCHIVE / "seal.json"), entry_sha256=BASE.digest(HERE / "p1_predict.py"),
        verifier_sha256=BASE.digest(HERE / "verify_p1.py"), input_receipts=pins, panels=result,
        labels_read=False, qwen_calls=0))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--workers", type=int, default=8)
    verify(args.parse_args().workers)
