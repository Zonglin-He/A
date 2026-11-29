"""Reuse the prior matched-bank, training, scoring and timing protocol."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "3eed_prior_depth_binding_20261129"
sys.path.append(str(PRIOR))
import depth_data as banks

RUN = banks.TABLE.parent / "3eed-ground-voxel-20261129"
ARMS = ("quantile_ground", "voxel_binding")
PROTOCOL = HERE / "PROTOCOL.json"
digest, read, write = banks.digest, banks.read, banks.write


def lock():
    baseline = banks.base_locked()
    receipt = read(banks.BASE / "release-seal.json")
    assert receipt["lock"] == digest(banks.BASE_LOCK)
    assert all(digest(banks.BASE / "models" / k / "model.safetensors") == h for k, h in receipt["checkpoints"].items())
    assert all(digest(banks.BASE / "predictions" / f"{p}.seal.json") == h for p, h in receipt["predictions"].items())
    pins = dict(protocol=digest(PROTOCOL), binding=digest(HERE / "binding.py"), adapter=digest(Path(__file__)),
                harness={name: digest(PRIOR / name) for name in ("depth_data.py", "run.py", "measure.py", "report.py")},
                baseline=digest(banks.BASE / "release-seal.json"), baseline_lock=digest(banks.BASE_LOCK),
                qwen_plan=baseline["qwen_plan"], inputs=baseline["input_manifests"])
    path = RUN / "lock.json"
    if path.is_file():
        assert read(path) == pins
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, pins)
    return pins


def candidate_view(frame, replies):
    from binding import prepared_pool

    return prepared_pool(frame, replies)[:3]


def source_worker(job):
    from binding import replace

    result = {}
    for arm in ARMS:
        # Install the estimator before train_case wraps it in the fixed source-view plane perturbation.
        with replace(arm), patch("extent_attention_entry.extent_pool", candidate_view):
            result[arm] = banks.train_case(job)
    return result


def setup():
    banks.RUN = RUN
    banks.ARMS = ARMS
    banks.ALL_ARMS = ("baseline", *ARMS)
    banks.PROTOCOL = PROTOCOL
    banks.lock = lock
    banks.source_worker = source_worker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("banks", "train", "predict", "score", "timing", "report"))
    p.add_argument("parts", nargs="*", metavar="SPLIT")
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    if any(part not in banks.PARTS for part in args.parts):
        p.error("splits must be one of: " + ", ".join(banks.PARTS))
    setup()
    if args.phase == "banks":
        banks.build(args.parts or banks.PARTS, args.workers)
    elif args.phase == "timing":
        from measure import run

        run()
    elif args.phase == "report":
        from export import report

        report()
    else:
        from run import predict, score, train

        {"train": lambda: train(ARMS), "predict": predict, "score": score}[args.phase]()


if __name__ == "__main__":
    main()
