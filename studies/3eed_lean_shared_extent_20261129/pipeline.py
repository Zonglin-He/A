"""Run the matched four-source Lean Shared Extent experiment."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "3eed_prior_depth_binding_20261129"
sys.path.append(str(PRIOR))
import depth_data as archive

RUN = archive.TABLE.parent / "3eed-lean-shared-extent-20261129"
PROTOCOL = HERE / "PROTOCOL.json"
ARM = "lean"
digest, read, write = archive.digest, archive.read, archive.write
initialize = archive.initialize


def lock():
    baseline = archive.base_locked()
    ref = read(archive.BASE / "release-seal.json")
    assert ref["lock"] == digest(archive.BASE_LOCK)
    assert all(digest(archive.BASE/"models"/m/"model.safetensors")==h for m,h in ref["checkpoints"].items())
    pins = dict(protocol=digest(PROTOCOL), generator=digest(HERE / "lean.py"), runner=digest(Path(__file__)),
                harness={n: digest(PRIOR / n) for n in ("depth_data.py", "binding.py", "run.py")},
                baseline=digest(archive.BASE / "release-seal.json"), baseline_lock=digest(archive.BASE_LOCK),
                qwen_plan=baseline["qwen_plan"], inputs=baseline["input_manifests"])
    f = RUN / "lock.json"
    if f.is_file():
        assert read(f) == pins
    else:
        RUN.mkdir(parents=True, exist_ok=True)
        write(f, pins)
    return pins


def initialize_bank(source):
    initialize(source)
    import features
    from lean import CAP

    features.CAP = CAP


def geometry(frame, replies):
    from lean import pool

    return pool(frame, replies)[:3]


def source_worker(job):
    with patch("extent_attention_entry.extent_pool", geometry):
        return {ARM: archive.train_case(job)}


def target_worker(job):
    from extent_core import describe_pool
    from lean import pool

    row, replies = job
    if replies is None:
        boxes, context, meta, counts = [None], None, {"readout": "missing_input"}, {}
    else:
        boxes, context, meta, counts = pool(row["frame"], replies, audit=True)
    x, e, valid = archive.empty()
    n = len(boxes)
    valid[:n] = True
    if n > 1:
        x[:n], e[:n,:n] = describe_pool(context, boxes, False)
    return {ARM: [(dict(boxes=boxes, route=meta["readout"], counts=counts), (x,e,valid))]}


def setup():
    archive.RUN = RUN
    archive.PROTOCOL = PROTOCOL
    archive.ARMS = (ARM,)
    archive.ALL_ARMS = ("baseline", ARM)
    archive.lock = lock
    archive.initialize = initialize_bank
    archive.source_worker = source_worker
    archive.val_worker = target_worker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("banks", "train", "predict", "score"))
    p.add_argument("parts", nargs="*", metavar="SPLIT")
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    if any(v not in archive.PARTS for v in args.parts):
        p.error("splits must be one of " + ", ".join(archive.PARTS))
    setup()
    if args.phase == "banks":
        archive.build(args.parts or archive.PARTS, args.workers)
    else:
        from run import predict, score, train

        {"train": lambda: train((ARM,)), "predict": predict, "score": score}[args.phase]()


if __name__ == "__main__":
    main()
