"""Verify the stand-alone no-ground input path against every sealed D4 output."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from compare import RUN, base, d3, lock
from standalone_d4 import fallback, predict


def one(task):
    row, reply = task
    return fallback(None, "missing_input") if row["missing"] else predict(row["frame"], reply)


def main():
    sys.addaudithook(base.blind)
    lock()
    release = base.read(RUN / "release-seal.json")
    assert release["result"] == base.digest(RUN / "results.json")
    assert release["lock"] == base.digest(RUN / "lock.json")
    roster, _ = base.roster()
    replies, cached = base.replies(roster)
    assert cached == base.locked()["qwen"] and not any(cached["absent"].values())
    from qwen_cache import input_key

    counts = {}
    with ProcessPoolExecutor(8, initializer=d3.d2.init_worker, initargs=({},)) as pool:
        for p, values in roster.items():
            path = RUN / "predictions" / f"{p}.json"
            stamp = path.with_suffix(".seal.json")
            assert base.digest(stamp) == release["predictions"][p]
            assert base.read(stamp)["payload"] == base.digest(path)
            prior = base.read(path)
            jobs = ((r, None if r["missing"] else replies[input_key(r["frame"])]) for r in values)
            for actual, old, row in zip(pool.map(one, jobs, chunksize=16), prior, values, strict=True):
                assert old["uid"] == row["uid"]
                expected = {k: v for k, v in old["arms"]["D4"].items() if k != "marked_support"}
                assert actual == expected, (p, row["uid"])
            counts[p] = len(prior)
    here = Path(__file__).resolve().parent
    proof = dict(queries=counts, exact=True, model_calls=0, labels_read=False, ground_caches_read=False,
                 release=base.digest(RUN / "release-seal.json"),
                 code={n:base.digest(here / n) for n in ("standalone_d4.py", "replay_d4.py")})
    base.write(here / "standalone-replay.json", proof)
    print(proof, flush=True)


if __name__ == "__main__":
    main()
