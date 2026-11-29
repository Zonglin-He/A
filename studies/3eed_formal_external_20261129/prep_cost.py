"""Measure Lean's frozen source preparation stages without fitting its verifier."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from native import CORE, PLATFORMS, REPO, RUN, TABLE, digest, read, write

sys.path.append(str(REPO / "studies/3eed_lean_core_ablation_20261129"))
import core_run as lean
from qwen_cache import get_replies, input_key

KEY = lean.KEY


def measure_case(job, key):
    from param_calibration import pool
    import features

    clocks = [0., 0.]
    compute = features.candidate_view

    def timed_pool(*args, **kwargs):
        start = perf_counter()
        try:
            return pool(*args, key)[:3]
        finally:
            clocks[0] += perf_counter() - start

    def timed_features(*args, **kwargs):
        start = perf_counter()
        geometry_before = clocks[0]
        try:
            return compute(*args, **kwargs)
        finally:
            clocks[1] += perf_counter() - start - (clocks[0] - geometry_before)

    start = perf_counter()
    with patch("extent_attention_entry.extent_pool", timed_pool), patch.object(features, "candidate_view", timed_features):
        result = features.train_case(job)
    return dict(geometry=clocks[0], features=clocks[1], total=perf_counter()-start, views=len(result))


def run():
    inventory = read(TABLE / "inventory.json")
    pins = read(CORE / "release-seal.json")
    assert all(pins["lock"]["inputs"][f"{p}-train"] == inventory["inputs"][f"{p}-train"] for p in PLATFORMS)
    assert pins["lock"]["qwen_plan"] == digest(TABLE / "qwen/plan.json")
    lean.prev.width.parent.initialize_bank(True)
    import features

    def source_only(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, Path)):
            from os import fsdecode
            path = Path(fsdecode(args[0]))
            if ("labels-offline" in path.parts and "-val" in path.stem) or path.name=="meta_info.json":
                raise PermissionError(path)

    sys.addaudithook(source_only)
    report = {}
    parts = tuple(f"{p}-train" for p in PLATFORMS)
    cache, sources = get_replies(parts)
    with TemporaryDirectory(prefix="cost-", dir=RUN) as scratch:
        features.RUN = Path(scratch)
        (features.RUN / "scratch").mkdir()
        for p, part in zip(PLATFORMS, parts, strict=True):
            notes = [read(TABLE / "qwen" / part / name) for name in sources[part]]
            qwen = dict(recorded_seconds=sum(x["seconds"] for x in notes),
                        fresh_keys=sum(len(x["keys"]) for x in notes), shards=len(notes),
                        counts=read(TABLE / "qwen/plan.json")["parts"][part]["counts"])
            original = TABLE / "inputs" / f"{part}.json"
            annotations = TABLE / "labels-offline" / f"{part}.json"
            assert digest(original) == inventory["inputs"][part]
            assert digest(annotations) == inventory["labels"][part]
            rows = read(original)
            truth = {item["uid"]: item["box"] for item in read(annotations)}
            assert len(rows) == len(truth)
            jobs = ((row, None if row["missing"] else cache[input_key(row["frame"])], truth[row["uid"]]) for row in rows)
            start = perf_counter()
            with ProcessPoolExecutor(6) as pool:
                measurements = list(pool.map(partial(measure_case, key=KEY), jobs, chunksize=6))
            elapsed = perf_counter() - start
            report[p] = dict(qwen=qwen, queries=len(measurements), cpu_stage_wall_seconds=elapsed,
                            worker_seconds={k: sum(x[k] for x in measurements) for k in ("geometry","features","total")},
                            views=sum(x["views"] for x in measurements))
            print(p, report[p], flush=True)
            write(RUN / "prep-cost.json", dict(settings=KEY, workers=6, measured=report,
                  scope="Source train and calibration, five offline views each. Worker seconds overlap across workers. "
                        "No bank writes or weight update. Historical cache without timing contributes no recorded seconds."))


if __name__ == "__main__":
    run()
