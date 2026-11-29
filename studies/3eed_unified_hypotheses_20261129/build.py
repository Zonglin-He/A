"""Replay cached Qwen, verify the equivalent refactor, and build the three study banks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"3eed_table2_extent_20261129"))
from common import PLATFORMS, RUN as TABLE, digest, pieces, read, write
from features import bank as sealed_bank, configure_features, empty, train_case
from predict_table import blind
from qwen_cache import NAMES, get_replies, input_key

RUN = TABLE.parent/"3eed-unified-hypotheses-20261129"
CONFIG = HERE/"PROTOCOL.json"
ARMS = {
    "unified": dict(tree=False, protected=True),
    "tree_protected": dict(tree=True, protected=True),
    "four_direct": dict(tree=False, protected=False),
    "tree_direct": dict(tree=True, protected=False),
}
NEW = tuple(k for k in ARMS if k != "unified")
FIELDS = ("nodes", "edges", "valid")
BLOCK = 64


def bank_root(part):
    return RUN/"banks"/part


def initialize(source):
    configure_features(source)
    if not source:
        sys.addaudithook(blind)


def case(f, replies, options):
    from extent_core import describe_pool
    from unified import pool

    start = perf_counter()
    boxes, context, base, counts = pool(f, replies, **options)
    elapsed = perf_counter() - start
    x, e, valid = empty()
    n = len(boxes)
    assert 1 <= n <= len(valid), n
    valid[:n] = True
    if n > 1:
        x[:n], e[:n, :n] = describe_pool(context, boxes, False)
    row = dict(pool=boxes, route=base["readout"], counts=counts, seconds=elapsed)
    return row, (x, e, valid)


def val_worker(job):
    row, replies = job
    return {arm:case(row["frame"], replies, kwargs) for arm, kwargs in ARMS.items()}


def source_worker(job):
    from unified import pool

    def adapted(frame, replies, options):
        return pool(frame, replies, **options)[:3]

    arms = {}
    for arm in NEW:
        with patch("extent_attention_entry.extent_pool", partial(adapted, options=ARMS[arm])):
            arms[arm] = train_case(job)
    return arms


def code_pins():
    return {f.name:digest(f) for f in (CONFIG, HERE/"unified.py", HERE/"hierarchy.py", Path(__file__))}


def build(part, workers):
    source = part.endswith("-train")
    repository = read(TABLE/"inventory.json")
    inputs = TABLE/"inputs"/f"{part}.json"
    assert digest(inputs) == repository["inputs"][part]
    labels_path = TABLE/"labels-offline"/f"{part}.json"
    labels = {}
    if source:
        assert part == "waymo-train" and digest(labels_path) == repository["labels"][part]
        labels = {row["uid"]:row["box"] for row in read(labels_path)}
    plans = read(inputs)
    replies, _ = get_replies(NAMES)
    baseline = () if source else sealed_bank(part)
    old_batches = iter(baseline)
    directory = bank_root(part)
    directory.mkdir(parents=True, exist_ok=True)
    pins = code_pins()
    locked = digest(TABLE/"banks"/part/"seal.json")
    summary = Counter()
    proofs = {}
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(source,)) as workers:
        for i, block in pieces(plans, BLOCK):
            old = None if source else next(old_batches)
            receipt = directory/f"{i:05d}.seal.json"
            if receipt.is_file():
                value = read(receipt)
                assert value["code"] == pins and value["old_bank"] == locked
                assert all(digest(directory/name) == h for name,h in value["files"].items())
                summary.update(value["counts"])
                proofs[receipt.name] = digest(receipt)
                continue
            jobs = [(r, replies[input_key(r["frame"])]) for r in block]
            if source:
                jobs = [(r, reply, labels[r["uid"]]) for r,reply in jobs]
            results = list(workers.map(source_worker if source else val_worker, jobs, chunksize=3))
            arms = NEW if source else tuple(ARMS)
            fields = (*FIELDS, "labels") if source else FIELDS
            meta, arrays, counts = {}, {}, Counter()
            for arm in arms:
                values = [x[arm] for x in results]
                if source:
                    values = [v for batch in values for v in batch]
                rows, tensors = zip(*values, strict=True)
                meta[arm] = rows
                arrays.update({f"{arm}_{name}":np.stack(entries) for name,entries in
                               zip(fields, zip(*tensors, strict=True), strict=True)})
                if old is not None and arm == "unified":
                    old_rows, old_arrays = old
                    for plan,new,prev in zip(block,rows,old_rows,strict=True):
                        assert plan["uid"]==prev["uid"]
                        assert new["pool"] == prev["pool"] and new["route"] == prev["route"], (
                            plan["uid"], new["route"], prev["route"], new["pool"], prev["pool"])
                        counts["ordered_pool_exact"] += 1
                    for name in fields:
                        np.testing.assert_array_equal(arrays[f"{arm}_{name}"], old_arrays[name])
                    counts["exact_feature_queries"] += len(block)
            t = directory/f"{i:05d}.npz"
            with t.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream, **arrays)
            t.with_suffix(".tmp").replace(t)
            m = directory/f"{i:05d}.json"
            write(m, dict(uids=[r["uid"] for r in block], rows=meta))
            write(receipt, dict(code=pins, old_bank=locked, counts=dict(counts),
                        files={p.name:digest(p) for p in (t,m)}))
            summary.update(counts)
            proofs[receipt.name] = digest(receipt)
            if i % (10*BLOCK) == 0 or i+len(block) == len(plans):
                print(part, i+len(block), "/", len(plans), flush=True)
    write(directory/"seal.json",dict(code=pins, old_bank=locked, official_inputs=digest(inputs),
          labels_read=source, n=len(plans), counts=dict(summary), shards=proofs))


def batches(part):
    directory=bank_root(part)
    seal=read(directory/"seal.json")
    assert seal["code"] == code_pins() and seal["old_bank"] == digest(TABLE/"banks"/part/"seal.json")
    for name,h in seal["shards"].items():
        stamp=directory/name
        assert digest(stamp)==h
        info=read(stamp)
        assert all(digest(directory/f)==sha for f,sha in info["files"].items())
        meta=directory/name.replace(".seal.json",".json")
        array=meta.with_suffix(".npz")
        with np.load(array,allow_pickle=False) as values:
            yield read(meta),dict(values)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=("waymo-train", *(p+"-val" for p in PLATFORMS)))
    ap.add_argument("--workers",type=int,default=12)
    args=ap.parse_args()
    configure_features(True)
    for part in args.parts:
        build(part,args.workers)
