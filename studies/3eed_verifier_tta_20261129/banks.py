"""Build sealed, label-separated tensors and independent ray observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch

from observations import HERE, ROOT, RUN, VERIFIER_RUN, V2_SOURCE, digest, read, runtime, s5_case, write
from eval_minimal_verifier import dev_jobs, mono_jobs
from cache_mono import guard
from source import WAYMO
import source_features as old

FIELDS = ("nodes", "edges", "valid", "perturbed")


def code(names=("PROTOCOL_ZH.md", "observations.py", "banks.py")):
    return {name: digest(HERE/name) for name in names}


def source_only():
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, Path)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if (path.is_relative_to(ROOT/"runs") and not path.is_relative_to(V2_SOURCE) and not path.is_relative_to(RUN)
                and not path.is_relative_to(VERIFIER_RUN/"source")):
            raise PermissionError(f"Non-source run denied: {path}")
        if path.is_relative_to(ROOT/"assets/data") and not path.is_relative_to(WAYMO):
            raise PermissionError(f"Non-Waymo inputs denied: {path}")
        if path.is_relative_to(ROOT/"assets/archives") or path.is_relative_to(ROOT/"assets/wildrefer-source"):
            raise PermissionError(f"External dataset denied: {path}")
    sys.addaudithook(audit)


def configure():
    runtime()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    RUN.mkdir(parents=True, exist_ok=True)


def waymo_case(job):
    frame, replies = job
    assert frame["target"] == "waymo"
    uid = frame["uid"]
    points = np.load(frame["points"], allow_pickle=False)
    points = points[np.isfinite(points[:, :3]).all(1)]
    band = old.target_band(frame, replies, points)
    rng = np.random.default_rng(int(old.order(uid+"|degrade")[:16], 16))
    out = []

    def add(f, r, mode, shift=0.):
        case, tensors = s5_case(f, r, ground_shift=shift)
        out.append((dict(case, uid=uid, mode=mode), tensors))

    add(frame, replies, 0)
    with TemporaryDirectory(prefix="waymo-", dir=RUN/"scratch") as folder:
        for index in range(4):
            mode = rng.choice(old.VIEW_NAMES[1:], p=old.PROBABILITIES)
            cloud, shift = old.perturbed(points, band, rng, mode)
            path = Path(folder)/f"{index}.npy"
            np.save(path, cloud, allow_pickle=False)
            add(dict(frame, points=str(path)), old.perturbed_reply(replies, rng), old.VIEW_NAMES.index(mode), shift)
    return out


def held_case(job):
    case, record, _ = job
    frame, replies = record["frame"], record["raw"]
    scene, tensors = s5_case(frame, replies, case["base"] if case is not None else None)
    return [(dict(scene, uid=frame["uid"], target=record["target"]), tensors)]


def materialize(name, jobs, worker, pins, workers=10):
    paths = RUN/f"{name}-geometry-private.json", RUN/f"{name}-tensors.npz"
    started = perf_counter()
    rows, tensors = [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, group in enumerate(pool.map(worker, jobs, chunksize=3), 1):
            for row, data in group:
                rows.append(row)
                tensors.append(data)
            if i % 96 == 0 or i == len(jobs):
                print("Independent observation bank", name, i, "/", len(jobs), flush=True)
    write(paths[0], rows)
    with paths[1].with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **dict(zip(FIELDS, map(np.stack, zip(*tensors, strict=True)), strict=True)))
    paths[1].with_suffix(".tmp").replace(paths[1])
    write(RUN/f"{name}-bank-seal.json", dict(n=len(rows), inputs=pins, code=code(),
          files={p.name: digest(p) for p in paths}, seconds=perf_counter()-started))


def waymo():
    source_only()
    configure()
    (RUN/"scratch").mkdir(exist_ok=True)
    roster = V2_SOURCE/"val-rows-private.json"
    provenance = V2_SOURCE/"roster-seal.json"
    decode = V2_SOURCE/"qwen-seal.json"
    assert digest(roster) == read(provenance)["population"]["val"]["bank"]
    checksum = read(decode)
    assert checksum["source_only"] and checksum["roster"] == digest(provenance)
    records = read(roster)
    rows = [{"uid": r["uid"], "frame": r["frame"]} for r in records]
    seen, jobs = {}, []
    for i in range(0, len(rows), 96):
        jobs.extend((row["frame"], replies) for row, replies in old.verified_batches("val", rows[i:i+96], i, seen))
    assert len(jobs) == 768 and all(checksum["checksums"][p] == s for p, s in seen.items())
    materialize("waymo", jobs, waymo_case, dict(roster=digest(roster), replies=digest(decode)))


def target():
    sys.addaudithook(guard)
    configure()
    plan = RUN/"calibration-lock.json"
    assert read(plan)["source_only"] and read(plan)["code"]["PROTOCOL_ZH.md"] == digest(HERE/"PROTOCOL_ZH.md")
    for name, (jobs, pins) in (("development", dev_jobs()), ("mono", mono_jobs())):
        expected = VERIFIER_RUN/"passed-stack"/f"{name}-seal.json"
        materialize(name, jobs, held_case, dict(cached_inputs=pins, calibration=digest(plan),
                                                frozen_reference=digest(expected)))


def load(name, tensors=True):
    stamp = read(RUN/f"{name}-bank-seal.json")
    assert stamp["code"] == code()
    assert all(digest(RUN/path) == checksum for path, checksum in stamp["files"].items())
    rows = read(RUN/f"{name}-geometry-private.json")
    assert len(rows) == stamp["n"]
    data = None
    if tensors:
        with np.load(RUN/f"{name}-tensors.npz", allow_pickle=False) as values:
            data = {key: values[key] for key in FIELDS}
    return rows, data, stamp


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("waymo", "target"))
    dict(waymo=waymo, target=target)[cli.parse_args().phase]()
