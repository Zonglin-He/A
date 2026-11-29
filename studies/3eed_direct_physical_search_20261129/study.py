"""Seal label-free Direct Search predictions, then evaluate the complete candidate pool."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "3eed_shared_extent_table2_20261129"))
from prepare import PLATFORMS, RUN as BASE, TABLE, configure_features, digest, locked, pieces, read, write
from metrics import SIGNS, box_geometry, init_evaluator, official_inputs, oriented_iou
from predict_table import blind
from qwen_cache import get_replies, input_key
from score_table import avg, summary

RUN = TABLE.parent / "3eed-direct-physical-search-20261129"
PRIOR = TABLE.parent / "3eed-ground-voxel-20261129"
PROTOCOL = HERE / "PROTOCOL.json"
EVALUATOR = None
KINDS = ("official", "oriented")
QUEUE = tuple(f"{p}-val" for p in PLATFORMS)


def lock():
    frozen = locked()
    receipt = read(PRIOR / "release-seal.json")
    assert receipt["outputs"]["results.json"] == digest(PRIOR / "results.json")
    assert receipt["baseline"] == digest(BASE / "release-seal.json")
    pins = dict(protocol=digest(PROTOCOL), inference=digest(HERE / "search.py"), runner=digest(Path(__file__)),
                frozen_shared=receipt["baseline"], frozen_oracle=receipt["outputs"]["results.json"],
                qwen_plan=frozen["qwen_plan"], inputs={p: frozen["input_manifests"][p] for p in QUEUE})
    target = RUN / "lock.json"
    RUN.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        assert read(target) == pins
    else:
        write(target, pins)
    return pins


def predict_worker(job):
    from search import search

    row, replies = job
    if replies is None:
        return np.empty((0, 7)), 0, dict(method="missing_input", ms=0.)
    return search(row["frame"], replies)


def predict(workers):
    provenance = lock()
    sys.addaudithook(blind)
    configure_features(False)
    inventory = read(TABLE / "inventory.json")
    cache, _ = get_replies(QUEUE)
    for platform in PLATFORMS:
        part = f"{platform}-val"
        manifest = TABLE / "inputs" / f"{part}.json"
        assert digest(manifest) == inventory["inputs"][part] == provenance["inputs"][part]
        rows = read(manifest)
        folder = RUN / "predictions" / platform
        folder.mkdir(parents=True, exist_ok=True)
        shards = {}
        with ProcessPoolExecutor(workers) as executor:
            for offset, block in pieces(rows, 64):
                stem = f"{offset:05d}"
                boxes_path, meta_path, stamp = (folder / f"{stem}{s}" for s in (".npz", ".json", ".seal.json"))
                if not stamp.is_file():
                    tasks = [(r, None if r["missing"] else cache[input_key(r["frame"])]) for r in block]
                    pool, selected, stats = zip(*executor.map(predict_worker, tasks, chunksize=2), strict=True)
                    edges = np.r_[0, np.cumsum([len(boxes) for boxes in pool])]
                    with boxes_path.with_suffix(".tmp").open("wb") as file:
                        np.savez_compressed(file, boxes=np.concatenate(pool), offsets=edges, selected=selected)
                    boxes_path.with_suffix(".tmp").replace(boxes_path)
                    write(meta_path, [dict(uid=row["uid"], suffix=row["frame"]["suffix"], stats=value)
                                      for row, value in zip(block, stats, strict=True)])
                    write(stamp, dict(lock=digest(RUN / "lock.json"), files={p.name: digest(p) for p in (boxes_path, meta_path)}))
                shard = read(stamp)
                assert shard["lock"] == digest(RUN / "lock.json")
                assert all(digest(folder / name) == h for name, h in shard["files"].items())
                shards[stem] = digest(stamp)
                if offset % 640 == 0 or offset + len(block) == len(rows):
                    print(platform, offset + len(block), "/", len(rows), flush=True)
        count = inventory["platforms"][platform]["val"]["official_queries"]
        assert len(rows) == count
        write(folder / "seal.json", dict(lock=digest(RUN / "lock.json"), n=count, shards=shards, labels_read=False))


def initialize_score():
    global EVALUATOR
    torch.set_num_threads(1)
    EVALUATOR = init_evaluator()


def evaluate(job):
    platform, suffix, truth, boxes, elected, stats = job
    maxima, chosen = np.zeros(2), np.zeros(2)
    if not len(boxes):
        return dict(selected=chosen.tolist(), oracle=maxima.tolist(), stats=stats, n=0)
    assert 0 <= elected < len(boxes)
    # A horizontal AABB enclosure has at most sqrt(2) times the cuboid's circumradius.
    # The conservative distance bound also applies after the Waymo view rotation.
    radius = np.linalg.norm(boxes[:, 3:5], axis=1) / np.sqrt(2.) + np.linalg.norm(truth[3:5]) / 2.
    xy_possible = np.linalg.norm(boxes[:, :2] - truth[:2], axis=1) <= radius + 1.e-4
    z_possible = abs(boxes[:, 2] - truth[2]) <= (boxes[:, 5] + truth[5])/2 + 1.e-4
    viable = np.flatnonzero(xy_possible & z_possible)
    if len(viable):
        candidates = boxes[viable]
        rotations = Rotation.from_euler("z", candidates[:, 6]).as_matrix()
        vertices = (SIGNS * candidates[:, None, 3:6]) @ rotations.transpose(0,2,1) + candidates[:, None, :3]
        # Same coordinate conversion, convex clipping, and float32 thresholds as the official evaluator.
        # The Drone adapter applies an in-place z shift to its converted target array.
        target, predicted = official_inputs(truth.tolist(), vertices, platform, suffix)
        result, _ = EVALUATOR(target, predicted)
        result = result[0].numpy()
        target_geometry = box_geometry(truth[:7])
        oriented = np.array([oriented_iou(target_geometry, (b[:3], b[3:6]/2, rotation, corners))
                             for b, rotation, corners in zip(candidates, rotations, vertices, strict=True)])
        values = np.vstack((result, oriented))
        maxima = values.max(axis=1)
        index = np.flatnonzero(viable == elected)
        if len(index):
            chosen = values[:, index[0]]
    return dict(selected=chosen.tolist(), oracle=maxima.tolist(), stats=stats, n=len(boxes),
                exact_evaluations=len(viable))


def read_pool(platform, seal):
    folder = RUN / "predictions" / platform
    for name, h in seal["shards"].items():
        stamp = folder / f"{name}.seal.json"
        assert digest(stamp) == h
        shard = read(stamp)
        assert shard["lock"] == seal["lock"]
        assert all(digest(folder / key) == expected for key, expected in shard["files"].items())
        meta = read(folder / f"{name}.json")
        with np.load(folder / f"{name}.npz", allow_pickle=False) as payload:
            data = payload["boxes"]
            offsets, chosen = payload["offsets"], payload["selected"]
            for row, lo, hi, pick in zip(meta, offsets[:-1], offsets[1:], chosen, strict=True):
                yield row, data[lo:hi], int(pick)


def summary_by_target(values):
    return dict(per_platform={p: summary(v) for p, v in values.items()},
                pooled=summary(np.concatenate(list(values.values()))),
                macro=avg([summary(v) for v in values.values()]))


def diagnostics(rows):
    valid = [r for r in rows if r["stats"]["method"] == "search"]
    n = [r["n"] for r in rows]
    return dict(routes=dict(Counter(r["stats"]["method"] for r in rows)),
                n_candidates=int(sum(n)), mean_candidates=float(np.mean(n)), max_candidates=max(n),
                n_exact_evaluations=sum(r.get("exact_evaluations",0) for r in rows),
                search_n=len(valid), cap_n=sum(r["stats"]["lattice"] > r["stats"]["centers"] for r in valid),
                zero_physics=sum(r["stats"]["sp"] == 0 for r in valid),
                mean_search_rays=float(np.mean([r["stats"]["rays"] for r in valid])),
                median_scoring_ms_parallel=float(np.median([r["stats"]["score_ms"] for r in valid])))


def score(workers):
    lock()
    inventory = read(TABLE / "inventory.json")
    seals = {}
    frozen = read(BASE / "release-seal.json")
    base_ablations = read(PRIOR / "results.json")
    for platform in PLATFORMS:
        f = RUN / "predictions" / platform / "seal.json"
        receipt = read(f)
        assert receipt["lock"] == digest(RUN / "lock.json") and not receipt["labels_read"]
        assert receipt["n"] == inventory["platforms"][platform]["val"]["official_queries"]
        seals[platform] = receipt
    all_metrics, reports = {}, {}
    with ProcessPoolExecutor(workers, initializer=initialize_score) as executor:
        for p, seal in seals.items():
            label_file = TABLE / "labels-offline" / f"{p}-val.json"
            assert digest(label_file) == inventory["labels"][f"{p}-val"]
            labels = {row["uid"]: row["box"] for row in read(label_file)}
            old = BASE / "predictions" / f"{p}.json"
            baseline_receipt = old.with_suffix(".seal.json")
            assert digest(baseline_receipt) == frozen["predictions"][p] and read(baseline_receipt)["payload"] == digest(old)
            reference = iter(read(old))
            observed = set()

            def tasks():
                for row, pool, pick in read_pool(p, seal):
                    uid = row["uid"]
                    paired = next(reference)
                    assert uid == paired["uid"] and row["suffix"] == paired["suffix"] and uid not in observed
                    observed.add(uid)
                    yield p, row["suffix"], np.asarray(labels[uid][:7]), pool, pick, row["stats"]

            results = list(executor.map(evaluate, tasks(), chunksize=8))
            assert next(reference, None) is None and observed == set(labels) and len(results) == seal["n"]
            assert all(all(s <= o for s, o in zip(r["selected"], r["oracle"], strict=True)) for r in results)
            all_metrics[p] = {m: np.array([r[m] for r in results]) for m in ("selected", "oracle")}
            reports[p] = diagnostics(results)
            print("Sealed pool scored", p, len(results), reports[p]["n_candidates"], flush=True)
    sheets = {}
    for i, kind in enumerate(KINDS):
        archived = base_ablations["evaluation"][kind]["baseline"]
        sheets[kind] = dict(direct={name: summary_by_target({p: a[name][:, i] for p, a in all_metrics.items()})
                                    for name in ("selected", "oracle")},
                            shared_extent=dict(selected=archived["settings"]["union"], oracle=archived["oracle"]))
    write(RUN / "results.json", dict(evaluation=sheets, search=reports, query_total=sum(r["n"] for r in seals.values()),
          predictions={p:digest(RUN / "predictions" / p / "seal.json") for p in PLATFORMS},
          data_lock=digest(RUN / "lock.json"), sealed_before_scoring=True))


def timing():
    lock()
    configure_features(False)
    import geometry_trial
    from search import search

    cache, _ = get_replies(QUEUE)
    report = {}
    for p in PLATFORMS:
        rows = read(TABLE / "inputs" / f"{p}-val.json")
        duration = {"direct": [], "shared_extent": [], "direct_scoring": []}
        for i, k in enumerate(np.linspace(0, len(rows) - 1, 40, dtype=int)):
            frame = rows[k]["frame"]
            qwen = cache[input_key(frame)]
            arms = ("direct", "shared_extent") if i % 2 else ("shared_extent", "direct")
            for arm in arms:
                start = perf_counter()
                if arm == "direct":
                    *_, stats = search(frame, qwen)
                    duration["direct_scoring"].append(stats["score_ms"])
                else:
                    geometry_trial.pool(frame, qwen, arm="extent")
                duration[arm].append((perf_counter() - start) * 1000)
        report[p] = {k: dict(n=len(v), p50_ms=float(np.median(v)), p90_ms=float(np.quantile(v,.9)))
                     for k, v in duration.items()}
    write(RUN / "timing.json", dict(data_lock=digest(RUN / "lock.json"), measurements=report, queries=120))
    print("Serial geometry timing saved", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("predict", "score", "timing"))
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    if args.phase == "timing":
        timing()
    else:
        {"predict": predict, "score": score}[args.phase](args.workers)
