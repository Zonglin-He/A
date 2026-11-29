"""Materialize frozen ExtentAttention1 candidate features without target labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

import cv2
import numpy as np
import torch

from common import HERE, PLATFORMS, REPO, RUN, configure, digest, pieces, read, write
from qwen_cache import NAMES, get_replies, input_key

CAP = 13
BLOCK = 64
PARTS = ("train", "val")
EXTENT = REPO/"studies/3eed_s5_simplification_20261128"
fields = ("nodes", "edges", "valid")
sys.path.insert(0, str(EXTENT))


def configure_features(source):
    configure()
    import live_2d
    import extent_attention_entry

    if source:
        import pool_ablation
        import source_features
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    (RUN/"banks").mkdir(exist_ok=True)
    (RUN/"scratch").mkdir(exist_ok=True)


def empty():
    valid = np.zeros(CAP, bool)
    valid[0] = True
    return np.zeros((CAP, 14), np.float32), np.zeros((CAP, CAP, 8), np.float32), valid


def candidate_view(frame, replies, shift=0.):
    from extent_attention_entry import describe_pool, extent_pool
    from cray_simple import geometry as g

    x, e, valid = empty()
    if replies is None:
        return [None], None, (x, e, valid)
    with ExitStack() as ctx:
        if shift:
            terrain = g.regions.terrain
            def shifted(points):
                value = np.asarray(terrain(points)).copy()
                value[2] += shift
                return value
            ctx.enter_context(patch.object(g.regions, "terrain", shifted))
        pool, case, base = extent_pool(frame, replies)
    n = len(pool)
    assert 1 <= n <= CAP
    valid[:n] = True
    if n > 1:
        x[:n], e[:n, :n] = describe_pool(case, pool, False)
    return pool, base["readout"], (x,e,valid)


def train_case(value):
    import source_features as old
    from geometry_models import exact_iou

    row,replies,truth = value
    frame = row["frame"]
    uid = frame["uid"]
    truth = torch.as_tensor(truth[:7], dtype=torch.float64)
    views = []

    def append(f, reply, mode, shift=0.):
        pool, route, data = candidate_view(f, reply, shift)
        labels = np.zeros(CAP, np.float32)
        if pool[0] is not None:
            boxes = torch.as_tensor(np.asarray(pool), dtype=torch.float64)
            labels[:len(pool)] = exact_iou(boxes, truth[None].expand_as(boxes)).numpy()
        views.append((dict(uid=uid, role=row["role"], recording=row["recording"], mode=mode, route=route),
                      (*data, labels)))

    append(frame, replies, 0)
    if replies is None:
        for mode in (1, 2, 3, 3):
            append(frame, None, mode)
        return views
    file = frame["points"]
    cloud = np.load(file, allow_pickle=False) if file.endswith(".npy") else np.fromfile(file, "<f4").reshape(-1,4)
    cloud = cloud[np.isfinite(cloud[:, :3]).all(1)]
    band = old.target_band(frame, replies, cloud)
    rng = np.random.default_rng(int(old.order(uid+"|degrade")[:16], 16))
    with TemporaryDirectory(prefix="source-", dir=RUN/"scratch") as folder:
        for j in range(4):
            mode = rng.choice(old.VIEW_NAMES[1:], p=old.PROBABILITIES)
            points, shift = old.perturbed(cloud, band, rng, mode)
            path = Path(folder)/f"{j}.npy"
            np.save(path, points, allow_pickle=False)
            append(dict(frame, points=str(path)), old.perturbed_reply(replies,rng), old.VIEW_NAMES.index(mode), shift)
    return views


def native_box(frame, reply):
    from scipy.spatial.transform import Rotation
    from geometry import camera, cook_rotation, rigid_xyz

    if reply is None or reply["3d"]["value"] is None:
        return None
    raw = np.asarray(reply["3d"]["value"])
    _,_,transform = camera(frame)
    back = np.linalg.inv(transform)
    center = rigid_xyz(raw[:3], back)
    angles = Rotation.from_matrix(back[:3,:3] @ cook_rotation(raw)).as_euler("ZYX")
    return np.r_[center,raw[3:6],angles].tolist()


def target_case(value):
    row,replies = value
    frame = row["frame"]
    pool, route, data = candidate_view(frame,replies)
    native = native_box(frame,replies)
    return [(dict(uid=row["uid"], recording=row["recording"], suffix=frame["suffix"],
                  native=native, pool=pool, route=route,
                  parses={} if replies is None else {k:v["status"] for k,v in replies.items()}), data)]


def shard(name, idx):
    return RUN/"banks"/name/f"{idx:05d}"


def code():
    return {str(p.relative_to(REPO)): digest(p) for p in (
        HERE/"PROTOCOL.json", HERE/"features.py", HERE/"qwen_cache.py",
        EXTENT/"extent_attention_entry.py", EXTENT/"extent_core.py",
    )}


def materialize(name, workers):
    source = name.endswith("-train")
    configure_features(source)
    (RUN/"banks"/name).mkdir(exist_ok=True)
    roster = read(RUN/"inventory.json")
    input_file = RUN/"inputs"/f"{name}.json"
    assert digest(input_file) == roster["inputs"][name]
    rows = read(input_file)
    labels = None
    if source:
        source_file = RUN/"labels-offline"/f"{name}.json"
        assert digest(source_file)==roster["labels"][name]
        labels = {r["uid"]:r["box"] for r in read(source_file)}
    steps = list(pieces(rows, BLOCK))
    started = perf_counter()
    code_pins = code()
    paths = {}
    cache, replies = get_replies(NAMES)
    with ProcessPoolExecutor(workers) as pool:
        for i, block in steps:
            stem = shard(name, i)
            condition = stem.with_suffix(".seal.json")
            ids = [r["uid"] for r in block]
            if condition.is_file():
                lock = read(condition)
                assert lock["code"] == code_pins and lock["input"]==roster["inputs"][name] and lock["uids"]==ids
                for f, h in lock["files"].items():
                    assert digest(condition.parent/f)==h
            else:
                required = {input_key(r["frame"]) for r in block if not r["missing"]}
                while not required.issubset(cache):
                    sleep(5)
                    cache,replies = get_replies(NAMES)
                selected = [(row, None if row["missing"] else cache[input_key(row["frame"])]) for row in block]
                if source:
                    jobs = [(r,q,labels[r["uid"]]) for r,q in selected]
                    f, names = train_case, (*fields, "labels")
                else:
                    jobs = selected
                    f, names = target_case, fields
                merged = [v for part in pool.map(f, jobs, chunksize=3) for v in part]
                views,tensors = zip(*merged,strict=True)
                answers = stem.with_suffix(".json")
                tensor_file = stem.with_suffix(".npz")
                with stem.with_suffix(".tmp").open("wb") as stream:
                    np.savez(stream, **dict(zip(names,map(np.stack,zip(*tensors,strict=True)),strict=True)))
                stem.with_suffix(".tmp").replace(tensor_file)
                write(answers, views)
                write(condition, dict(code=code_pins, uids=ids, input=roster["inputs"][name],
                                      references=None if not source else roster["labels"][name],
                                      files={p.name:digest(p) for p in (answers,tensor_file)},
                                      queries=len(block), views=len(views)))
            paths[condition.name] = digest(condition)
            if (i//BLOCK)%10==0 or i+len(block)==len(rows):
                print("Frozen extent feature bank", name, i+len(block), "/", len(rows), flush=True)
    write(RUN/"banks"/name/"seal.json", dict(code=code_pins, inputs=roster["inputs"][name], n=len(rows),
          label_free=not source, parts=paths, reply_plan=digest(RUN/"qwen/plan.json"), seconds=perf_counter()-started))


def bank(name):
    folder = RUN/"banks"/name
    sealed = read(folder/"seal.json")
    assert sealed["code"]==code()
    assert sealed["inputs"]==read(RUN/"inventory.json")["inputs"][name]
    assert sealed["reply_plan"]==digest(RUN/"qwen/plan.json")
    for receipt, checksum in sealed["parts"].items():
        stamp = folder/receipt
        assert digest(stamp)==checksum
        parts = read(stamp)["files"]
        json_path = next(folder/f for f in parts if f.endswith(".json"))
        tensor_path = next(folder/f for f in parts if f.endswith(".npz"))
        for p in (json_path,tensor_path):
            assert digest(p)==parts[p.name]
        with np.load(tensor_path, allow_pickle=False) as batch:
            yield read(json_path),dict(batch)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parts",nargs="+",choices=NAMES)
    parser.add_argument("--workers",type=int,default=8)
    cli=parser.parse_args()
    for part in cli.parts:
        materialize(part,cli.workers)
