"""Build, fit and score the source-promoted Lean factorial variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from screen import ARMS, PLATFORMS, RUN, TABLE, blind, configure_features, digest, lean_base, lock as screen_lock, read, write
from spatial import pool

HERE = Path(__file__).resolve().parent
CAP = lean_base.CAP
SETTINGS = lean_base.SETTINGS
archive = lean_base.archive


def lock():
    screen = screen_lock()
    selection_path = RUN/"selection.json"
    selection = read(selection_path)
    assert selection["lock"] == digest(RUN/"screen-lock.json") and selection["n"] == 2461
    for p,h in selection["sealed"].items():
        assert h == digest(RUN/"screen"/f"{p}.seal.json")
    active = tuple(selection["arms_for_fit"])
    assert set(active) <= set(ARMS)-{"A"}
    fingerprint = dict(inputs=screen["inputs"], source_screen=digest(selection_path),
                       screen_lock=selection["lock"], code=digest(Path(__file__)), parent=screen["frozen"],
                       archive_trainer=digest(Path(lean_base.driver.__file__).parents[1]/"3eed_tree_direct_table2_20261129/fit.py"),
                       arms=list(active), qwen_plan=screen["qwen_plan"])
    path = RUN/"lock.json"
    if path.exists():
        assert read(path) == fingerprint
    else:
        write(path,fingerprint)
    return fingerprint


def fit_pool(frame, replies, *, arm):
    boxes, case, route, _ = pool(frame, replies, arm)
    return boxes, case, dict(readout=route)


def source_worker(job):
    out = {}
    for a in archive.ARMS:
        with patch("extent_attention_entry.extent_pool", partial(fit_pool, arm=a)):
            out[a] = archive.train_case(job)
    return out


def valid_worker(job):
    from extent_core import describe_pool

    row, replies = job
    out = {}
    for a in archive.ARMS:
        boxes, case, route, audit = pool(row["frame"], replies, a, audit=True)
        x, e, used = archive.empty()
        n = len(boxes)
        used[:n] = True
        if n > 1:
            x[:n], e[:n, :n] = describe_pool(case, boxes, False)
        out[a] = [(dict(boxes=boxes, counts=audit, route=route), (x, e, used))]
    return out


def setup(split, pins):
    archive.RUN = RUN
    archive.ARMS = tuple(pins["arms"]) if split == "train" else ("A", *pins["arms"])
    archive.lock = lock
    archive.initialize = lean_base.prev.width.parent.initialize_bank
    archive.source_worker = source_worker
    archive.val_worker = valid_worker
    from qwen_cache import NAMES

    archive.NAMES = tuple(k for k in NAMES if k.endswith("-train")) if split == "train" else NAMES


def banks(split, workers):
    pins = lock()
    if not pins["arms"] and split == "train":
        return
    setup(split, pins)
    if split == "val":
        sys.addaudithook(blind)
    archive.build(tuple(f"{p}-{split}" for p in PLATFORMS), workers)


def source_features(platform, arm):
    for meta, arr in archive.batches(f"{platform}-train"):
        yield meta["arms"][arm], tuple(arr[f"{arm}_{k}"] for k in ("nodes","edges","valid","labels"))


def fit():
    pins = lock()
    setup("train", pins)
    if not pins["arms"]:
        return
    configure_features(False)
    from run import soft_ce
    import fit as trainer
    from train_lean import archived_protocol

    trainer.install_source_guard(RUN, TABLE, lean_base.RUN)
    with patch.object(trainer, "protocol", lambda: dict(archived_protocol(), utility_temperature=.025)):
        for arm in pins["arms"]:
            data = {p:trainer.load_arrays(source_features(p, arm), p) for p in PLATFORMS}
            for setting in SETTINGS:
                source = PLATFORMS if setting == "union" else (setting,)
                proof = dict(lock=digest(RUN/"lock.json"), arm=arm, tau=.025, setting=setting,
                             bank={p:digest(archive.directory(f"{p}-train")/"seal.json") for p in source})
                trainer.fit(RUN/"models"/arm/setting, {p:data[p] for p in source}, proof, soft_ce)
            del data


def model_receipts(pins):
    papers = lean_base.learned_checkpoints(lean_base.lock())["equivalent_attention"]
    result = {"A":{s:v[1] for s,v in papers.items()}}
    for arm in pins["arms"]:
        result[arm] = {}
        for s in SETTINGS:
            home = RUN/"models"/arm/s
            stamp = home/"seal.json"
            receipt = read(stamp)
            assert receipt["checkpoint"] == digest(home/"model.safetensors")
            assert receipt["steps"] == 1536 and receipt["selected"]["threshold"] == "argmax"
            assert receipt["presentations"] == (dict.fromkeys(PLATFORMS,49152) if s=="union" else {s:147456})
            assert receipt["pins"]["lock"] == digest(RUN/"lock.json")
            result[arm][s] = digest(stamp)
    return result


def predict():
    pins = lock()
    setup("val", pins)
    receipts = model_receipts(pins)
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker
    from run import choose

    torch.set_float32_matmul_precision("high")
    models = {}
    for arm in pins["arms"]:
        models[arm] = {}
        for s in SETTINGS:
            net = ExtentRanker().eval().cuda()
            net.load_state_dict(load_file(RUN/"models"/arm/s/"model.safetensors"))
            models[arm][s] = net
    destination = RUN/"predictions"
    destination.mkdir(exist_ok=True)
    frozen = read(lean_base.RUN/"release-seal.json")
    for p in PLATFORMS:
        part = f"{p}-val"
        paths = lean_base.RUN/"predictions"/f"{p}.json"
        stamp = paths.with_suffix(".seal.json")
        assert frozen["predictions"][p] == digest(stamp) and read(stamp)["payload"] == digest(paths)
        baseline = iter(read(paths))
        bank = archive.directory(part)/"seal.json"
        bank_receipt = read(bank)
        assert bank_receipt["pins"]["label_free"]
        rows = []
        for meta, arrays in archive.batches(part):
            picked = {}
            for a, nets in models.items():
                data = tuple(torch.as_tensor(arrays[f"{a}_{k}"],device="cuda") for k in ("nodes","edges","valid"))
                picked[a] = {s: choose(net, data, "argmax") for s,net in nets.items()}
            for i,uid in enumerate(meta["uids"]):
                original = next(baseline)
                arms = {a:meta["arms"][a][i] for a in archive.ARMS}
                options = {a:t["boxes"] for a,t in arms.items()}
                assert uid == original["uid"] and options["A"] == original["pool"]["equivalent"], uid
                selected = {"A":original["selected"]["equivalent_attention"]}
                selected.update({a:{s:int(v[i]) for s,v in group.items()} for a,group in picked.items()})
                assert all(0 <= j < len(options[a]) for a,ss in selected.items() for j in ss.values())
                rows.append(dict(uid=uid, suffix=original["suffix"], pool=options, selected=selected,
                                 counters={a:t["counts"] for a,t in arms.items()}, routes={a:t["route"] for a,t in arms.items()}))
        assert next(baseline,None) is None and len(rows) == bank_receipt["n"]
        f = destination/f"{p}.json"
        write(f,rows)
        write(f.with_suffix(".seal.json"), dict(n=len(rows), payload=digest(f), bank=digest(bank), labels_read=False,
                                                models=receipts, lock=digest(RUN/"lock.json")))
        print("Sealed held-out predictions",p,len(rows),flush=True)


def score(workers):
    pins = lock()
    setup("val",pins)
    receipts = model_receipts(pins)
    configure_features(False)
    import run

    run.ALL_ARMS = archive.ARMS
    inventory = read(TABLE/"inventory.json")
    sealed, payloads = {}, {}
    for p in PLATFORMS:
        f = RUN/"predictions"/f"{p}.json"
        seal = f.with_suffix(".seal.json")
        note = read(seal)
        assert note["payload"] == digest(f) and note["models"] == receipts and not note["labels_read"]
        assert note["lock"] == digest(RUN/"lock.json") and note["bank"] == digest(archive.directory(f"{p}-val")/"seal.json")
        assert note["n"] == inventory["platforms"][p]["val"]["official_queries"]
        sealed[p], payloads[p] = digest(seal), read(f)
    scored, recordings = {}, {}
    with ProcessPoolExecutor(workers, initializer=run.init_worker) as ex:
        for p in PLATFORMS:
            rows = payloads[p]
            part = f"{p}-val"
            roster, labels = TABLE/"inputs"/f"{part}.json", TABLE/"labels-offline"/f"{part}.json"
            assert digest(roster) == inventory["inputs"][part] and digest(labels) == inventory["labels"][part]
            people = {r["uid"]:r["recording"] for r in read(roster)}
            truth = {r["uid"]:r["box"] for r in read(labels)}
            assert people.keys() == truth.keys() == {r["uid"] for r in rows} and len(truth) == len(rows)
            recordings[p] = [people[row["uid"]] for row in rows]
            scored[p] = list(ex.map(run.evaluate, ((p,row,truth[row["uid"]]) for row in rows), chunksize=12))
            write(RUN/"predictions"/f"{p}.scores.json",scored[p])
            print("Scored full official Val",p,len(rows),flush=True)
    metrics = run.aggregates(scored)
    frozen = read(lean_base.RUN/"results.json")["metrics"]
    for kind,b in metrics.items():
        assert b["A"]["settings"] == frozen[kind]["scored"]["equivalent_attention"]
        assert b["A"]["oracle"] == frozen[kind]["oracle"]["equivalent"]
    paired = {}
    for a in pins["arms"]:
        paired[a] = {}
        for s in SETTINGS:
            pairs = {p:tuple(np.array([r["s"]["official"][k][s] for r in scored[p]]) for k in ("A",a))
                     for p in PLATFORMS}
            paired[a][s] = lean_base.driver.interval(pairs,recordings)
    result = dict(metrics=metrics, paired=paired, usage=run.count_records(payloads,scored), seals=sealed,
                  models=receipts, n=sum(len(rows) for rows in payloads.values()), lock=digest(RUN/"lock.json"),
                  training={a:{s:read(RUN/"models"/a/s/"seal.json") for s in SETTINGS} for a in pins["arms"]})
    write(RUN/"results.json", result)
    write(RUN/"release-seal.json", dict(results=digest(RUN/"results.json"), screen=digest(RUN/"selection.json"),
                                       lock=digest(RUN/"lock.json"), predictions=sealed))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("train-banks","val-banks","fit","predict","score"))
    cli.add_argument("--workers",type=int,default=8)
    args = cli.parse_args()
    if args.phase.endswith("-banks"):
        banks(args.phase.split("-")[0],args.workers)
    elif args.phase=="score":
        score(args.workers)
    else:
        {"fit":fit,"predict":predict}[args.phase]()
