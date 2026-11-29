"""Materialize, train and seal the three matched Lean method controls."""
import argparse
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "3eed_support_enclosing_20261129"))
import preflight as parent
from preflight import PLATFORMS, SETTINGS, TABLE, configure_features, digest, prev, read, sweep, write
from predict_table import blind
from variants import CAP, KEY, IndependentRanker, pools

RUN = TABLE.parent / "3eed-lean-core-ablation-20261129"
archive = sweep.archive
driver = sweep.driver
TRAINS = dict(equivalent_attention="equivalent", ordinary_attention="ordinary", equivalent_mlp="equivalent")
VAL_ARMS = ("equivalent", "ordinary", "single")
REUSE = ("quad", "union")


def lock():
    source = parent.lock()
    _, temperatures, checkpoints, _ = sweep.final()
    ordered = {s: checkpoints[s][1] for s in REUSE}
    assert all(source["choice"][s] == KEY and prev.TAUS[temperatures[s]] == .025 for s in REUSE)
    existing = read(prev.RUN / "release-seal.json")
    sealed = {p: digest(prev.RUN / "banks" / f"{p}-train" / "seal.json") for p in PLATFORMS}
    for p in PLATFORMS:
        f = prev.RUN / "banks" / f"{p}-train" / "seal.json"
        assert read(f)["pins"]["inputs"] == source["inputs"][f"{p}-train"]
    roots = dict(inputs=source["inputs"], qwen_plan=source["qwen_plan"],
                 control=digest(prev.RUN/"release-seal.json"), prior_enclosure=digest(parent.RUN/"release-seal.json"),
                 original_predictions=existing["predictions"], archived_train=sealed, reused_checkpoints=ordered,
                 code={name: digest(HERE/name) for name in ("PROTOCOL.json", "variants.py", "core_run.py")})
    RUN.mkdir(parents=True, exist_ok=True)
    f = RUN / "lock.json"
    if f.is_file():
        assert read(f) == roots
    else:
        write(f, roots)
    return roots


def ordinary_view(frame, replies):
    _, ordinary, _, context, route, _ = pools(frame, replies)
    return ordinary, context, dict(readout=route)


def source_worker(job):
    with patch("extent_attention_entry.extent_pool", ordinary_view):
        return {"ordinary": archive.train_case(job)}


def val_worker(job):
    from extent_core import describe_pool

    row, replies = job
    equiv, ordinary, single, context, route, counts = pools(row["frame"], replies, audit=True)
    result = {}
    for arm, boxes in zip(VAL_ARMS, (equiv, ordinary, single), strict=True):
        x, e, valid = archive.empty()
        n = len(boxes)
        valid[:n] = True
        if n > 1:
            x[:n], e[:n, :n] = describe_pool(context, boxes, False)
        result[arm] = [(dict(boxes=boxes, route=route, counts=counts if arm=="ordinary" else {}), (x, e, valid))]
    return result


def setup():
    archive.RUN = RUN
    archive.lock = lock
    archive.initialize = prev.width.parent.initialize_bank
    archive.source_worker = source_worker
    archive.val_worker = val_worker


def banks(split, workers):
    setup()
    archive.ARMS = ("ordinary",) if split == "train" else VAL_ARMS
    archive.build(tuple(f"{p}-{split}" for p in PLATFORMS), workers)


def bank_source(p, arm, pins):
    if arm == "equivalent":
        f = prev.RUN / "banks" / f"{p}-train" / "seal.json"
        assert pins["archived_train"][p] == digest(f)
        return f, sweep.stream(p, KEY)
    f = archive.directory(f"{p}-train") / "seal.json"
    assert read(f)["pins"]["lock"] == digest(RUN / "lock.json")
    return f, driver.arrays(p, "ordinary")


def learned_checkpoints(pins):
    _, _, original, _ = sweep.final()
    answers = {}
    for model in TRAINS:
        answers[model] = {}
        for source in SETTINGS:
            if model == "equivalent_attention" and source in REUSE:
                file, receipt = original[source]
                assert receipt == pins["reused_checkpoints"][source]
            else:
                home = RUN / "models" / model / source
                file = home / "model.safetensors"
                stamp = home / "seal.json"
                card = read(stamp)
                assert card["checkpoint"] == digest(file) and card["steps"] == 1536
                assert card["pins"]["lock"] == digest(RUN / "lock.json")
                assert card["pins"]["model"] == model and card["pins"]["setting"] == source
                assert card["selected"]["threshold"] == "argmax"
                assert card["presentations"] == (dict.fromkeys(PLATFORMS, 49152) if source == "union" else {source: 147456})
                receipt = digest(stamp)
            answers[model][source] = (file, receipt)
    return answers


def train():
    from run import soft_ce

    pins = lock()
    setup()
    configure_features(False)
    from train_lean import archived_protocol
    import extent_core
    import fit as trainer

    trainer.install_source_guard(RUN, TABLE, prev.RUN)
    for model, arm in TRAINS.items():
        banks_ = {p: bank_source(p, arm, pins) for p in PLATFORMS}
        data = {p: trainer.load_arrays(stream, p) for p, (_,stream) in banks_.items()}
        factory = IndependentRanker if model == "equivalent_mlp" else extent_core.ExtentRanker
        with patch.object(trainer, "protocol", lambda: dict(archived_protocol(), utility_temperature=.025)), \
                patch.object(extent_core, "ExtentRanker", factory):
            for s in SETTINGS:
                if model == "equivalent_attention" and s in REUSE:
                    continue
                use = PLATFORMS if s == "union" else (s,)
                receipt = dict(lock=digest(RUN/"lock.json"), model=model, setting=s, tau=.025,
                               source={p: digest(banks_[p][0]) for p in use})
                trainer.fit(RUN / "models" / model / s, {p: data[p] for p in use}, receipt, soft_ce)
        del data
    learned_checkpoints(pins)


def predict():
    from run import choose

    pins = lock()
    setup()
    paths = learned_checkpoints(pins)
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    torch.set_float32_matmul_precision("high")
    networks = {}
    for model, settings in paths.items():
        networks[model] = {}
        factory = IndependentRanker if model == "equivalent_mlp" else ExtentRanker
        for s, (f, _) in settings.items():
            network = factory().eval().cuda()
            network.load_state_dict(load_file(f))
            assert sum(p.numel() for p in network.parameters()) == 160705
            networks[model][s] = network
    output = RUN / "predictions"
    output.mkdir(exist_ok=True)
    for p in PLATFORMS:
        f = prev.RUN / "predictions" / f"{p}.json"
        stamp = f.with_suffix(".seal.json")
        assert pins["original_predictions"][p] == digest(stamp) and digest(f) == read(stamp)["payload"]
        archived = iter(read(f))
        rows = []
        for meta, arrays in archive.batches(f"{p}-val"):
            data = {a: tuple(torch.as_tensor(arrays[f"{a}_{k}"], device="cuda") for k in ("nodes", "edges", "valid"))
                    for a in ("equivalent", "ordinary")}
            choices = {m: {s: choose(n, data[TRAINS[m]], "argmax") for s, n in settings.items()}
                       for m, settings in networks.items()}
            for i, uid in enumerate(meta["uids"]):
                old = next(archived)
                options = {a: meta["arms"][a][i]["boxes"] for a in VAL_ARMS}
                assert old["uid"] == uid and old["pool"][KEY] == options["equivalent"]
                assert len(options["ordinary"]) == len(options["equivalent"]) <= CAP
                assert len(options["single"]) == 1
                picked = {m: {s: int(v[i]) for s, v in settings.items()} for m, settings in choices.items()}
                for s in REUSE:
                    assert picked["equivalent_attention"][s] == old["selected"][KEY][s]
                picked["single"] = dict.fromkeys(SETTINGS, 0)
                # Reuse the common pool for both learned architectures, without changing its ordering.
                rows.append(dict(uid=uid, suffix=old["suffix"], pool=options, selected=picked,
                                 audit=meta["arms"]["ordinary"][i]["counts"]))
        assert next(archived,None) is None and len(rows) == read(stamp)["n"]
        f = output / f"{p}.json"
        write(f, rows)
        write(f.with_suffix(".seal.json"), dict(n=len(rows), payload=digest(f), labels_read=False,
              lock=digest(RUN/"lock.json"), checkpoints={m: {s: v[1] for s,v in z.items()} for m,z in paths.items()}))
        print("Sealed matched Val", p, len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("train-banks", "val-banks", "train", "predict"))
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    if args.phase.endswith("-banks"):
        banks(args.phase.split("-")[0], args.workers)
    else:
        {"train": train, "predict": predict}[args.phase]()
