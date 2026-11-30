"""Build matched F ablations, seal target predictions, and compare them with F/D."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from ablation_pool import matched, model_factories, source_worker, val_worker
from screen import RUN as PREVIOUS, TABLE, PLATFORMS, blind, read, write, digest

HERE = Path(__file__).resolve().parent
RUN = TABLE.parent/"3eed-lean-f-paper-20261130"
PARENT = TABLE.parent/"3eed-lean-depth-fallback-20261130"
SETTINGS, archive = matched.SETTINGS, matched.archive
TRAINS = dict(ordinary_rel="ordinary", equivalent_mlp="equivalent",
              ordinary_mlp="ordinary", equivalent_self="equivalent")
ARMS = ("F", "D", *TRAINS, "single")


def locked():
    release_path = PARENT/"release-seal.json"
    release = read(release_path)
    result = read(PARENT/"results.json")
    parent = read(PARENT/"lock.json")
    assert release["lock"] == digest(PARENT/"lock.json") and release["results"] == digest(PARENT/"results.json")
    historical = HERE.parent/"3eed_lean_depth_fallback_20261130"
    assert all(digest(historical/f)==h for f,h in parent["codes"].items())
    method_lock = read(HERE/"METHOD_LOCK.json")
    assert method_lock["prediction_release_sha256"] == digest(release_path)
    weights = result["model_receipts"]
    for s,h in weights.items():
        stamp = PARENT/"models"/s/"seal.json"
        assert digest(stamp)==h and h==method_lock["source_checkpoints"][s]["receipt_sha256"]
        assert digest(stamp.with_name("model.safetensors"))==read(stamp)["checkpoint"]==method_lock["source_checkpoints"][s]["sha256"]
    inventory = read(TABLE/"inventory.json")
    assert all(parent["banks"][p][split] == digest(PREVIOUS/"banks"/f"{p}-{split}"/"seal.json") and
               inventory["inputs"][f"{p}-{split}"] == read(PREVIOUS/"banks"/f"{p}-{split}"/"seal.json")["pins"]["inputs"]
               for p in PLATFORMS for split in ("train", "val"))
    pins = dict(parent=digest(release_path), checkpoints=weights,
                codes={name:digest(HERE/name) for name in ("ablation_pool.py", "f_paper_ablation.py", "PROTOCOL.json", "METHOD_LOCK.json")},
                inputs=inventory["inputs"], parent_banks=parent["banks"], qwen=digest(TABLE/"qwen/plan.json"))
    RUN.mkdir(parents=True, exist_ok=True)
    stamp = RUN/"lock.json"
    if stamp.exists():
        assert read(stamp) == pins
    else:
        write(stamp, pins)
    return pins


def banks(split, workers):
    locked()
    archive.RUN = RUN
    archive.lock = locked
    archive.ARMS = ("ordinary",)
    archive.initialize = matched.lean_base.prev.width.parent.initialize_bank
    archive.source_worker = source_worker
    archive.val_worker = val_worker
    if split == "val":
        sys.addaudithook(blind)
    archive.build(tuple(f"{p}-{split}" for p in PLATFORMS), workers)


def ordinary_batches(p, split):
    archive.RUN = RUN
    yield from archive.batches(f"{p}-{split}")


def bank_receipt(p, split):
    return RUN/"banks"/f"{p}-{split}"/"seal.json"


def train_stream(p, arm, provenance):
    if arm == "equivalent":
        yield from prior.training_features(p, {"banks":provenance["parent_banks"]})
        return
    for meta, arrays in ordinary_batches(p, "train"):
        yield meta["arms"]["ordinary"], tuple(arrays[f"ordinary_{k}"] for k in prior.FIELDS)


def check_models(pins):
    result = {}
    for name, arm in TRAINS.items():
        result[name] = {}
        for source in SETTINGS:
            path = RUN/"models"/name/source/"seal.json"
            card = read(path)
            assert card["steps"] == 1536 and card["selected"]["threshold"] == "argmax"
            assert card["checkpoint"] == digest(path.with_name("model.safetensors"))
            assert card["pins"] == model_pin(name, arm, source, pins)
            assert card["presentations"] == (dict.fromkeys(PLATFORMS,49152) if source=="union" else {source:147456})
            result[name][source] = digest(path)
    return result


def model_pin(name, arm, source, pins):
    inputs = {p: pins["parent_banks"][p]["train"] if arm == "equivalent" else digest(bank_receipt(p,"train"))
              for p in (PLATFORMS if source == "union" else (source,))}
    return dict(lock=digest(RUN/"lock.json"), model=name, source=source, bank=inputs, tau=.025)


def fit():
    pins = locked()
    prior.configure_features(False)
    from train_lean import archived_protocol
    import extent_core

    trainer.install_source_guard(RUN, prior.RUN, prior.PREVIOUS, TABLE)
    factories = model_factories()
    for arm in ("ordinary", "equivalent"):
        data = {p:trainer.load_arrays(train_stream(p, arm, pins),p) for p in PLATFORMS}
        for name, family in TRAINS.items():
            if arm != family:
                continue
            factory = factories[name]
            print(name, "parameters",sum(p.numel() for p in factory().parameters()),flush=True)
            with patch.object(trainer,"protocol",lambda:dict(archived_protocol(),utility_temperature=.025)), \
                    patch.object(extent_core,"ExtentRanker",factory):
                for source in SETTINGS:
                    domains = PLATFORMS if source == "union" else (source,)
                    trainer.fit(RUN/"models"/name/source,{p:data[p] for p in domains},
                                model_pin(name, arm, source, pins), harness.soft_ce)
        del data
    check_models(pins)


def f_predictions(p):
    path = prior.RUN/"predictions"/f"{p}.json"
    stamp = path.with_suffix(".seal.json")
    release = read(prior.RUN/"release-seal.json")
    assert digest(stamp) == release["predictions"][p]
    assert digest(path) == read(stamp)["payload"] and not read(stamp)["labels_read"]
    return path


def predict():
    pins = locked()
    stamps = check_models(pins)
    sys.addaudithook(prior.blind)
    prior.configure_features(False)
    torch.set_float32_matmul_precision("high")
    models, sizes = {}, {}
    for name, factory in model_factories().items():
        models[name] = {}
        for s in SETTINGS:
            model = factory().eval().cuda()
            model.load_state_dict(load_file(RUN/"models"/name/s/"model.safetensors"))
            sizes[name] = sum(v.numel() for v in model.parameters())
            models[name][s] = model
    output = RUN/"predictions"
    output.mkdir(exist_ok=True)
    for p in PLATFORMS:
        native = iter(read(f_predictions(p)))
        items = []
        # The shared archive sets its root globally. Materialize paired iterators one shard at a time.
        expected = prior.batches(p,"val",{"banks":pins["parent_banks"]})
        perturb = ordinary_batches(p,"val")
        for (f_meta,f_arrays),(o_meta,o_arrays) in zip_longest(expected,perturb):
            assert f_meta["uids"] == o_meta["uids"]
            f_rows, f_features, switched = prior.hybrid(f_meta,f_arrays,prior.FIELDS[:3])
            o_rows = o_meta["arms"]["ordinary"]
            cached = {"equivalent":f_features,"ordinary":tuple(o_arrays[f"ordinary_{k}"] for k in prior.FIELDS[:3])}
            cuda = {kind:tuple(torch.as_tensor(a,device="cuda") for a in arr) for kind,arr in cached.items()}
            choices = {method:{s:harness.choose(m,cuda[TRAINS[method]],"argmax") for s,m in variants.items()}
                       for method,variants in models.items()}
            for i,(uid,f,o) in enumerate(zip(f_meta["uids"],f_rows,o_rows,strict=True)):
                baseline = next(native)
                assert uid == baseline["uid"] and f["boxes"] == o["equivalent"] == baseline["pool"]["F"]
                assert o["route"] == baseline["routes"]["F"] and bool(switched[i]) == baseline["switched"]
                pools = {**baseline["pool"],"single":o["single"],**{a:o["boxes"] if kind=="ordinary" else f["boxes"] for a,kind in TRAINS.items()}}
                chosen = {**baseline["selected"],"single":dict.fromkeys(SETTINGS,0),
                          **{m:{s:int(idx[i]) for s,idx in sc.items()} for m,sc in choices.items()}}
                assert all(0 <= j < len(pools[a]) for a,sc in chosen.items() for j in sc.values())
                items.append(dict(uid=uid,suffix=baseline["suffix"],pool=pools,selected=chosen,audit=o["counts"]))
        assert next(native,None) is None and not any(x is None for x in items)
        path = output/f"{p}.json"
        write(path,items)
        write(path.with_suffix(".seal.json"),dict(n=len(items),payload=digest(path),labels_read=False,
             lock=digest(RUN/"lock.json"),models=stamps,parameters=sizes,ordinary_bank=digest(bank_receipt(p,"val"))))
        print("Sealed all F controls",p,len(items),flush=True)


def score():
    pins = locked()
    models = check_models(pins)
    prior.configure_features(False)
    inv = read(TABLE/"inventory.json")
    records,seals = {},{}
    for p in PLATFORMS:
        path = RUN/"predictions"/f"{p}.json"
        stamp = path.with_suffix(".seal.json")
        s = read(stamp)
        assert s["payload"]==digest(path) and s["labels_read"] is False and s["models"]==models
        assert s["lock"]==digest(RUN/"lock.json") and s["ordinary_bank"]==digest(bank_receipt(p,"val"))
        assert s["n"]==inv["platforms"][p]["val"]["official_queries"]
        records[p],seals[p] = read(path),digest(stamp)
    harness.ALL_ARMS = ARMS
    scored,groups = {},{}
    with ProcessPoolExecutor(8,initializer=harness.init_worker) as workers:
        for p,rows in records.items():
            k = f"{p}-val"
            lab,rost = TABLE/"labels-offline"/f"{k}.json",TABLE/"inputs"/f"{k}.json"
            assert digest(lab)==inv["labels"][k] and digest(rost)==inv["inputs"][k]
            truth = {r["uid"]:r["box"] for r in read(lab)}
            people = {r["uid"]:r["recording"] for r in read(rost)}
            assert truth.keys()==people.keys()=={r["uid"] for r in rows}
            groups[p] = [people[r["uid"]] for r in rows]
            scored[p] = list(workers.map(harness.evaluate,((p,r,truth[r["uid"]]) for r in rows),chunksize=16))
            result = [dict(uid=r["uid"],**x) for r,x in zip(rows,scored[p],strict=True)]
            write(RUN/"predictions"/f"{p}.scores.json",result)
            print("Scored F controls",p,len(result),flush=True)
    agg = harness.aggregates(scored)
    full = read(prior.RUN/"results.json")["metrics"]
    assert all(agg[k][a]==full[k][a] for k in agg for a in ("D","F"))
    ci = {}
    for a in ARMS[1:]:
        values = {p:{tag:{s:np.array([r["s"]["official"][arm][s] for r in rows]) for s in SETTINGS}
                     for tag,arm in (("D",a),("F","F"))} for p,rows in scored.items()}
        detail = prior.paired_delta(values,{p:np.zeros(len(r),bool) for p,r in scored.items()},groups)
        ci[a] = {k:detail[k] for k in ("union","transfer")}
    audit = {p:{key:sum(r["audit"].get(key,0) for r in group) for key in {k for r in group for k in r["audit"]}}
             for p,group in records.items()}
    path = RUN/"results.json"
    write(path,dict(metrics=agg,full_minus_control_paired_ci95_pp=ci,models=models,parameters=s["parameters"],audit=audit))
    write(RUN/"release-seal.json",dict(lock=digest(RUN/"lock.json"),results=digest(path),predictions=seals))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("train-banks","val-banks","fit","predict","score"))
    cli.add_argument("--workers",type=int,default=12)
    args=cli.parse_args()
    if args.phase.endswith("-banks"):
        banks(args.phase.split("-")[0],args.workers)
    else:
        import fallback_study as prior
        trainer, harness = prior.trainer, prior.harness
        {"fit":fit,"predict":predict,"score":score}[args.phase]()
