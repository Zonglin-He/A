"""Fit four matched Verifiers with only the enclosing reference changed."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from enclosing import pool
from preflight import HERE, PLATFORMS, RUN, SETTINGS, TABLE, configure_features, digest, lock, prev, read, sweep, write
from predict_table import blind

archive=sweep.archive
driver=sweep.driver


def freeze():
    pins=lock()
    pre=read(RUN/"pretrain.json")
    assert pre["lock"]==digest(RUN/"lock.json") and pre["phase"]=="source_only_before_training"
    result=dict(study=digest(RUN/"lock.json"),source_preflight=digest(RUN/"pretrain.json"),
                runner=digest(Path(__file__)),baseline=pins["configuration"],geometry=pins["choice"],
                temperature=pins["temperature"])
    f=RUN/"fit-lock.json"
    if f.is_file():
        assert read(f)==result
    else:
        write(f,result)
    return result


def setup():
    archive.RUN=RUN
    archive.lock=lambda:{**lock(),**read(RUN/"fit-lock.json")}
    archive.initialize=prev.width.parent.initialize_bank
    archive.source_worker=driver.source_worker
    archive.val_worker=driver.val_worker
    driver.scaled=pool


def banks(split,workers):
    cfg=freeze()
    setup()
    geometry=cfg["geometry"]
    for platform in PLATFORMS:
        keys={geometry[platform],geometry["union"]} if split=="train" else set(geometry.values())
        archive.ARMS=tuple(sorted(keys))
        archive.build((f"{platform}-{split}",),workers)


def train():
    cfg=freeze()
    setup()
    from run import soft_ce
    configure_features(False)
    from fit import fit, install_source_guard, load_arrays
    from train_lean import archived_protocol
    import fit as trainer

    install_source_guard(RUN,TABLE)
    loaded={}
    for s,key in cfg["geometry"].items():
        use=PLATFORMS if s=="union" else (s,)
        for p in use:
            if (p,key) not in loaded:
                loaded[p,key]=load_arrays(driver.arrays(p,key),p)
        temperature=prev.TAUS[cfg["temperature"][s]]
        proof=dict(**cfg,key=key,tau=temperature,source={p:digest(archive.directory(f"{p}-train")/"seal.json") for p in use})
        with patch.object(trainer,"protocol",lambda:dict(archived_protocol(),utility_temperature=temperature)):
            fit(RUN/"models"/s,{p:loaded[p,key] for p in use},proof,soft_ce)


def checkpoints(cfg):
    paths={}
    for s,key in cfg["geometry"].items():
        home=RUN/"models"/s
        f,stamp=home/"model.safetensors",home/"seal.json"
        card=read(stamp)
        assert card["checkpoint"]==digest(f) and card["steps"]==1536
        assert card["pins"]["study"]==cfg["study"] and card["pins"]["key"]==key
        assert card["pins"]["tau"]==prev.TAUS[cfg["temperature"][s]]
        assert card["selected"]["threshold"]=="argmax"
        assert card["presentations"]==(dict.fromkeys(PLATFORMS,49152) if s=="union" else {s:147456})
        paths[s]=(f,digest(stamp))
    return paths


def predict():
    from run import choose
    cfg=freeze()
    setup()
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    geometry=cfg["geometry"]
    keys=list(dict.fromkeys(geometry.values()))
    paths=checkpoints(cfg)
    torch.set_float32_matmul_precision("high")
    models={}
    for s,(file,_) in paths.items():
        model=ExtentRanker().eval().cuda()
        model.load_state_dict(load_file(file))
        models[s]=model
    output=RUN/"predictions"
    output.mkdir(exist_ok=True)
    frozen=read(prev.RUN/"release-seal.json")["predictions"]
    for p in PLATFORMS:
        archived=prev.RUN/"predictions"/f"{p}.json"
        stamp=archived.with_suffix(".seal.json")
        assert digest(stamp)==frozen[p] and read(stamp)["payload"]==digest(archived)
        prior=iter(read(archived))
        rows=[]
        for meta,values in archive.batches(f"{p}-val"):
            assert set(meta["arms"])==set(keys)
            data={k:tuple(torch.as_tensor(values[f"{k}_{field}"],device="cuda") for field in ("nodes","edges","valid"))
                  for k in keys}
            selected={s:choose(model,data[geometry[s]],"argmax") for s,model in models.items()}
            for i,uid in enumerate(meta["uids"]):
                old=next(prior)
                assert old["uid"]==uid
                options={f"original_{k}":old["pool"][k] for k in keys}
                options.update({f"enclosing_{k}":meta["arms"][k][i]["boxes"] for k in keys})
                picks={f"original_{k}":old["selected"][k] for k in keys}
                picks.update({f"enclosing_{k}":{s:int(selected[s][i]) for s in SETTINGS if geometry[s]==k} for k in keys})
                audit={k:meta["arms"][k][i]["counts"] for k in keys}
                rows.append(dict(uid=uid,suffix=old["suffix"],pool=options,selected=picks,audit=audit))
        assert next(prior,None) is None and len(rows)==read(stamp)["n"]
        file=output/f"{p}.json"
        write(file,rows)
        write(file.with_suffix(".seal.json"),dict(n=len(rows),payload=digest(file),cfg=cfg,labels_read=False,
                                                 checkpoints={s:v[1] for s,v in paths.items()},archive=frozen[p]))
        print("Matched Val predictions sealed",p,len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("train-banks","val-banks","train","predict"))
    cli.add_argument("--workers",type=int,default=14)
    args=cli.parse_args()
    if args.phase.endswith("-banks"):
        banks(args.phase.split("-")[0],args.workers)
    else:
        {"train":train,"predict":predict}[args.phase]()
