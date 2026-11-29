"""Seal all four frozen verifier predictions on each complete official Val split."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch

from common import PLATFORMS, RUN, SOURCES, digest, read, write
from features import bank, configure_features
from train_models import PROTOCOL, predict_indices, protocol


def blind(event,args):
    if event=="open" and isinstance(args[0],(str,bytes,Path)):
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(RUN/"labels-offline") or p.name=="meta_info.json":
            raise PermissionError(f"Val labels blocked in prediction: {p}")


def predictors():
    from extent_core import ExtentRanker

    models, pins = {},{}
    for name in SOURCES:
        directory = RUN/"models"/name
        p = directory/"seal.json"
        lock = read(p)
        assert lock["pins"]["protocol"]==digest(PROTOCOL)
        checkpoint = directory/"model.safetensors"
        assert lock["checkpoint"]==digest(checkpoint)
        m=ExtentRanker().cuda()
        m.load_state_dict(load_file(checkpoint))
        models[name]=(m.eval(),lock["selected"]["threshold"])
        pins[name] = digest(p)
    return models,pins


def choose(model,threshold,data):
    nodes,edges,valid = (torch.as_tensor(data[k],device="cuda") for k in ("nodes","edges","valid"))
    raw = predict_indices(model,nodes,edges,valid,batch_size=64)
    if threshold is None:
        return np.zeros(len(nodes),int)
    return np.where(raw[:,1]>threshold,raw[:,0].astype(int),0)


def predict(platform, models, pins):
    name = f"{platform}-val"
    rosters = read(RUN/"inventory.json")
    expected = rosters["platforms"][platform]["val"]["official_queries"]
    lock = RUN/"banks"/name/"seal.json"
    assert read(lock)["label_free"]
    out = []
    start = perf_counter()
    for views,data in bank(name):
        answers = {k:choose(model,threshold,data) for k,(model,threshold) in models.items()}
        for i,row in enumerate(views):
            out.append(dict(uid=row["uid"], suffix=row["suffix"], recording=row["recording"], route=row["route"],
                            parses=row["parses"], native=row["native"], alternatives=len(row["pool"]),
                            ours={k:row["pool"][ids[i]] for k,ids in answers.items()},
                            replaced={k:bool(ids[i]) for k,ids in answers.items()}))
    assert len(out)==expected and len({r["uid"] for r in out})==expected
    p = RUN/"predictions"/f"{platform}.json"
    receipt = p.with_suffix(".seal.json")
    write(p,out)
    write(receipt,dict(platform=platform,n=expected,labels_read=False,payload=digest(p),
                        bank=digest(lock),protocol=digest(PROTOCOL),models=pins,seconds=perf_counter()-start))
    print("Target prediction seal",platform,len(out),digest(p),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--platforms",nargs="+",choices=PLATFORMS,default=PLATFORMS)
    args=cli.parse_args()
    sys.addaudithook(blind)
    configure_features(False)
    protocol()
    torch.set_float32_matmul_precision("high")
    (RUN/"predictions").mkdir(exist_ok=True)
    models,pins = predictors()
    for platform in args.platforms:
        predict(platform,models,pins)
