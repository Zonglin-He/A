"""Predict with source-selected geometry and temperature, then score paired Val."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from param_calibration import DEFAULT, ORIGINAL, PLATFORMS, RUN, SETTINGS, TABLE, configure_features, digest, read, write
from metrics import ious
from predict_table import blind
from sweep import archive, driver, final, selected_bank, setup


def chunks(platform,key):
    root,arm=selected_bank(platform,key)
    iterator=archive.batches(f"{platform}-val")
    while True:
        with patch.object(archive,"RUN",root):
            item=next(iterator,None)
        if item is None:
            return
        meta,arrays=item
        yield meta["uids"],meta["arms"][arm],tuple(arrays[f"{arm}_{f}"] for f in ("nodes","edges","valid"))


def predict():
    from run import choose
    geometry,temperature,paths,conf=final()
    setup()
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    torch.set_float32_matmul_precision("high")
    models={}
    for s,(file,_) in paths.items():
        network=ExtentRanker().eval().cuda()
        network.load_state_dict(load_file(file))
        models[s]=network
    frozen=read(ORIGINAL/"release-seal.json")["prediction_seals"]
    output=RUN/"predictions"
    output.mkdir(exist_ok=True)
    keys=list(dict.fromkeys(geometry.values()))
    for p in PLATFORMS:
        path=ORIGINAL/"predictions"/f"{p}.json"
        stamp=path.with_suffix(".seal.json")
        assert digest(stamp)==frozen[p]
        assert read(stamp)["payload"]==digest(path)
        past=iter(read(path))
        records=[]
        batches=[chunks(p,k) for k in keys]
        for block in zip(*batches,strict=True):
            uids=block[0][0]
            assert all(uids==v[0] for v in block)
            proposed={k:meta for k,(_,meta,_) in zip(keys,block,strict=True)}
            features={k:tuple(torch.as_tensor(a,device="cuda") for a in arrays)
                      for k,(_,_,arrays) in zip(keys,block,strict=True)}
            picks={s:choose(m,features[geometry[s]],"argmax") for s,m in models.items()}
            for i,uid in enumerate(uids):
                prev=next(past)
                assert prev["uid"]==uid
                options={"original":prev["pool"]["w08"],**{k:v[i]["boxes"] for k,v in proposed.items()}}
                if DEFAULT in options:
                    assert options[DEFAULT]==options["original"]
                selected={"original":prev["selected"]["w08"]}
                selected.update({k:{s:int(picks[s][i]) for s in SETTINGS if geometry[s]==k} for k in keys})
                records.append(dict(uid=uid,suffix=prev["suffix"],pool=options,selected=selected))
        assert next(past,None) is None and len(records)==read(stamp)["n"]
        file=output/f"{p}.json"
        write(file,records)
        write(file.with_suffix(".seal.json"),dict(n=len(records),payload=digest(file),config=conf,
             evaluator=digest(Path(__file__)),checkpoints={s:m[1] for s,m in paths.items()},
             previous=frozen[p],labels_read=False))
        print("Predictions sealed",p,len(records),flush=True)


def evaluate_choices(job):
    from run import EVALUATOR, KINDS

    platform,row,truth=job
    unique={}
    indices={}
    for key,pool in row["pool"].items():
        keys=(None if box is None else tuple(box) for box in pool)
        indices[key]=[unique.setdefault(value,len(unique)) for value in keys]
    scores=ious(truth,{idx:box for box,idx in unique.items()},platform,row["suffix"],EVALUATOR)
    selected,oracle={},{}
    for kind in KINDS:
        selected[kind],oracle[kind]={},{}
        for key,pool_ids in indices.items():
            values=[scores[kind][i] for i in pool_ids]
            oracle[kind][key]=max(values)
            selected[kind][key]={s:values[i] for s,i in row["selected"][key].items()}
    return {"s":selected,"o":oracle}


def score():
    from run import init_worker

    geometry,temperature,paths,conf=final()
    setup()
    configure_features(False)
    inventory=read(TABLE/"inventory.json")
    baseline=read(ORIGINAL/"results.json")["metrics"]
    seals,records,groups,releases={},{},{},{}
    for p in PLATFORMS:
        file=RUN/"predictions"/f"{p}.json"
        stamp=file.with_suffix(".seal.json")
        proof=read(stamp)
        assert not proof["labels_read"] and proof["config"]==conf and proof["payload"]==digest(file)
        assert proof["evaluator"]==digest(Path(__file__))
        assert proof["n"]==inventory["platforms"][p]["val"]["official_queries"]
        assert proof["checkpoints"]=={s:m[1] for s,m in paths.items()}
        releases[p]=read(file)
        seals[p]=digest(stamp)
    with ProcessPoolExecutor(14,initializer=init_worker) as executor:
        for p,rows in releases.items():
            labels=TABLE/"labels-offline"/f"{p}-val.json"
            data=TABLE/"inputs"/f"{p}-val.json"
            assert digest(labels)==inventory["labels"][f"{p}-val"] and digest(data)==inventory["inputs"][f"{p}-val"]
            truth={r["uid"]:r["box"] for r in read(labels)}
            recordings={r["uid"]:r["recording"] for r in read(data)}
            assert truth.keys()==recordings.keys()=={r["uid"] for r in rows}
            records[p]=list(executor.map(evaluate_choices,((p,r,truth[r["uid"]]) for r in rows),chunksize=12))
            groups[p]=[recordings[r["uid"]] for r in rows]
            print("Paired Val scored",p,len(rows),flush=True)
    modes={}
    for kind in ("official","oriented"):
        modes[kind]={}
        for setting,k in geometry.items():
            a={p:np.array([x["s"][kind]["original"][setting] for x in r]) for p,r in records.items()}
            b={p:np.array([x["s"][kind][k][setting] for x in r]) for p,r in records.items()}
            oracle={p:np.array([x["o"][kind][k] for x in r]) for p,r in records.items()}
            original=driver.combined(a)
            assert original==baseline[kind][setting]["tuned"]
            if k==DEFAULT:
                assert driver.combined(oracle)==baseline[kind][setting]["oracle"]
            assert all(np.all(b[p]<=oracle[p]) for p in PLATFORMS)
            rescues=sum(int(((a[p]<=.5)&(b[p]>.5)).sum()) for p in PLATFORMS)
            losses=sum(int(((a[p]>.5)&(b[p]<=.5)).sum()) for p in PLATFORMS)
            modes[kind][setting]=dict(original=original,tuned=driver.combined(b),oracle=driver.combined(oracle),
                original_oracle=baseline[kind][setting]["oracle"],rescued=rescues,lost=losses,
                **driver.interval({p:(a[p],b[p]) for p in PLATFORMS},groups))
    write(RUN/"results.json", dict(metrics=modes,chosen=dict(geometry=geometry,temperature=temperature,sha=conf),
          predictions=seals,checkpoints={s:x[1] for s,x in paths.items()},labels_after_freeze=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("predict","score"))
    args=cli.parse_args()
    {"predict":predict,"score":score}[args.phase]()
