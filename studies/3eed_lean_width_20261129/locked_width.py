"""Rebuild and evaluate only the widths selected on the official source calibration sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from calibrate import (ARMS, DEFAULT, HERE, PLATFORMS, RUN, SETTINGS, TABLE, decision,
                       digest, lock, parent, read, scaled, write)
from predict_table import blind
from score_table import avg, summary

archive = parent.archive


def frozen():
    pins=lock()
    selected=decision()
    refs=dict(calibration=digest(RUN/"choice.json"), runner=digest(Path(__file__)),
              protocol=pins["protocol"], lock=digest(RUN/"lock.json"))
    path=RUN/"fit-lock.json"
    if path.exists():
        assert read(path)==refs
    else:
        write(path,refs)
    return selected,refs


def source_view(frame,replies,arm):
    return scaled(frame,replies,arm)[:3]


def source_worker(job):
    output={}
    for arm in archive.ARMS:
        with patch("extent_attention_entry.extent_pool",partial(source_view,arm=arm)):
            output[arm]=archive.train_case(job)
    return output


def val_worker(job):
    from extent_core import describe_pool

    row,replies=job
    result={}
    for arm in archive.ARMS:
        if replies is None:
            boxes,context,meta,counts=[None],None,{"readout":"missing_input"},{}
        else:
            boxes,context,meta,counts=scaled(row["frame"],replies,arm,audit=True)
        nodes,edges,valid=archive.empty()
        n=len(boxes)
        assert 1<=n<=len(valid)
        valid[:n]=True
        if n>1:
            nodes[:n],edges[:n,:n]=describe_pool(context,boxes,False)
        result[arm]=[(dict(boxes=boxes,route=meta["readout"],counts=counts),(nodes,edges,valid))]
    return result


def setup():
    archive.RUN=RUN
    archive.lock=lambda:{**lock(), **read(RUN/"fit-lock.json")}
    archive.initialize=parent.initialize_bank
    archive.source_worker=source_worker
    archive.val_worker=val_worker


def banks(which, workers):
    chosen,_=frozen()
    setup()
    for p in PLATFORMS:
        arms={chosen[p],chosen["union"]} if which=="train" else set(chosen.values())
        archive.ARMS=tuple(a for a in ARMS if a!=DEFAULT and a in arms)
        if archive.ARMS:
            print("Selected widths for",p,which,archive.ARMS,flush=True)
            archive.build((f"{p}-{which}",),workers)


def arrays(platform,arm):
    for meta, data in archive.batches(f"{platform}-train"):
        yield meta["arms"][arm],tuple(data[f"{arm}_{f}"] for f in ("nodes","edges","valid","labels"))


def train():
    chosen,refs=frozen()
    setup()
    from run import soft_ce
    archive.configure_features(False)
    from fit import fit, install_source_guard, load_arrays
    from train_lean import archived_protocol

    import fit as trainer
    install_source_guard(RUN,TABLE)
    loaded={}
    for setting,arm in chosen.items():
        if arm==DEFAULT:
            continue
        platforms=PLATFORMS if setting=="union" else (setting,)
        for p in platforms:
            if (p,arm) not in loaded:
                loaded[p,arm]=load_arrays(arrays(p,arm),p)
        pin=dict(**refs,width=arm,source={p:digest(archive.directory(f"{p}-train")/"seal.json") for p in platforms})
        with patch.object(trainer,"protocol",archived_protocol):
            fit(RUN/"models"/setting,{p:loaded[p,arm] for p in platforms},pin,soft_ce)


def model_paths(chosen,refs):
    result={}
    original=read(parent.RUN/"release-seal.json")["checkpoint_seals"]["lean"]
    for setting,arm in chosen.items():
        folder=(parent.RUN/"models"/"lean"/setting) if arm==DEFAULT else RUN/"models"/setting
        proof=folder/"seal.json"
        file=folder/"model.safetensors"
        receipt=read(proof)
        assert receipt["checkpoint"]==digest(file) and receipt["steps"]==1536
        assert receipt["selected"]["threshold"]=="argmax"
        assert receipt["presentations"]==(dict.fromkeys(PLATFORMS,49152) if setting=="union" else {setting:147456})
        if arm==DEFAULT:
            assert digest(proof)==original[setting]
        else:
            assert receipt["pins"]["calibration"]==refs["calibration"] and receipt["pins"]["width"]==arm
        result[setting]=(file,digest(proof))
    return result


def predict():
    chosen,refs=frozen()
    setup()
    sys.addaudithook(blind)
    archive.configure_features(False)
    from extent_core import ExtentRanker
    from fit import choose

    unique=sorted(set(chosen.values())-{DEFAULT})
    paths=model_paths(chosen,refs)
    torch.set_float32_matmul_precision("high")
    models={}
    for setting,arm in chosen.items():
        if arm!=DEFAULT:
            model=ExtentRanker().eval().cuda()
            model.load_state_dict(load_file(paths[setting][0]))
            models[setting]=model
    inventory=read(TABLE/"inventory.json")
    original=read(parent.RUN/"release-seal.json")["predictions"]
    prediction=RUN/"predictions"
    prediction.mkdir(exist_ok=True)
    for p in PLATFORMS:
        path=parent.RUN/"predictions"/f"{p}.json"
        stamp=path.with_suffix(".seal.json")
        assert digest(stamp)==original[p] and read(stamp)["sealed"]==digest(path)
        rows=read(path)
        assert len(rows)==inventory["platforms"][p]["val"]["official_queries"]
        if unique:
            records=[]
            for meta,data in archive.batches(f"{p}-val"):
                assert sorted(meta["arms"])==unique
                predictions={}
                for setting,model in models.items():
                    prefix=chosen[setting]
                    inputs=tuple(torch.as_tensor(data[f"{prefix}_{name}"],device="cuda") for name in ("nodes","edges","valid"))
                    predictions[setting]=choose(model,inputs,"argmax")
                for i,uid in enumerate(meta["uids"]):
                    row=rows[len(records)]
                    assert row["uid"]==uid
                    row["pool"]={"original":row["pool"]["lean"],**{a:meta["arms"][a][i]["boxes"] for a in unique}}
                    old=row["selected"]["lean"]
                    row["selected"]={"original":old,**{a:{s:int(predictions[s][i]) for s in models if chosen[s]==a} for a in unique}}
                    row["counters"]={}
                    row["routes"]={}
                    records.append(row)
            assert len(records)==len(rows)
        else:
            records=[dict(uid=r["uid"],suffix=r["suffix"],pool={"original":r["pool"]["lean"]},
                          selected={"original":r["selected"]["lean"]}) for r in rows]
        f=prediction/f"{p}.json"
        write(f,records)
        write(f.with_suffix(".seal.json"),dict(n=len(records),payload=digest(f),lock=refs,
                    checkpoints={k:v[1] for k,v in paths.items()},selected=chosen,labels_read=False))
        print("Width-tuned predictions sealed",p,len(records),flush=True)


def interval(pairs, recordings):
    rng=np.random.default_rng(8915)
    sums=np.zeros((5000,2))
    counts=np.zeros(5000)
    for p, (a,b) in pairs.items():
        files,ids=np.unique(recordings[p],return_inverse=True)
        n=np.bincount(ids)
        effects=np.column_stack((b-a,(b>.5).astype(float)-(a>.5).astype(float)))
        totals=np.array([np.bincount(ids,weights=x) for x in effects.T]).T
        draws=rng.integers(0,len(files),(5000,len(files)))
        sums+=totals[draws].sum(axis=1)
        counts+=n[draws].sum(axis=1)
    ci=np.quantile(100*sums/counts[:,None],[.025,.975],axis=0).T
    return dict(miou_ci=ci[0].tolist(),acc50_ci=ci[1].tolist())


def combined(arrays):
    rows={p:summary(v) for p,v in arrays.items()}
    return dict(per_platform=rows, pooled=summary(np.concatenate(list(arrays.values()))), macro=avg(list(rows.values())))


def score():
    chosen,refs=frozen()
    setup()
    archive.configure_features(False)
    from run import evaluate, init_worker

    paths=model_paths(chosen,refs)
    inventory=read(TABLE/"inventory.json")
    payloads,seals={},{}
    for p in PLATFORMS:
        f=RUN/"predictions"/f"{p}.json"
        stamp=f.with_suffix(".seal.json")
        seal=read(stamp)
        assert not seal["labels_read"] and seal["lock"]==refs and seal["selected"]==chosen
        assert seal["checkpoints"]=={s:v[1] for s,v in paths.items()}
        assert seal["payload"]==digest(f) and seal["n"]==inventory["platforms"][p]["val"]["official_queries"]
        payloads[p]=read(f)
        seals[p]=digest(stamp)
    base=read(parent.RUN/"results.json")["evaluation"]
    original_name="original"
    records,groups={},{}
    with ProcessPoolExecutor(14,initializer=init_worker) as workers:
        for p,rows in payloads.items():
            name=f"{p}-val"
            labels=TABLE/"labels-offline"/f"{name}.json"
            data=TABLE/"inputs"/f"{name}.json"
            assert digest(labels)==inventory["labels"][name] and digest(data)==inventory["inputs"][name]
            truth={x["uid"]:x["box"] for x in read(labels)}
            recording={x["uid"]:x["recording"] for x in read(data)}
            assert truth.keys()==recording.keys()=={r["uid"] for r in rows}
            records[p]=list(workers.map(evaluate,((p,r,truth[r["uid"]]) for r in rows),chunksize=12))
            groups[p]=[recording[r["uid"]] for r in rows]
            print("Scored after width lock",p,len(rows),flush=True)
    result={}
    for kind in ("official","oriented"):
        result[kind]={}
        for s,a in chosen.items():
            k=original_name if a==DEFAULT else a
            old={p:np.array([row["s"][kind][original_name][s] for row in records[p]]) for p in PLATFORMS}
            new={p:np.array([row["s"][kind][k][s] for row in records[p]]) for p in PLATFORMS}
            oracle={p:np.array([row["o"][kind][k] for row in records[p]]) for p in PLATFORMS}
            prior=combined(old)
            assert prior==base[kind]["lean"]["settings"][s]
            assert all(np.all(new[p]<=oracle[p]) for p in PLATFORMS)
            rescued=sum(int(((old[p]<=.5)&(new[p]>.5)).sum()) for p in PLATFORMS)
            regressed=sum(int(((old[p]>.5)&(new[p]<=.5)).sum()) for p in PLATFORMS)
            result[kind][s]=dict(original=prior,tuned=combined(new),oracle=combined(oracle),rescued=rescued,
                                regressed=regressed,**interval({p:(old[p],new[p]) for p in PLATFORMS},groups))
    write(RUN/"results.json",dict(metrics=result,source_choice=read(RUN/"choice.json"),prediction_seals=seals,
         archive_oracle={kind:data["lean"]["oracle"] for kind,data in base.items()},
         checkpoints={s:v[1] for s,v in paths.items()},val_scored_after_freeze=True,fit_lock=refs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("train-banks","val-banks","train","predict","score"))
    p.add_argument("--workers",type=int,default=14)
    opt=p.parse_args()
    if opt.phase.endswith("-banks"):
        banks(opt.phase.split("-")[0],opt.workers)
    else:
        {"train":train,"predict":predict,"score":score}[opt.phase]()
