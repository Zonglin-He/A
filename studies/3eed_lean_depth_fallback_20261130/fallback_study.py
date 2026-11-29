"""Replay sealed D and C candidates for the single support-fallback intervention."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from candidate_entry import HERE
from screen import RUN as PREVIOUS, PLATFORMS, TABLE, blind, configure_features, digest, read, write
import run as harness
import matched
import fit as trainer

RUN = TABLE.parent/"3eed-lean-depth-fallback-20261130"
SETTINGS = matched.SETTINGS
FIELDS = ("nodes","edges","valid","labels")


def lock():
    pins = matched.lock()
    release = read(PREVIOUS/"release-seal.json")
    assert digest(PREVIOUS/"results.json")==release["results"]
    assert digest(PREVIOUS/"lock.json")==release["lock"]
    assert {"C","D"}<=set(pins["arms"])
    locks = {p:{t:digest(PREVIOUS/"banks"/f"{p}-{t}"/"seal.json") for t in ("train","val")} for p in PLATFORMS}
    models=matched.model_receipts(pins)["D"]
    value=dict(parent=digest(PREVIOUS/"release-seal.json"), banks=locks, baseline=models,
               codes={f.name:digest(f) for f in (Path(__file__), HERE/"candidate_entry.py",HERE/"PROTOCOL.json")})
    RUN.mkdir(parents=True,exist_ok=True)
    file=RUN/"lock.json"
    if file.exists():
        assert read(file)==value
    else:
        write(file,value)
    return value


def switches(depth, tree):
    for a,b in zip(depth,tree,strict=True):
        if a["route"].startswith("missing"):
            assert a["route"]==b["route"]
    return np.array([a["route"]=="physical" and b["route"]=="qwen_fallback"
                     for a,b in zip(depth,tree,strict=True)], dtype=bool)


def hybrid(meta, arrays, fields):
    depth, tree = (meta["arms"][a] for a in ("C","D"))
    choose = switches(depth,tree)
    merged = []
    for a,b,used in zip(depth,tree,choose,strict=True):
        if "uid" in a:
            assert all(a[k]==b[k] for k in ("uid","mode","role","recording"))
        merged.append(a if used else b)
    features = []
    for k in fields:
        result = arrays[f"D_{k}"].copy()
        result[choose] = arrays[f"C_{k}"][choose]
        features.append(result)
    assert features[2].sum(axis=1).max()<=18
    return merged, tuple(features), choose


def batches(p, split, pins):
    source = PREVIOUS/"banks"/f"{p}-{split}"/"seal.json"
    assert digest(source)==pins["banks"][p][split]
    matched.archive.RUN = PREVIOUS
    yield from matched.archive.batches(f"{p}-{split}")


def training_features(p,pins):
    for meta, arrays in batches(p,"train",pins):
        rows,features,_=hybrid(meta,arrays,FIELDS)
        yield rows,features


def checkpoint_path(s):
    return RUN/"models"/s/"model.safetensors"


def checkpoints(pins):
    out={}
    for s in SETTINGS:
        f=checkpoint_path(s)
        stamp=f.with_name("seal.json")
        receipt=read(stamp)
        assert receipt["checkpoint"]==digest(f) and receipt["steps"]==1536
        assert receipt["pins"]["lock"]==digest(RUN/"lock.json")
        assert receipt["selected"]["threshold"]=="argmax"
        assert receipt["presentations"]==(dict.fromkeys(PLATFORMS,49152) if s=="union" else {s:147456})
        assert receipt["pins"]["bank"]=={p:pins["banks"][p]["train"] for p in (PLATFORMS if s=="union" else (s,))}
        out[s]=digest(stamp)
    return out


def train():
    pins=lock()
    configure_features(False)
    from train_lean import archived_protocol

    trainer.install_source_guard(RUN,PREVIOUS,TABLE)
    source={p:trainer.load_arrays(training_features(p,pins),p) for p in PLATFORMS}
    with patch.object(trainer,"protocol",lambda:dict(archived_protocol(),utility_temperature=.025)):
        for s in SETTINGS:
            domains=PLATFORMS if s=="union" else (s,)
            binding=dict(arm="F",setting=s,bank={p:pins["banks"][p]["train"] for p in domains},
                         lock=digest(RUN/"lock.json"),tau=.025)
            trainer.fit(checkpoint_path(s).parent,{p:source[p] for p in domains},binding,harness.soft_ce)
    checkpoints(pins)


def predict():
    pins=lock()
    verify=checkpoints(pins)
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    models={}
    torch.set_float32_matmul_precision("high")
    for s in SETTINGS:
        m=ExtentRanker().eval().cuda()
        m.load_state_dict(load_file(checkpoint_path(s)))
        models[s]=m
    old_seal=read(PREVIOUS/"release-seal.json")
    output=RUN/"predictions"
    output.mkdir(exist_ok=True)
    for p in PLATFORMS:
        path=PREVIOUS/"predictions"/f"{p}.json"
        seal=path.with_suffix(".seal.json")
        assert digest(seal)==old_seal["predictions"][p] and read(seal)["payload"]==digest(path)
        parent=iter(read(path))
        rows=[]
        for meta, arrays in batches(p,"val",pins):
            merged,features,used=hybrid(meta,arrays,FIELDS[:3])
            cuda=tuple(torch.as_tensor(v,device="cuda") for v in features)
            ranks={s:harness.choose(model,cuda,"argmax") for s,model in models.items()}
            for i,(uid,m) in enumerate(zip(meta["uids"],merged,strict=True)):
                base=next(parent)
                assert uid==base["uid"]
                arm="C" if used[i] else "D"
                assert m["boxes"]==base["pool"][arm]
                assert meta["arms"]["D"][i]["route"]==base["routes"]["D"]
                selected={s:int(j[i]) for s,j in ranks.items()}
                assert max(selected.values())<len(m["boxes"])
                rows.append(dict(uid=uid,suffix=base["suffix"], switched=bool(used[i]),
                    pool={"D":base["pool"]["D"],"F":m["boxes"]},
                    selected={"D":base["selected"]["D"],"F":selected},
                    routes={"D":base["routes"]["D"],"F":"depth_recovery" if used[i] else m["route"]},
                    counters={"D":base["counters"]["D"],"F":m["counts"]}))
        assert next(parent,None) is None and len(rows)==read(seal)["n"]
        destination=output/f"{p}.json"
        write(destination, rows)
        write(destination.with_suffix(".seal.json"),dict(payload=digest(destination),n=len(rows),labels_read=False,
                checkpoint=verify, baseline=pins["baseline"], bank=pins["banks"][p]["val"],lock=digest(RUN/"lock.json")))
        print("Sealed D/F",p,len(rows),sum(r["switched"] for r in rows),flush=True)


def summarize_screen():
    from score_table import summary

    previous=read(PREVIOUS/"selection.json")
    result={}
    for p in PLATFORMS:
        group=read(PREVIOUS/"screen"/f"{p}.metrics.json")
        depth=[r["arms"]["C"] for r in group]
        tree=[r["arms"]["D"] for r in group]
        use_depth=switches(depth,tree)
        oracles={"D":summary(np.array([r["official"] for r in tree])),
                 "F":summary(np.array([(a if use else b)["official"]
                                       for a,b,use in zip(depth,tree,use_depth,strict=True)]))}
        assert oracles["D"]==previous["oracle"][p]["D"]["official"]
        result[p]=dict(n=len(group),recovered=int(use_depth.sum()),metrics=oracles)
    return result


def paired_delta(values, masks, recordings):
    from score_table import summary

    def difference(a,b):
        return {"acc25":(b>.25).astype(float)-(a>.25), "acc50":(b>.50).astype(float)-(a>.50), "miou":b-a}
    units={}
    for i,p in enumerate(PLATFORMS):
        _,labels=np.unique(recordings[p],return_inverse=True)
        counts=np.bincount(labels)
        draws=np.random.default_rng(20261130+i).integers(len(counts),size=(10000,len(counts)))
        units[p]=(labels,draws,counts[draws].sum(1))
    union_num,union_den = dict.fromkeys(("acc25","acc50","miou"),0), 0
    transfers={k:[] for k in union_num}
    partitions={}
    for p in PLATFORMS:
        a,b=values[p]["D"]["union"],values[p]["F"]["union"]
        mask=masks[p]
        partitions[p]={}
        for name, subset in (("recovered",mask),("unchanged_pool",~mask)):
            if subset.any():
                partitions[p][name]={a_:summary(x[subset]) for a_,x in (("D",a),("F",b))}
        labels,draws,den=units[p]
        union_den+=den
        for k,v in difference(a,b).items():
            union_num[k]+=np.bincount(labels,weights=v)[draws].sum(1)
        for s in PLATFORMS:
            if s==p:
                continue
            shift=difference(values[p]["D"][s],values[p]["F"][s])
            for k,v in shift.items():
                transfers[k].append(np.bincount(labels,weights=v)[draws].sum(1)/den)
    interval=lambda v:list(map(float,np.quantile(100*v,[.025,.975])))
    return dict(union={k:interval(v/union_den) for k,v in union_num.items()},
                transfer={k:interval(np.mean(v,axis=0)) for k,v in transfers.items()}, groups=partitions)


def score():
    pins=lock()
    review=checkpoints(pins)
    configure_features(False)
    inventory=read(TABLE/"inventory.json")
    payload, stamps = {},{}
    for p in PLATFORMS:
        f=RUN/"predictions"/f"{p}.json"
        stamp=f.with_suffix(".seal.json")
        seal=read(stamp)
        assert seal["payload"]==digest(f) and not seal["labels_read"]
        assert seal["lock"]==digest(RUN/"lock.json") and seal["checkpoint"]==review
        assert seal["baseline"]==pins["baseline"] and seal["bank"]==pins["banks"][p]["val"]
        assert seal["n"]==inventory["platforms"][p]["val"]["official_queries"]
        payload[p]=read(f)
        stamps[p]=digest(stamp)
    harness.ALL_ARMS=("D","F")
    scored, people={},{}
    with ProcessPoolExecutor(8,initializer=harness.init_worker) as ex:
        for p,rows in payload.items():
            part=f"{p}-val"
            labels=TABLE/"labels-offline"/f"{part}.json"
            roster=TABLE/"inputs"/f"{part}.json"
            assert digest(labels)==inventory["labels"][part] and digest(roster)==inventory["inputs"][part]
            truth={r["uid"]:r["box"] for r in read(labels)}
            recording={r["uid"]:r["recording"] for r in read(roster)}
            assert set(truth)==set(recording)=={r["uid"] for r in rows} and len(truth)==len(rows)
            people[p]=[recording[r["uid"]] for r in rows]
            scored[p]=list(ex.map(harness.evaluate,((p,r,truth[r["uid"]]) for r in rows),chunksize=16))
            write(RUN/"predictions"/f"{p}.scores.json",scored[p])
    final=harness.aggregates(scored)
    old=read(PREVIOUS/"results.json")["metrics"]
    assert all(x["D"]==old[k]["D"] for k,x in final.items())
    values={p:{a:{s:np.asarray([r["s"]["official"][a][s] for r in group]) for s in SETTINGS} for a in ("D","F")}
            for p,group in scored.items()}
    masks={p:np.array([r["switched"] for r in rows]) for p,rows in payload.items()}
    result=dict(source_screen=summarize_screen(),metrics=final, seals=stamps, switched={p:int(v.sum()) for p,v in masks.items()},
              n=sum(map(len,payload.values())), paired=paired_delta(values,masks,people),
              usage=harness.count_records(payload,scored), model_receipts=review)
    write(RUN/"results.json",result)
    write(RUN/"release-seal.json",dict(lock=digest(RUN/"lock.json"), results=digest(RUN/"results.json"), predictions=stamps))
    print({a:(v["settings"]["union"]["pooled"],v["cross_macro"]) for a,v in final["official"].items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("train","predict","score"))
    {"train":train,"predict":predict,"score":score}[cli.parse_args().phase]()
