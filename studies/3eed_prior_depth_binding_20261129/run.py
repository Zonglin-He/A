"""Train matched verifiers, seal predictions, and score candidate Oracles."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from depth_data import ABLATION, ALL_ARMS, ARMS, BASE, HERE, PLATFORMS, PROTOCOL, RUN, SETTINGS, TABLE, TRIAL
from depth_data import batches, configure_features, digest, directory, lock, read, write
from prepare import TRIAL_CODE, batches as baseline_batches

sys.path.insert(0,str(TRIAL_CODE))
from evaluate import soft_ce
from fit import choose, fit, install_source_guard, load_arrays
from metrics import init_evaluator, ious
from predict_table import blind
from score_table import avg, summary

KINDS=("official","oriented")
EVALUATOR=None


def source_batches(p,arm):
    for info,arrays in batches(f"{p}-train"):
        yield info["arms"][arm],tuple(arrays[f"{arm}_{f}"] for f in ("nodes","edges","valid","labels"))


def train(arms):
    lock()
    install_source_guard(RUN,BASE,TABLE,ABLATION,TRIAL)
    configure_features(False)
    for arm in arms:
        data={p:load_arrays(source_batches(p,arm),p) for p in PLATFORMS}
        for setting in SETTINGS:
            sources=PLATFORMS if setting=="union" else (setting,)
            pins=dict(lock=digest(RUN/"lock.json"),program=digest(Path(__file__)),
                      source={p:digest(directory(f"{p}-train")/"seal.json") for p in sources},arm=arm)
            fit(RUN/"models"/arm/setting,{p:data[p] for p in sources},pins,soft_ce)


def model_seals():
    result={}
    for a in ARMS:
        result[a]={}
        for setting in SETTINGS:
            home=RUN/"models"/a/setting
            f=home/"seal.json"
            info=read(f)
            assert info["checkpoint"]==digest(home/"model.safetensors")
            assert info["pins"]["lock"]==digest(RUN/"lock.json") and info["pins"]["program"]==digest(Path(__file__))
            assert info["selected"]["threshold"]=="argmax" and info["steps"]==1536
            assert info["presentations"]==(dict.fromkeys(PLATFORMS,49152) if setting=="union" else {setting:147456})
            result[a][setting]=digest(f)
    return result


def predict():
    prior=lock()
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    models={}
    provenance=model_seals()
    torch.set_float32_matmul_precision("high")
    for a in ARMS:
        models[a]={}
        for setting in SETTINGS:
            model=ExtentRanker().eval().cuda()
            model.load_state_dict(load_file(RUN/"models"/a/setting/"model.safetensors"))
            models[a][setting]=model
    output=RUN/"predictions"
    output.mkdir(exist_ok=True)
    inv=read(TABLE/"inventory.json")
    release=read(BASE/"release-seal.json")
    for platform in PLATFORMS:
        part=f"{platform}-val"
        past=BASE/"predictions"/f"{platform}.json"
        stamp=past.with_suffix(".seal.json")
        assert digest(stamp)==release["predictions"][platform]
        assert read(stamp)["payload"]==digest(past)
        old=iter(read(past))
        geometry=TRIAL/"banks"/part/"seal.json"
        assert digest(geometry)==read(BASE/"predictions"/f"{platform}.seal.json")["bank"]
        stamp=directory(part)/"seal.json"
        assert read(stamp)["pins"]["label_free"] and read(geometry)["label_free"]
        all_rows=[]
        for (meta,arrays),(reference,_) in zip(batches(part),baseline_batches(part),strict=True):
            assert meta["uids"]==reference["uids"]
            picks={}
            for a in ARMS:
                data=tuple(torch.as_tensor(arrays[f"{a}_{field}"],device="cuda") for field in ("nodes","edges","valid"))
                picks[a]={k:choose(model,data,"argmax") for k,model in models[a].items()}
            for i,uid in enumerate(meta["uids"]):
                anchor=next(old)
                assert uid==anchor["uid"]
                frozen=reference["arms"]["extent"][i]
                options={"baseline":frozen["pool"],**{a:meta["arms"][a][i]["boxes"] for a in ARMS}}
                selected={"baseline":{k:options["baseline"].index(anchor["ours"][k]) for k in SETTINGS}}
                selected.update({a:{k:int(picks[a][k][i]) for k in SETTINGS} for a in ARMS})
                counters={"baseline":frozen["audit"],**{a:meta["arms"][a][i]["counts"] for a in ARMS}}
                routes={"baseline":frozen["route"],**{a:meta["arms"][a][i]["route"] for a in ARMS}}
                all_rows.append(dict(uid=uid,suffix=anchor["suffix"],pool=options,selected=selected,
                                     counters=counters,routes=routes))
        assert next(old,None) is None and len(all_rows)==inv["platforms"][platform]["val"]["official_queries"]
        f=output/f"{platform}.json"
        write(f,all_rows)
        write(f.with_suffix(".seal.json"),dict(n=len(all_rows),sealed=digest(f),checkpoints=provenance,
                    source_lock=prior,bank=digest(stamp),baseline_bank=digest(geometry),labels_read=False))
        print("All predictions and candidate pools sealed",platform,len(all_rows),flush=True)


def init_worker():
    global EVALUATOR
    torch.set_num_threads(1)
    EVALUATOR=init_evaluator()


def evaluate(job):
    platform,row,truth=job
    unique={}
    mapping={}
    for a,pool in row["pool"].items():
        mapping[a]=[unique.setdefault(None if box is None else tuple(box),len(unique)) for box in pool]
    values=ious(truth,{idx:box for box,idx in unique.items()},platform,row["suffix"],EVALUATOR)
    selected={}
    oracle={}
    for kind in KINDS:
        selected[kind]={}
        oracle[kind]={}
        for arm,indices in mapping.items():
            scores=[values[kind][key] for key in indices]
            oracle[kind][arm]=max(scores)
            selected[kind][arm]={k:scores[i] for k,i in row["selected"][arm].items()}
    union_error={}
    for a,pool in row["pool"].items():
        box=pool[row["selected"][a]["union"]]
        union_error[a]=None if box is None else box[2]-truth[2]
    return dict(s=selected,o=oracle,z=union_error)


def summarize_by_target(arrays):
    return dict(per_platform={p:summary(v) for p,v in arrays.items()},
                pooled=summary(np.concatenate(list(arrays.values()))),
                macro=avg([summary(v) for v in arrays.values()]))


def aggregates(scored):
    sheets={}
    for kind in KINDS:
        by_arm={}
        for arm in ALL_ARMS:
            by_setting={}
            for setting in SETTINGS:
                arrays={p:np.array([x["s"][kind][arm][setting] for x in records]) for p,records in scored.items()}
                score=summarize_by_target(arrays)
                by_setting[setting]=score
            oracle=summarize_by_target({p:np.array([x["o"][kind][arm] for x in records])
                                        for p,records in scored.items()})
            cross=avg([by_setting[s]["per_platform"][t] for s in PLATFORMS for t in PLATFORMS if s!=t])
            assert all(oracle["pooled"]["miou"]+1.e-10>=m["pooled"]["miou"] for m in by_setting.values())
            by_arm[arm]=dict(settings=by_setting,oracle=oracle,cross_macro=cross)
        sheets[kind]=by_arm
    return sheets


def count_records(payload,scored):
    usage={}
    for p,rows in payload.items():
        usage[p]={}
        z=[r["z"] for r in scored[p] if all(x is not None for x in r["z"].values())]
        for arm in ALL_ARMS:
            counts=Counter()
            for row in rows:
                counts.update(row["counters"][arm])
            err=np.array([r[arm] for r in z])
            usage[p][arm]=dict(counts=dict(counts),routes=dict(Counter(r["routes"][arm] for r in rows)),
                  mean_candidates=float(np.mean([sum(a is not None for a in r["pool"][arm]) for r in rows])),
                  z_error_union_n=len(err),z_error_union_median=float(np.median(err)),
                  z_abs_error_union_median=float(np.median(abs(err))))
    return usage


def score():
    frozen=lock()
    checkpoints=model_seals()
    inv=read(TABLE/"inventory.json")
    ready,seals={},{}
    for p in PLATFORMS:
        f=RUN/"predictions"/f"{p}.json"
        receipt=f.with_suffix(".seal.json")
        lock_=read(receipt)
        assert lock_["sealed"]==digest(f) and lock_["source_lock"]==frozen and not lock_["labels_read"]
        assert lock_["checkpoints"]==checkpoints and lock_["n"]==inv["platforms"][p]["val"]["official_queries"]
        assert lock_["bank"]==digest(directory(f"{p}-val")/"seal.json")
        ready[p]=read(f)
        seals[p]=digest(receipt)
    scored={}
    with ProcessPoolExecutor(14,initializer=init_worker) as workers:
        for p,rows in ready.items():
            f=TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(f)==inv["labels"][f"{p}-val"]
            truth={r["uid"]:r["box"] for r in read(f)}
            assert set(truth)=={r["uid"] for r in rows}
            scored[p]=list(workers.map(evaluate,((p,r,truth[r["uid"]]) for r in rows),chunksize=16))
            print("Final and Oracle scored",p,len(rows),flush=True)
    sheets=aggregates(scored)
    parent=read(BASE/"results.json")["evaluation"]
    for k,sheet in sheets.items():
        for m in SETTINGS:
            assert sheet["baseline"]["settings"][m]["per_platform"]==parent[k]["platforms"][m]
            assert sheet["baseline"]["settings"][m]["pooled"]==parent[k]["union_pooled"][m]
    write(RUN/"results.json",dict(evaluation=sheets,controls=count_records(ready,scored),prediction_seals=seals,
          checkpoint_seals=checkpoints,model_receipts={a:{k:read(RUN/"models"/a/k/"seal.json") for k in SETTINGS} for a in ARMS},
          lock=digest(RUN/"lock.json"),all_predictions_sealed_before_scoring=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("train","predict","score"))
    p.add_argument("arms",nargs="*",choices=ARMS)
    opt=p.parse_args()
    if opt.phase=="train":
        train(opt.arms or ARMS)
    elif opt.phase=="predict":
        predict()
    else:
        score()
