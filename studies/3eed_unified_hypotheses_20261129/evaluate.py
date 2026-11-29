"""Compare sealed predictions with the registered Table 2 scorer."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from build import CONFIG, HERE, NEW, PLATFORMS, RUN, TABLE, batches, configure_features, digest, read, write
from metrics import init_evaluator, ious
from predict_table import blind
from score_table import avg, summary
from train import choose

OUTPUTS=("official","unified","tree_frozen","tree_protected","four_direct","tree_direct")
KIND=("official","oriented")
OFFICIAL_EVAL=None


def predictors():
    from extent_core import ExtentRanker
    locations={k:RUN/"models"/k for k in NEW}
    locations["official"]=TABLE/"models/waymo"
    versions, models={},{}
    for k,directory in locations.items():
        receipt=read(directory/"seal.json")
        path=directory/"model.safetensors"
        assert receipt["checkpoint"]==digest(path)
        if k!="official":
            assert receipt["pins"]["protocol"]==digest(CONFIG)
            assert receipt["pins"]["training_code"]==digest(HERE/"train.py")
        model=ExtentRanker().cuda().eval()
        model.load_state_dict(load_file(path))
        models[k]=(model,receipt["selected"]["threshold"])
        versions[k]=digest(directory/"seal.json")
    return models,versions


def predict():
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import box_key

    torch.set_float32_matmul_precision("high")
    models,versions=predictors()
    inv=read(TABLE/"inventory.json")
    arms={"unified":("unified","official"),"tree_frozen":("tree_protected","official"),
          **{name:(name,name) for name in NEW}}
    directory=RUN/"predictions"
    directory.mkdir(exist_ok=True)
    for platform in PLATFORMS:
        part=f"{platform}-val"
        previous=TABLE/"predictions"/f"{platform}.json"
        assert read(previous.with_suffix(".seal.json"))["payload"]==digest(previous)
        old=iter(read(previous))
        records=[]
        for info,values in batches(part):
            selected={}
            for name,(features,model) in arms.items():
                arrays=tuple(torch.as_tensor(values[f"{features}_{k}"],device="cuda")
                             for k in ("nodes","edges","valid"))
                selected[name]=choose(models[model][0],arrays,models[model][1])
            for i,uid in enumerate(info["uids"]):
                previous=next(old)
                assert uid==previous["uid"]
                boxes=dict(official=previous["ours"]["waymo"])
                routes=dict(official=previous["route"])
                traces={}
                for name,(features,_) in arms.items():
                    row=info["rows"][features][i]
                    boxes[name]=row["pool"][selected[name][i]]
                    routes[name]=row["route"]
                    traces[name]=dict(n=len(row["pool"]),**row["counts"])
                def pool_set(name):
                    return {None if b is None else box_key(b) for b in info["rows"][name][i]["pool"]}
                membership=dict(four=pool_set("unified")==pool_set("four_direct"),
                                tree=pool_set("tree_protected")==pool_set("tree_direct"))
                assert boxes["unified"]==boxes["official"],uid
                records.append(dict(uid=uid,recording=previous["recording"],suffix=previous["suffix"],
                                    boxes=boxes,routes=routes,traces=traces,pool_membership=membership))
        assert next(old,None) is None and len(records)==inv["platforms"][platform]["val"]["official_queries"]
        path=directory/f"{platform}.json"
        write(path,records)
        write(path.with_suffix(".seal.json"),dict(n=len(records),predictions=digest(path),models=versions,
              bank=digest(RUN/"banks"/part/"seal.json"),protocol=digest(CONFIG),labels_read=False))
        print("Sealed",platform,len(records),flush=True)


def init_worker():
    global OFFICIAL_EVAL
    torch.set_num_threads(1)
    OFFICIAL_EVAL=init_evaluator()


def evaluate_one(job):
    platform, row, truth=job
    return ious(truth,row["boxes"],platform,row["suffix"],OFFICIAL_EVAL)


def infer_metrics(values):
    per={m:{p:summary(v[m]) for p,v in values.items()} for m in OUTPUTS}
    return dict(per_platform=per, pooled={m:summary(np.concatenate([v[m] for v in values.values()])) for m in OUTPUTS},
                macro={m:avg(list(r.values())) for m,r in per.items()})


def paired_delta(values, records, reference="official", methods=OUTPUTS[1:]):
    rng=np.random.default_rng(20261129)
    base=values[reference]
    groups=np.unique([r["recording"] for r in records],return_inverse=True)[1]
    sizes=np.bincount(groups)
    draw=rng.integers(0,len(sizes),size=(2000,len(sizes)))
    total=sizes[draw].sum(1)
    pairs={}
    for name in methods:
        current=values[name]
        diff=current-base
        delta50=(current>.5).astype(int)-(base>.5)
        bootstrap=[]
        for item in (diff,delta50):
            group_sum=np.bincount(groups,weights=item)
            bootstrap.append((100*np.quantile(group_sum[draw].sum(1)/total,[.025,.975])).tolist())
        pairs[name]=dict(delta_miou=100*float(diff.mean()),delta_acc50=100*float(delta50.mean()),
                         miou_ci=bootstrap[0],acc50_ci=bootstrap[1], all_changes=int((diff!=0).sum()),
                         acc50_wins=int((delta50==1).sum()), acc50_losses=int((delta50==-1).sum()),
                         recordings=len(sizes))
    return pairs


def score():
    inventory=read(TABLE/"inventory.json")
    package={}
    for p in PLATFORMS:
        path=RUN/"predictions"/f"{p}.json"
        seal=read(path.with_suffix(".seal.json"))
        assert seal["predictions"]==digest(path) and seal["protocol"]==digest(CONFIG) and not seal["labels_read"]
        assert seal["n"]==inventory["platforms"][p]["val"]["official_queries"]
        package[p]=read(path)
    official=read(TABLE/"scores-private.json")
    results={k:{} for k in KIND}
    audit={}
    with ProcessPoolExecutor(12,initializer=init_worker) as workers:
        for p,queries in package.items():
            label=TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(label)==inventory["labels"][f"{p}-val"]
            gt={x["uid"]:x["box"] for x in read(label)}
            assert set(gt)=={x["uid"] for x in queries}
            rows=list(workers.map(evaluate_one,((p,r,gt[r["uid"]]) for r in queries),chunksize=32))
            control=dict(official[p])
            for k in KIND:
                results[k][p]={m:np.array([row[k][m] for row in rows]) for m in OUTPUTS}
                np.testing.assert_array_equal(results[k][p]["official"], [control[r["uid"]][k]["waymo"] for r in queries])
                np.testing.assert_array_equal(results[k][p]["unified"],results[k][p]["official"])
            trace={}
            for name in OUTPUTS[1:]:
                counters=Counter()
                for row in queries:
                    counters.update(row["traces"][name])
                trace[name]=dict(counters=dict(counters),
                     boxes_changed=sum(r["boxes"][name]!=r["boxes"]["official"] for r in queries),
                     routes=dict(Counter(r["routes"][name] for r in queries)))
            audit[p]=dict(arms=trace,candidate_set_unchanged={group:sum(r["pool_membership"][group] for r in queries)
                                                            for group in ("four","tree")})
            print("Scored",p,len(queries),flush=True)
    digest_models={k:read(RUN/"models"/k/"seal.json") for k in NEW}
    write(RUN/"results.json",dict(metrics={k:infer_metrics(v) for k,v in results.items()},
          paired_official={p:paired_delta(t,package[p]) for p,t in results["official"].items()},
          paired_tree_decision={p:paired_delta(t,package[p],"tree_protected",("tree_direct",))["tree_direct"]
                                for p,t in results["official"].items()},
          diagnostics=audit, models=digest_models,
          banks={p:read(RUN/"banks"/f"{p}-val/seal.json")["counts"] for p in PLATFORMS},
          label_access_after_all_predictions=True,protocol_sha256=digest(CONFIG)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("predict","score"))
    args=cli.parse_args()
    predict() if args.phase=="predict" else score()
