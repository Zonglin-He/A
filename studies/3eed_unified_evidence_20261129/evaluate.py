"""Fit both ablations with the equivalent soft CE and score sealed predictions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from banks import ABLATION, ARMS, HERE, PLATFORMS, PROTOCOL, RUN, TABLE
from banks import batches, configure_features, digest, lock, read, write
sys.path.append(str(HERE.parent/"3eed_tree_direct_table2_20261129"))
from fit import choose, fit, frozen_loss, install_source_guard, load_arrays
from metrics import init_evaluator, ious
from predict_table import blind
from score_table import avg, compact, summary

METHODS=("frozen",*ARMS)
MOTOR=frozenset(("vehicle","car","bus","truck","van","motorcycle","motorcyclist","motor vehicle"))
EVALUATOR=None


def soft_ce(scores, truth, valid, temperature):
    labels=(truth/temperature).masked_fill(~valid,-1.e4).softmax(1)
    log_probs=scores.masked_fill(~valid,-1.e4).log_softmax(1)
    return -(labels*log_probs).sum(1).mean()


def check_loss(data):
    _,_,valid,truth=data[0]
    take=data[1][:96]
    valid,truth=valid[take],truth[take]
    generator=torch.Generator().manual_seed(20261129)
    logits=torch.randn(tuple(truth.shape),generator=generator).to(truth.device).requires_grad_()
    temperature=.05
    kl=frozen_loss(logits,truth,valid,temperature)
    ce=soft_ce(logits,truth,valid,temperature)
    p=(truth/temperature).masked_fill(~valid,-1.e4).softmax(1)
    entropy=-torch.special.xlogy(p,p).sum(1).mean()
    torch.testing.assert_close(ce-kl,entropy,rtol=0,atol=1.e-6)
    a,b=(torch.autograd.grad(x,logits)[0] for x in (kl,ce))
    torch.testing.assert_close(a,b,rtol=0,atol=1.e-8)
    return dict(ce_minus_kl=float((ce-kl).detach()),target_entropy=float(entropy),
                max_gradient_error=float(abs(a-b).max()),views=len(take))


def train():
    install_source_guard(RUN,TABLE,ABLATION)
    configure_features(False)
    pins=dict(protocol=digest(PROTOCOL),bank=digest(RUN/"banks/waymo-train/seal.json"),
              fit=digest(HERE.parent/"3eed_tree_direct_table2_20261129/fit.py"),
              evaluator=digest(Path(__file__)))
    check={}
    for arm in ARMS:
        data=load_arrays(((meta["arms"][arm],tuple(a[f"{arm}_{k}"] for k in ("nodes","edges","valid","labels")))
                          for meta,a in batches("waymo-train")),"waymo")
        check[arm]=check_loss(data)
        fit(RUN/"models"/arm,{"waymo":data},pins,soft_ce)
    write(RUN/"loss-equivalence.json",check)
    print("Verified soft-CE identity and gradient on both banks",check,flush=True)


def predict():
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    model,pins={},{}
    torch.set_float32_matmul_precision("high")
    controls=read(ABLATION/"release-seal.json")
    for arm in ARMS:
        d=RUN/"models"/arm
        r=read(d/"seal.json")
        assert r["checkpoint"]==digest(d/"model.safetensors")
        assert r["steps"]==1536 and r["presentations"]=={"waymo":147456}
        assert r["pins"]["protocol"]==digest(PROTOCOL)
        model[arm]=ExtentRanker().cuda().eval()
        model[arm].load_state_dict(load_file(d/"model.safetensors"))
        pins[arm]=digest(d/"seal.json")
    out=RUN/"predictions"
    out.mkdir(exist_ok=True)
    for p in PLATFORMS:
        source=ABLATION/"predictions"/f"{p}.json"
        assert digest(source.with_suffix(".seal.json"))==controls["predictions"][p]
        assert digest(source)==read(source.with_suffix(".seal.json"))["predictions"]
        previous=iter(read(source))
        rows=[]
        for meta,arrays in batches(f"{p}-val"):
            picks={a:choose(model[a],tuple(torch.as_tensor(arrays[f"{a}_{k}"],device="cuda")
                                         for k in ("nodes","edges","valid")),"argmax") for a in ARMS}
            for i,uid in enumerate(meta["uids"]):
                old=next(previous)
                assert old["uid"]==uid
                b=dict(frozen=old["boxes"]["tree_direct"])
                diag=dict(frozen=dict(n=old["traces"]["tree_direct"]["n"],
                                      ray_casts=old["traces"]["tree_direct"]["ray_casts"],
                                      route=old["routes"]["tree_direct"]))
                for arm in ARMS:
                    m=meta["arms"][arm][i]
                    pool=m["pool"]
                    b[arm]=pool[picks[arm][i]]
                    diag[arm]=dict(n=len(pool),route=m["route"],**m["audit"])
                rows.append(dict(uid=uid,boxes=b,diagnostics=diag,suffix=old["suffix"],recording=old["recording"]))
        assert next(previous,None) is None
        path=out/f"{p}.json"
        write(path,rows)
        write(path.with_suffix(".seal.json"),dict(payload=digest(path),models=pins,n=len(rows),label_free=True,
                     lock=digest(RUN/"lock.json"),bank=digest(RUN/"banks"/f"{p}-val"/"seal.json")))
        print("Prediction seal",p,len(rows),flush=True)


def worker_init():
    global EVALUATOR
    torch.set_num_threads(1)
    EVALUATOR=init_evaluator()


def evaluate(job):
    platform,r,t=job
    return ious(t,r["boxes"],platform,r["suffix"],EVALUATOR)


def metrics(raw):
    by_platform={a:{p:summary(raw[p][a]) for p in raw if len(raw[p][a])} for a in METHODS}
    pooled={a:summary(np.concatenate([v[a] for v in raw.values()])) for a in METHODS}
    macro={a:avg(list(rows.values())) for a,rows in by_platform.items()}
    return dict(by_platform=by_platform,pooled=pooled,macro=macro)


def category(frame):
    path=Path(frame["frame"]["rgb"]).with_name("meta_info.json")
    return read(path)["ground_info"][frame["slot"]]["class"].lower()


def score():
    lock()
    pins={arm:digest(RUN/"models"/arm/"seal.json") for arm in ARMS}
    inv=read(TABLE/"inventory.json")
    ready={}
    for p in PLATFORMS:
        f=RUN/"predictions"/f"{p}.json"
        stamp=read(f.with_suffix(".seal.json"))
        assert stamp["payload"]==digest(f) and stamp["label_free"] and stamp["models"]==pins
        assert stamp["lock"]==digest(RUN/"lock.json") and stamp["n"]==inv["platforms"][p]["val"]["official_queries"]
        ready[p]=read(f)

    kinds=("official","oriented")
    values={k:{} for k in kinds}
    groups,categories,counters={},{},{}
    with ProcessPoolExecutor(12,initializer=worker_init) as workers:
        for p,rows in ready.items():
            name=f"{p}-val"
            f=TABLE/"labels-offline"/f"{name}.json"
            assert digest(f)==inv["labels"][name]
            truth={r["uid"]:r["box"] for r in read(f)}
            inp=TABLE/"inputs"/f"{name}.json"
            assert digest(inp)==inv["inputs"][name]
            meta={r["uid"]:r for r in read(inp)}
            assert set(truth)==set(meta)=={r["uid"] for r in rows}
            classes=[category(meta[r["uid"]]) for r in rows]
            categories[p]=dict(Counter(classes))
            groups[p]=np.array([c in MOTOR for c in classes])
            matches=list(workers.map(evaluate,((p,r,truth[r["uid"]]) for r in rows),chunksize=32))
            for k in kinds:
                values[k][p]={a:np.array([r[k][a] for r in matches]) for a in METHODS}
            stats={}
            for arm in METHODS:
                counts=Counter()
                route=Counter()
                for row in rows:
                    info=dict(row["diagnostics"][arm])
                    route[info.pop("route")]+=1
                    counts.update(info)
                    counts["audit_queries"]+=info.get("audit_pairs",0)>0
                stats[arm]=dict(counts=dict(counts),routes=dict(route),
                                changed_boxes=sum(r["boxes"][arm]!=r["boxes"]["frozen"] for r in rows))
            counters[p]=stats
            print("Scored",p,len(rows),flush=True)
    result={k:metrics(v) for k,v in values.items()}
    previous=read(ABLATION/"results.json")["metrics"]
    for k in kinds:
        assert result[k]["pooled"]["frozen"]==previous[k]["pooled"]["tree_direct"]
        assert result[k]["by_platform"]["frozen"]==previous[k]["per_platform"]["tree_direct"]
    group_perf={k:{group:metrics({p:{a:v[groups[p]==motor] for a,v in r.items()} for p,r in values[k].items()})
                   for group,motor in (("motor",True),("nonmotor",False))} for k in kinds}
    write(RUN/"results.json",dict(metrics=result,groups=group_perf,categories=categories,counters=counters,
          models={a:read(RUN/"models"/a/"seal.json") for a in ARMS},
          loss=read(RUN/"loss-equivalence.json"),all_predictions_sealed_before_val_labels=True,
          protocol=digest(PROTOCOL)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("train","predict","score"))
    phase=p.parse_args().phase
    {"train":train,"predict":predict,"score":score}[phase]()
