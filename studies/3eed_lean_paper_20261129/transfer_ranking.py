"""Compare single-source rankers on clean calibration and both other platforms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from analyze import rank_stats, distribution, summary
from verifier_trials import RUN, PLATFORMS, base, read, write, digest


def predict():
    from run import choose

    base.setup()
    base.configure_features(False)
    sys.addaudithook(base.blind)
    from extent_core import ExtentRanker

    torch.set_float32_matmul_precision("high")
    paths=base.learned_checkpoints(base.lock())["equivalent_attention"]
    nets={}
    for s in PLATFORMS:
        nets[s]=ExtentRanker().eval().cuda()
        nets[s].load_state_dict(load_file(paths[s][0]))

    def scores(net, data):
        x,e,m=(torch.as_tensor(v,device="cuda") for v in data)
        return net(x,e,m).masked_fill(~m,-torch.inf).cpu().numpy(),np.asarray(data[2]).sum(1)

    out=RUN/"transfer-ranking"
    out.mkdir(exist_ok=True)
    with torch.inference_mode():
        for p in PLATFORMS:
            src=[]
            for rows,arrays in base.sweep.stream(p,base.KEY):
                mask=np.array([r["mode"]==0 and r["role"]=="calibration" for r in rows])
                if not mask.any():
                    continue
                values,n=scores(nets[p],tuple(v[mask] for v in arrays[:3]))
                for row,y,k in zip(np.asarray(rows)[mask],values,n,strict=True):
                    src.append(dict(uid=row["uid"],scores=y[:k].tolist()))
            old=read(base.RUN/"predictions"/f"{p}.json")
            truthless=[]
            for rows,arrays in base.archive.batches(f"{p}-val"):
                arrays=tuple(arrays[f"equivalent_{a}"] for a in ("nodes","edges","valid"))
                ranks={s:scores(net,arrays) for s,net in nets.items() if s!=p}
                for i,uid in enumerate(rows["uids"]):
                    ref=old[len(truthless)]
                    assert ref["uid"]==uid
                    value={s:v[i,:n[i]].tolist() for s,(v,n) in ranks.items()}
                    assert all(np.argmax(v)==ref["selected"]["equivalent_attention"][s] for s,v in value.items())
                    truthless.append(dict(uid=uid,scores=value))
            lock=dict(checkpoints={s:paths[s][1] for s in nets}, code=digest(Path(__file__)),labels_read=False)
            for part,rows in (("source",src),("target",truthless)):
                path=out/f"{p}-{part}.json"
                write(path,rows)
                write(path.with_suffix(".seal.json"),dict(lock,payload=digest(path),n=len(rows)))


def judge(job):
    from metrics import ious
    from run import EVALUATOR

    p,suffix,gt,boxes,answers=job
    target=ious(gt,dict(enumerate(boxes)),p,suffix,EVALUATOR)["official"]
    y=[target[i] for i in range(len(boxes))]
    return {s:rank_stats(v,y) for s,v in answers.items()}


def pack(values):
    return dict(metrics=summary([r["selected"] for r in values]),
                **{k:distribution(r[k] for r in values) for k in ("regret","spearman","ndcg","top3","oracle")})


def score():
    from run import init_worker

    base.configure_features(False)
    sources=RUN/"transfer-ranking"
    total={p:{} for p in PLATFORMS}
    for p in PLATFORMS:
        for repeat in ("source","target"):
            f=sources/f"{p}-{repeat}.json"
            pin=read(f.with_suffix(".seal.json"))
            assert not pin["labels_read"] and digest(f)==pin["payload"] and pin["code"]==digest(Path(__file__))
    with ProcessPoolExecutor(12,initializer=init_worker) as jobs:
        for p in PLATFORMS:
            for stage in ("source","target"):
                train=stage=="source"
                labels=base.TABLE/"labels-offline"/f"{p}-{'train' if train else 'val'}.json"
                assert digest(labels)==read(base.TABLE/"inventory.json")["labels"][labels.stem]
                truth={r["uid"]:r["box"] for r in read(labels)}
                before=base.parent.RUN/f"{p}-pretrain.json" if train else base.RUN/"predictions"/f"{p}.json"
                assert digest(before)==read(before.with_suffix(".seal.json"))["payload"]
                a=read(sources/f"{p}-{stage}.json")
                prior=read(before)
                assert [r["uid"] for r in a]==[r["uid"] for r in prior]
                records=[]
                for r,x in zip(a,prior,strict=True):
                    boxes=x["variants"][base.KEY]["boxes"]["original"] if train else x["pool"]["equivalent"]
                    choices={p:r["scores"]} if train else r["scores"]
                    records.append((p,x["suffix"],truth[r["uid"]],boxes,choices))
                result=list(jobs.map(judge,records,chunksize=16))
                for s in result[0]:
                    total[s][f"{stage}_{p}"]=pack([r[s] for r in result])
            print("Scored source and target ranking",p,flush=True)
    write(RUN/"transfer_rank.json",total)


if __name__=="__main__":
    from run import soft_ce

    {"predict":predict,"score":score}[sys.argv[1]]()
