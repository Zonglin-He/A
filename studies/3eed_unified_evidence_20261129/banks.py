"""Validate the frozen control and rebuild data for the two proposed geometry arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"3eed_unified_hypotheses_20261129"
sys.path.insert(0,str(PARENT))
from build import PLATFORMS, RUN as ABLATION, TABLE, configure_features, digest, pieces, read, write
from features import BLOCK, empty, train_case
from predict_table import blind
from qwen_cache import NAMES, get_replies, input_key

RUN=TABLE.parent/"3eed-unified-evidence-20261129"
PROTOCOL=HERE/"PROTOCOL.json"
ARMS=("extent","evidence")
FIELDS=("nodes","edges","valid")


def lock():
    old=read(ABLATION/"release-seal.json")
    for n,sha in old["scripts"].items():
        assert digest(PARENT/n)==sha,n
    files=(PROTOCOL,HERE/"geometry_trial.py",Path(__file__))
    config=dict(code={p.name:digest(p) for p in files},control=digest(ABLATION/"release-seal.json"),
                table=digest(TABLE/"release-seal.json"),qwen_plan=digest(TABLE/"qwen/plan.json"))
    path=RUN/"lock.json"
    if path.is_file():
        assert read(path)==config
    else:
        write(path,config)
    return config


def initialize(source):
    configure_features(source)
    if source:
        import features

        features.RUN=RUN
        (RUN/"scratch").mkdir(exist_ok=True)
    else:
        sys.addaudithook(blind)


def predict_pool(frame,replies,arm):
    from geometry_trial import pool

    return pool(frame,replies,arm=arm)[:3]


def source_worker(job):
    values={}
    for arm in ARMS:
        with patch("extent_attention_entry.extent_pool",partial(predict_pool,arm=arm)):
            values[arm]=train_case(job)
    return values


def target_worker(job):
    from extent_core import describe_pool
    from geometry_trial import pool

    row,replies=job
    values={}
    for arm in ARMS:
        if replies is None:
            boxes, context, tags, counts=[None], None, {"readout":"missing_input"}, {}
        else:
            boxes,context,tags,counts=pool(row["frame"],replies,arm=arm,audit=True)
        nodes,edges,valid=empty()
        assert 1<=len(boxes)<=len(valid)
        valid[:len(boxes)]=True
        if len(boxes)>1:
            nodes[:len(boxes)],edges[:len(boxes),:len(boxes)]=describe_pool(context,boxes,False)
        values[arm]=[(dict(pool=boxes,route=tags["readout"],audit=counts),(nodes,edges,valid))]
    return values


def materialize(part, workers):
    pins=lock()
    inventory=read(TABLE/"inventory.json")
    p=TABLE/"inputs"/f"{part}.json"
    assert digest(p)==inventory["inputs"][part]
    source=part.endswith("-train")
    rows=read(p)
    labels=None
    if source:
        p=TABLE/"labels-offline"/f"{part}.json"
        assert part=="waymo-train" and digest(p)==inventory["labels"][part]
        labels={r["uid"]:r["box"] for r in read(p)}
    directory=RUN/"banks"/part
    directory.mkdir(parents=True,exist_ok=True)
    cache,_=get_replies(("waymo-train",) if source else NAMES)
    fields=(*FIELDS,"labels") if source else FIELDS
    receipt_hash={}
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=(source,)) as executor:
        for start,block in pieces(rows,BLOCK):
            receipt=directory/f"{start:05d}.seal.json"
            if not receipt.is_file():
                jobs=[(r,None if r["missing"] else cache[input_key(r["frame"])]) for r in block]
                if source:
                    jobs=[(r,a,labels[r["uid"]]) for r,a in jobs]
                results=list(executor.map(source_worker if source else target_worker,jobs,chunksize=3))
                data,meta={},{}
                for arm in ARMS:
                    info,raw=zip(*(v for group in results for v in group[arm]),strict=True)
                    assert len(info)==len(block)*(5 if source else 1)
                    meta[arm]=info
                    data.update({f"{arm}_{k}":np.stack(v) for k,v in zip(fields,zip(*raw,strict=True),strict=True)})
                prefix=directory/f"{start:05d}"
                with prefix.with_suffix(".tmp").open("wb") as f:
                    np.savez(f,**data)
                prefix.with_suffix(".tmp").replace(prefix.with_suffix(".npz"))
                write(prefix.with_suffix(".json"),dict(uids=[r["uid"] for r in block],arms=meta))
                write(receipt,dict(pins=pins,files={p.name:digest(p) for p in
                                  (prefix.with_suffix(".json"),prefix.with_suffix(".npz"))}))
            ref=read(receipt)
            assert ref["pins"]==pins and all(digest(directory/k)==v for k,v in ref["files"].items())
            receipt_hash[receipt.name]=digest(receipt)
            if start%(BLOCK*10)==0 or start+len(block)==len(rows):
                print(part,start+len(block),"/",len(rows),flush=True)
    write(directory/"seal.json",dict(n=len(rows),label_free=not source,pins=pins,shards=receipt_hash))


def batches(part):
    directory=RUN/"banks"/part
    stamp=read(directory/"seal.json")
    assert stamp["pins"]==lock()
    for f,expected in stamp["shards"].items():
        assert digest(directory/f)==expected
        r=read(directory/f)
        assert all(digest(directory/name)==sha for name,sha in r["files"].items())
        stem=f.split(".")[0]
        with np.load(directory/f"{stem}.npz",allow_pickle=False) as values:
            yield read(directory/f"{stem}.json"),dict(values)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parts",nargs="+",choices=("waymo-train",*(f"{v}-val" for v in PLATFORMS)))
    p.add_argument("--workers",type=int,default=12)
    args=p.parse_args()
    RUN.mkdir(exist_ok=True)
    for part in args.parts:
        materialize(part,args.workers)
