"""Build sealed feature banks for the three prior-depth ablation arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
BASE_CODE=HERE.parent/"3eed_shared_extent_table2_20261129"
sys.path.append(str(BASE_CODE))
from prepare import ABLATION, LOCK as BASE_LOCK, PLATFORMS, RUN as BASE, SETTINGS, TABLE, TRIAL
from prepare import configure_features, digest, locked as base_locked, pieces, read, write
from features import BLOCK, empty, train_case
from predict_table import blind
from qwen_cache import NAMES, get_replies, input_key

RUN=TABLE.parent/"3eed-prior-depth-binding-20261129"
PROTOCOL=HERE/"PROTOCOL.json"
ARMS=("ground_free","depth_binding","joint_simple")
ALL_ARMS=("baseline",*ARMS)
FIELDS=("nodes","edges","valid")
PARTS=tuple(f"{p}-{s}" for s in ("train","val") for p in PLATFORMS)


def lock():
    base=base_locked()
    ref=read(BASE/"release-seal.json")
    assert ref["lock"]==digest(BASE_LOCK)
    assert all(digest(BASE/"models"/m/"model.safetensors")==h for m,h in ref["checkpoints"].items())
    assert all(digest(BASE/"predictions"/f"{p}.seal.json")==h for p,h in ref["predictions"].items())
    pins=dict(protocol=digest(PROTOCOL),binding=digest(HERE/"binding.py"),materializer=digest(Path(__file__)),
              baseline=digest(BASE/"release-seal.json"),baseline_lock=digest(BASE_LOCK),
              qwen_plan=base["qwen_plan"],inputs=base["input_manifests"])
    p=RUN/"lock.json"
    if p.is_file():
        assert read(p)==pins
    else:
        write(p,pins)
    return pins


def initialize(source):
    configure_features(source)
    if source:
        import features

        features.RUN=RUN
        (RUN/"scratch").mkdir(exist_ok=True)
    else:
        sys.addaudithook(blind)


def case_pool(frame,replies,arm):
    from binding import pool

    return pool(frame,replies,arm=arm)[:3]


def source_worker(job):
    result={}
    for arm in ARMS:
        with patch("extent_attention_entry.extent_pool",partial(case_pool,arm=arm)):
            result[arm]=train_case(job)
    return result


def val_worker(job):
    from binding import pool
    from extent_core import describe_pool

    row,replies=job
    result={}
    for arm in ARMS:
        if replies is None:
            candidates,context,base,counts=[None],None,{"readout":"missing_input"},{}
        else:
            candidates,context,base,counts=pool(row["frame"],replies,arm=arm)
        nodes,edges,valid=empty()
        n=len(candidates)
        assert 1<=n<=len(valid)
        valid[:n]=True
        if n>1:
            nodes[:n],edges[:n,:n]=describe_pool(context,candidates,False)
        result[arm]=[(dict(boxes=candidates,route=base["readout"],counts=counts),(nodes,edges,valid))]
    return result


def directory(part):
    return RUN/"banks"/part


def build(parts,workers):
    provenance=lock()
    inv=read(TABLE/"inventory.json")
    cache,_=get_replies(NAMES)
    for part in parts:
        source=part.endswith("-train")
        f=TABLE/"inputs"/f"{part}.json"
        assert digest(f)==inv["inputs"][part]==provenance["inputs"][part]
        rows=read(f)
        labels={}
        top=dict(lock=digest(RUN/"lock.json"),inputs=digest(f),label_free=not source)
        if source:
            f=TABLE/"labels-offline"/f"{part}.json"
            assert digest(f)==inv["labels"][part]
            labels={row["uid"]:row["box"] for row in read(f)}
            top["labels"]=digest(f)
        folder=directory(part)
        folder.mkdir(parents=True,exist_ok=True)
        fields=(*FIELDS,"labels") if source else FIELDS
        chunks={}
        with ProcessPoolExecutor(workers,initializer=initialize,initargs=(source,)) as pool:
            for offset,block in pieces(rows,BLOCK):
                stamp=folder/f"{offset:05d}.seal.json"
                if not stamp.is_file():
                    jobs=[(r,None if r["missing"] else cache[input_key(r["frame"])]) for r in block]
                    work=[(r,a,labels[r["uid"]]) for r,a in jobs] if source else jobs
                    computed=list(pool.map(source_worker if source else val_worker,work,chunksize=3))
                    meta,arrays={},{}
                    for a in ARMS:
                        info,values=zip(*(v for group in computed for v in group[a]),strict=True)
                        assert len(info)==len(block)*(5 if source else 1)
                        meta[a]=info
                        arrays.update({f"{a}_{k}":np.stack(data) for k,data in zip(fields,zip(*values,strict=True),strict=True)})
                    m,t=(folder/f"{offset:05d}.{ext}" for ext in ("json","npz"))
                    with t.with_suffix(".tmp").open("wb") as stream:
                        np.savez(stream,**arrays)
                    t.with_suffix(".tmp").replace(t)
                    write(m,dict(uids=[r["uid"] for r in block],arms=meta))
                    write(stamp,dict(pins=top,files={x.name:digest(x) for x in (m,t)},n=len(block)))
                receipt=read(stamp)
                assert receipt["pins"]==top and receipt["n"]==len(block)
                assert all(digest(folder/name)==h for name,h in receipt["files"].items())
                chunks[stamp.name]=digest(stamp)
                if offset%(10*BLOCK)==0 or offset+len(block)==len(rows):
                    print(part,offset+len(block),"/",len(rows),flush=True)
        write(folder/"seal.json",dict(pins=top,n=len(rows),shards=chunks))


def batches(part):
    folder=directory(part)
    receipt=read(folder/"seal.json")
    assert receipt["pins"]["lock"]==digest(RUN/"lock.json")
    for name,h in receipt["shards"].items():
        stamp=folder/name
        assert digest(stamp)==h
        s=read(stamp)
        assert s["pins"]==receipt["pins"]
        assert all(digest(folder/name)==h for name,h in s["files"].items())
        stem=name.split(".")[0]
        with np.load(folder/f"{stem}.npz",allow_pickle=False) as data:
            yield read(folder/f"{stem}.json"),dict(data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parts",choices=PARTS,nargs="+")
    p.add_argument("--workers",type=int,default=14)
    args=p.parse_args()
    build(args.parts,args.workers)
