"""Freeze Shared Extent and build the two missing source banks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
TRIAL_CODE=HERE.parent/"3eed_unified_evidence_20261129"
TREE_CODE=HERE.parent/"3eed_tree_direct_table2_20261129"
sys.path[:0]=[str(TRIAL_CODE),str(TREE_CODE)]
from banks import ABLATION, PLATFORMS, RUN as TRIAL, TABLE, batches, configure_features, digest, pieces, read, write
from features import BLOCK, train_case
from qwen_cache import get_replies, input_key

RUN=TABLE.parent/"3eed-shared-extent-table2-20261129"
PROTOCOL=HERE/"PROTOCOL.json"
LOCK=HERE/"METHOD_LOCK.json"
SETTINGS=(*PLATFORMS,"union")
NEW_DOMAINS=("drone","quad")
FIELDS=("nodes","edges","valid","labels")


def freeze():
    trial=read(TRIAL/"release-seal.json")
    assert all(digest(TRIAL_CODE/name)==value for name,value in trial["code"].items())
    assert all(digest(TRIAL/name)==value for name,value in trial["outputs"].items())
    inv=read(TABLE/"inventory.json")
    original=read(TABLE/"release-seal.json")
    old=TRIAL/"models/extent"
    receipt=read(old/"seal.json")
    assert receipt["checkpoint"]==digest(old/"model.safetensors")
    assert receipt["pins"]["bank"]==digest(TRIAL/"banks/waymo-train/seal.json")
    assert receipt["pins"]["protocol"]==digest(TRIAL_CODE/"PROTOCOL.json")
    assert receipt["pins"]["evaluator"]==digest(TRIAL_CODE/"evaluate.py")
    assert receipt["pins"]["fit"]==digest(TREE_CODE/"fit.py")
    paths=[TRIAL_CODE/n for n in ("geometry_trial.py","banks.py","evaluate.py")]
    paths.extend([TREE_CODE/"fit.py",REPO/"studies/3eed_unified_hypotheses_20261129"/"hierarchy.py",
                  REPO/"studies/3eed_unified_hypotheses_20261129"/"unified.py",
                  REPO/"studies/3eed_s5_simplification_20261128"/"extent_core.py",
                  REPO/"studies/3eed_relative_critic_v2_20261128"/"source_features.py"])
    paths.extend(HERE.parent/"3eed_table2_extent_20261129"/n for n in ("features.py","qwen_cache.py","metrics.py"))
    value=dict(protocol=digest(PROTOCOL),implementation={str(p.relative_to(REPO)):digest(p) for p in paths},
               qwen_plan=original["qwen_plan"],inventory=digest(TABLE/"inventory.json"),
               released_membership=original["files"]["DATA_MEMBERSHIP.csv.gz"],table2=digest(TABLE/"release-seal.json"),
               trial=digest(TRIAL/"release-seal.json"), input_manifests=inv["inputs"],
               vehicle_receipt=digest(old/"seal.json"),vehicle_checkpoint=receipt["checkpoint"],
               vehicle_train_bank=receipt["pins"]["bank"],
               extent_val_banks={p:digest(TRIAL/"banks"/f"{p}-val"/"seal.json") for p in PLATFORMS},
               extent_val_predictions=trial["predictions"])
    if LOCK.is_file():
        assert read(LOCK)==value
    else:
        write(LOCK,value)
    print("Shared Extent freeze",digest(LOCK),flush=True)


def locked():
    item=read(LOCK)
    assert item["protocol"]==digest(PROTOCOL)
    for name,value in item["implementation"].items():
        assert digest(REPO/name)==value,name
    assert item["qwen_plan"]==digest(TABLE/"qwen/plan.json")
    assert item["inventory"]==digest(TABLE/"inventory.json")
    assert item["trial"]==digest(TRIAL/"release-seal.json")
    assert item["table2"]==digest(TABLE/"release-seal.json")
    return item


def generator(frame,replies):
    from geometry_trial import pool

    return pool(frame,replies,arm="extent")[:3]


def worker(job):
    with patch("extent_attention_entry.extent_pool",generator):
        return train_case(job)


def worker_init():
    configure_features(True)
    import features

    features.RUN=RUN
    (RUN/"scratch").mkdir(exist_ok=True)


def directory(domain):
    return RUN/"banks"/f"{domain}-train"


def pins(domain,contract):
    inv=read(TABLE/"inventory.json")
    phase=f"{domain}-train"
    return dict(freeze=digest(LOCK),materializer=digest(Path(__file__)),qwen=contract["qwen_plan"],
                inputs=contract["input_manifests"][phase],labels=inv["labels"][phase])


def build(domains,workers):
    contract=locked()
    configure_features(True)
    queues=tuple(f"{p}-train" for p in PLATFORMS)
    cache,_=get_replies(queues)
    with ProcessPoolExecutor(workers,initializer=worker_init) as pool:
        for p in domains:
            phase=f"{p}-train"
            plan=TABLE/"inputs"/f"{phase}.json"
            gt=TABLE/"labels-offline"/f"{phase}.json"
            proof=pins(p,contract)
            assert digest(plan)==proof["inputs"] and digest(gt)==proof["labels"]
            rows=read(plan)
            labels={r["uid"]:r["box"] for r in read(gt)}
            target=directory(p)
            target.mkdir(exist_ok=True,parents=True)
            chunks={}
            for start,block in pieces(rows,BLOCK):
                path=target/f"{start:05d}.seal.json"
                if not path.is_file():
                    tasks=((r,None if r["missing"] else cache[input_key(r["frame"])],labels[r["uid"]]) for r in block)
                    result=[v for sample in pool.map(worker,tasks,chunksize=3) for v in sample]
                    info, data=zip(*result,strict=True)
                    assert len(info)==5*len(block)
                    meta,archive=(target/f"{start:05d}.{f}" for f in ("json","npz"))
                    with archive.with_suffix(".tmp").open("wb") as f:
                        np.savez(f,**dict(zip(FIELDS,map(np.stack,zip(*data,strict=True)),strict=True)))
                    archive.with_suffix(".tmp").replace(archive)
                    write(meta,info)
                    write(path,dict(pins=proof,rows=len(block),files={p.name:digest(p) for p in (meta,archive)}))
                receipt=read(path)
                assert receipt["pins"]==proof and receipt["rows"]==len(block)
                assert all(digest(target/n)==h for n,h in receipt["files"].items())
                chunks[path.name]=digest(path)
                if start%(10*BLOCK)==0 or start+len(block)==len(rows):
                    print(phase,start+len(block),"/",len(rows),flush=True)
            write(target/"seal.json",dict(n=len(rows),pins=proof,shards=chunks))


def source_batches(domain):
    contract=locked()
    if domain=="waymo":
        assert digest(TRIAL/"banks/waymo-train/seal.json")==contract["vehicle_train_bank"]
        for info,features in batches("waymo-train"):
            yield info["arms"]["extent"],tuple(features[f"extent_{k}"] for k in FIELDS)
        return
    folder=directory(domain)
    receipt=read(folder/"seal.json")
    assert receipt["pins"]==pins(domain,contract)
    for name,value in receipt["shards"].items():
        assert digest(folder/name)==value
        proof=read(folder/name)
        assert all(digest(folder/f)==h for f,h in proof["files"].items())
        stem=name.split(".")[0]
        with np.load(folder/f"{stem}.npz",allow_pickle=False) as a:
            yield read(folder/f"{stem}.json"),tuple(a[k] for k in FIELDS)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("freeze","build"))
    p.add_argument("--workers",type=int,default=14)
    p.add_argument("--domains",nargs="+",choices=NEW_DOMAINS,default=NEW_DOMAINS)
    opt=p.parse_args()
    RUN.mkdir(exist_ok=True)
    freeze() if opt.mode=="freeze" else build(opt.domains,opt.workers)
