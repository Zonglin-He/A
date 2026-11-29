"""Freeze the existing tree-direct method and materialize the two new source banks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"3eed_unified_hypotheses_20261129"
sys.path.insert(0, str(PARENT))
from build import ARMS, CONFIG as OLD_PROTOCOL, PLATFORMS, RUN as ABLATION, TABLE
from build import batches, code_pins, configure_features, digest, pieces, read, write
from features import BLOCK, train_case
from qwen_cache import get_replies, input_key

REPO = HERE.parents[1]
RUN = TABLE.parent/"3eed-tree-direct-table2-20261129"
PROTOCOL = HERE/"PROTOCOL.json"
LOCK = HERE/"METHOD_LOCK.json"
SETTINGS = (*PLATFORMS, "union")
MODE = "tree_direct"
SOURCE_PARTS = tuple(f"{p}-train" for p in PLATFORMS)
FIELDS = ("nodes","edges","valid","labels")


def make_lock():
    ablation = read(ABLATION/"release-seal.json")
    table = read(TABLE/"release-seal.json")
    inv = read(TABLE/"inventory.json")
    assert ARMS[MODE] == {k:read(PROTOCOL)["generator"][k] for k in ("tree","protected")}
    for name, expected in ablation["scripts"].items():
        assert digest(PARENT/name)==expected, name
    pre = ABLATION/"models"/MODE
    checkpoint = read(pre/"seal.json")
    assert digest(pre/"model.safetensors")==checkpoint["checkpoint"]
    assert checkpoint["selected"]["threshold"]=="argmax"
    sources = [PARENT/n for n in ("build.py","hierarchy.py","unified.py","train.py")]
    sources += [TABLE_CODE/n for n in ("features.py","metrics.py","train_models.py","qwen_cache.py")]
    sources += [REPO/"studies/3eed_s5_simplification_20261128/extent_core.py",
                REPO/"studies/3eed_relative_critic_v2_20261128/source_features.py"]
    data=dict(protocol=digest(PROTOCOL), source_code={str(p.relative_to(REPO)):digest(p) for p in sources},
        geometry_options=ARMS[MODE], qwen_revision=read(TABLE/"qwen/plan.json")["revision"],
        frozen_table=digest(TABLE/"release-seal.json"), frozen_ablation=digest(ABLATION/"release-seal.json"),
        qwen_plan=table["qwen_plan"], official_inputs=inv["inputs"],
        official_membership=table["files"]["DATA_MEMBERSHIP.csv.gz"],
        vehicle_checkpoint=checkpoint["checkpoint"], vehicle_model_receipt=digest(pre/"seal.json"),
        vehicle_train_bank=digest(ABLATION/"banks/waymo-train/seal.json"),
        val_banks={p:digest(ABLATION/"banks"/f"{p}-val"/"seal.json") for p in PLATFORMS})
    if LOCK.is_file():
        assert read(LOCK)==data
    else:
        write(LOCK,data)
    print("Method freeze",digest(LOCK),flush=True)


TABLE_CODE = HERE.parent/"3eed_table2_extent_20261129"


def locked():
    contract=read(LOCK)
    assert contract["protocol"]==digest(PROTOCOL)
    assert contract["geometry_options"]==ARMS[MODE]
    for name,sha in contract["source_code"].items():
        assert digest(REPO/name)==sha, name
    assert contract["frozen_table"]==digest(TABLE/"release-seal.json")
    assert contract["frozen_ablation"]==digest(ABLATION/"release-seal.json")
    assert contract["qwen_plan"]==digest(TABLE/"qwen/plan.json")
    return contract


def adapted(frame, replies):
    from unified import pool

    return pool(frame,replies,**ARMS[MODE])[:3]


def worker(job):
    with patch("extent_attention_entry.extent_pool",adapted):
        return train_case(job)


def worker_init():
    configure_features(True)
    import features

    features.RUN=RUN
    (RUN/"scratch").mkdir(exist_ok=True)


def bank_dir(platform):
    return RUN/"banks"/f"{platform}-train"


def pins_for(platform):
    inv = read(TABLE/"inventory.json")
    name = f"{platform}-train"
    return dict(lock=digest(LOCK), materialization=digest(Path(__file__)), qwen=locked()["qwen_plan"],
                input=inv["inputs"][name], labels=inv["labels"][name])


def materialize(platforms, workers):
    locked()
    configure_features(True)
    replies,_=get_replies(SOURCE_PARTS)
    with ProcessPoolExecutor(workers,initializer=worker_init) as executor:
        for platform in platforms:
            name=f"{platform}-train"
            inputs=TABLE/"inputs"/f"{name}.json"
            labels=TABLE/"labels-offline"/f"{name}.json"
            pins=pins_for(platform)
            assert digest(inputs)==pins["input"] and digest(labels)==pins["labels"]
            rows=read(inputs)
            targets={r["uid"]:r["box"] for r in read(labels)}
            directory=bank_dir(platform)
            directory.mkdir(parents=True,exist_ok=True)
            stamps={}
            for index,block in pieces(rows,BLOCK):
                receipt=directory/f"{index:05d}.seal.json"
                if not receipt.is_file():
                    jobs=((r,None if r["missing"] else replies[input_key(r["frame"])],targets[r["uid"]]) for r in block)
                    views=[v for group in executor.map(worker,jobs,chunksize=3) for v in group]
                    info,arrays=zip(*views,strict=True)
                    assert len(info)==5*len(block)
                    t=receipt.with_name(f"{index:05d}.npz")
                    with t.with_suffix(".tmp").open("wb") as stream:
                        np.savez(stream,**dict(zip(FIELDS,map(np.stack,zip(*arrays,strict=True)),strict=True)))
                    t.with_suffix(".tmp").replace(t)
                    m=t.with_suffix(".json")
                    write(m,info)
                    write(receipt,dict(pins=pins,files={p.name:digest(p) for p in (m,t)},queries=len(block)))
                value=read(receipt)
                assert value["pins"]==pins and len(block)==value["queries"]
                assert all(digest(directory/f)==sha for f,sha in value["files"].items())
                stamps[receipt.name]=digest(receipt)
                if index%(10*BLOCK)==0 or index+len(block)==len(rows):
                    print(name,index+len(block),"/",len(rows),flush=True)
            write(directory/"seal.json",dict(pins=pins,n=len(rows),shards=stamps))


def source_batches(platform):
    if platform=="waymo":
        p=ABLATION/"banks/waymo-train/seal.json"
        assert digest(p)==locked()["vehicle_train_bank"]
        for info,a in batches("waymo-train"):
            yield info["rows"][MODE],tuple(a[f"{MODE}_{k}"] for k in FIELDS)
        return
    folder=bank_dir(platform)
    lock=read(folder/"seal.json")
    assert lock["pins"]==pins_for(platform)
    for name,h in lock["shards"].items():
        stamp=folder/name
        assert digest(stamp)==h
        assert all(digest(folder/f)==sha for f,sha in read(stamp)["files"].items())
        prefix=name.split(".")[0]
        with np.load(folder/f"{prefix}.npz", allow_pickle=False) as a:
            yield read(folder/f"{prefix}.json"),tuple(a[k] for k in FIELDS)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("freeze","build"))
    cli.add_argument("--workers",type=int,default=14)
    cli.add_argument("--platforms",nargs="+",choices=("drone","quad"),default=("drone","quad"))
    opt=cli.parse_args()
    RUN.mkdir(exist_ok=True)
    make_lock() if opt.mode=="freeze" else materialize(opt.platforms,opt.workers)
