"""Extend the locked TF2 evaluation to every available official 3EED Val query."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
from time import monotonic, perf_counter, sleep

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO.parent
RUN = WORK/"runs/3eed-training-free-full-val-20261130"
TABLE = WORK/"runs/3eed-table2-extent-20261129"
PATCH = WORK/"runs/3eed-f-patch-evidence-20261130"
FROZEN = WORK/"runs/3eed-lean-depth-fallback-20261130"
PILOT = WORK/"runs/3eed-training-free-20261130"
REGISTRATION = REPO/"QWEN_TRAINING_FREE_METHOD.json"
STUDY = HERE.parent/"3eed_training_free_20261130"
sys.path[:0] = [str(REPO/"tools/3eed_recovery"),str(STUDY)]
from run_qwen_3eed import digest,read,source_paths,registered_predictor,checked_file
import training_free_entry as tf
from panel import PLATFORMS,write

COUNTS = dict(waymo=3782,drone=2984,quad=2928)
BATCH = 8
PREDICT = None
AUX = {}
EVALUATOR = None
METRICS = ("acc25","acc50","miou")


def blind(event,args):
    from os import fsdecode
    if event=="open" and isinstance(args[0],(str,bytes,Path)):
        path=Path(fsdecode(args[0]))
        if "labels-offline" in path.parts or path.name=="meta_info.json":
            raise PermissionError(f"Labels unavailable to prediction: {path}")


def checked_release(folder,result_key):
    file=folder/"release-seal.json"
    manifest=read(file)
    assert digest(folder/"results.json")==manifest[result_key]
    if "lock" in manifest:
        assert digest(folder/"lock.json")==manifest["lock"]
    return manifest,digest(file)


def roster():
    inv=read(TABLE/"inventory.json")
    rows={}
    for p,n in COUNTS.items():
        f=TABLE/"inputs"/f"{p}-val.json"
        assert digest(f)==inv["inputs"][f"{p}-val"]
        rows[p]=read(f)
        assert len(rows[p])==n==inv["platforms"][p]["val"]["official_queries"]
        assert all(r["frame"]["target"]==p and r["role"]=="target" for r in rows[p])
        assert len({r["uid"] for r in rows[p]})==n
    assert len({r["uid"] for rr in rows.values() for r in rr})==sum(COUNTS.values())==9694
    return rows,inv


def replies(rows):
    from qwen_cache import get_replies,input_key
    p=TABLE/"qwen/plan.json"
    m=read(p)
    main=read(TABLE/"release-seal.json")
    assert digest(p)==main["qwen_plan"]
    assert m["revision"]==read(REGISTRATION)["model"]["revision"]
    assert m["inventory"]==digest(TABLE/"inventory.json")
    cache,parts=get_replies(tuple(f"{x}-val" for x in PLATFORMS))
    present={p:sum(not r["missing"] and input_key(r["frame"]) in cache for r in group) for p,group in rows.items()}
    absent={p:sum(not r["missing"] for r in group)-present[p] for p,group in rows.items()}
    return cache,dict(plan=digest(p),chunks=parts,present=present,absent=absent)


def plan():
    sys.addaudithook(blind)
    RUN.mkdir(exist_ok=True)
    source_paths(WORK/"assets/upstream-3eed")
    from common import MODEL
    from patch_geometry import visual_manifest
    import read_vision

    status=read(REGISTRATION)
    assert status["variant"]=="TF2" and status["trainable_parameters"]==status["training_steps"]==0
    checked_file(status["prediction_entry"])
    method=read(checked_file(status["method_lock"]))
    for filename,expected in method["config"]["historical_geometry"].items():
        checked_file(dict(file=filename,sha256=expected))
    rows,inv=roster()
    _,qwen=replies(rows)
    patch_file=PATCH/"vision/seal.json"
    archive=read(patch_file)
    existing=visual_manifest()
    patch_pins=archive["pins"]
    assert patch_pins["code"]==digest(Path(read_vision.__file__))
    assert patch_pins["config"]==digest(MODEL/"config.json")
    assert patch_pins["processor"]==digest(MODEL/"preprocessor_config.json")
    assert patch_pins["revision"]==status["model"]["revision"]
    assets={}
    for p,group in rows.items():
        for r in group:
            if r["missing"]:
                continue
            f=r["frame"]
            assets.setdefault(f["rgb_sha"],f["rgb"])
    found={k:existing[k] for k in assets if k in existing}
    pending=[[k,name] for k,name in assets.items() if k not in found]
    f_release,f_sha=checked_release(FROZEN,"results")
    t2_release,t2_sha=checked_release(PILOT,"result")
    data=dict(method=digest(REGISTRATION),method_lock=status["method_lock"]["sha256"],
              protocol=digest(HERE/"PROTOCOL.json"),implementation=digest(Path(__file__)),
              inventory=digest(TABLE/"inventory.json"),tf2_pilot=t2_sha,learned_f=f_sha,
              promoted_method=read(REGISTRATION)["method"],qwen=qwen,
              patch=dict(seal=digest(patch_file),pins=patch_pins),
              shared_image_count=len(assets),shared_images=found,pending=pending,
              missing_inputs={p:sum(bool(r["missing"]) for r in v) for p,v in rows.items()})
    file=RUN/"plan.json"
    if file.exists():
        assert read(file)==data
    else:
        write(file,data)
    print(dict(queries=COUNTS,missing_inputs=data["missing_inputs"],qwen=qwen["present"],qwen_missing=qwen["absent"],
               unique_images=len(assets),existing_patch=len(found),missing_patch=len(pending)),flush=True)


def locked():
    data=read(RUN/"plan.json")
    assert data["method"]==digest(REGISTRATION) and data["protocol"]==digest(HERE/"PROTOCOL.json")
    assert data["inventory"]==digest(TABLE/"inventory.json")
    assert data["patch"]["seal"]==digest(PATCH/"vision/seal.json")
    assert data["learned_f"]==digest(FROZEN/"release-seal.json")
    assert data["tf2_pilot"]==digest(PILOT/"release-seal.json")
    assert data["implementation"]==digest(Path(__file__))
    checked_file(read(REGISTRATION)["method_lock"])
    return data


def blocks(data):
    seq=data["pending"]
    return [(i,seq[i:i+BATCH]) for i in range(0,len(seq),BATCH)]


def vision():
    sys.addaudithook(blind)
    source_paths(WORK/"assets/upstream-3eed")
    data=locked()
    from common import MODEL
    from read_vision import one_batch
    from run_full_qwen import load_model
    import torch

    assert data["patch"]["pins"]["config"]==digest(MODEL/"config.json")
    path=RUN/"vision"
    path.mkdir(exist_ok=True)
    receipt=digest(RUN/"plan.json")
    stats=Counter()
    pins={}
    processor=model=None
    seconds=0.
    with torch.inference_mode():
        for offset,items in blocks(data):
            stamp=path/f"{offset:05d}.json"
            if not stamp.exists():
                if model is None:
                    processor,model,_=load_model(MODEL)
                started=perf_counter()
                result=one_batch(processor,model,items)
                members={}
                for features,info in result:
                    name=info["image_sha"]
                    out=path/f"{name}.npy"
                    with out.with_suffix(".tmp").open("wb") as stream:
                        np.save(stream,features,allow_pickle=False)
                    out.with_suffix(".tmp").replace(out)
                    members[name]=dict(info,sha=digest(out))
                write(stamp,dict(plan=receipt,members=members,seconds=perf_counter()-started))
            rec=read(stamp)
            assert rec["plan"]==receipt and list(rec["members"])==[i[0] for i in items]
            for key,v in rec["members"].items():
                assert v["sha"]==digest(path/f"{key}.npy")
                stats[v["status"]]+=1
            seconds+=rec["seconds"]
            pins[stamp.name]=digest(stamp)
            if offset%(10*BATCH)==0 or offset+len(items)==len(data["pending"]):
                print("Ground and patches",offset+len(items),len(data["pending"]),dict(stats),round(seconds,1),flush=True)
    assert sum(stats.values())==len(data["pending"])
    write(path/"seal.json",dict(plan=receipt,stamps=pins,n=len(data["pending"]),status=stats,seconds=seconds,
                                weight_revision=data["patch"]["pins"]["revision"],labels_read=False))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("phase",choices=("plan","vision"))
    {"plan":plan,"vision":vision}[args.parse_args().phase]()
