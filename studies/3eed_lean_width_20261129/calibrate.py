"""Select one depth-window multiplier using only source calibration recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
LEAN = HERE.parent / "3eed_lean_shared_extent_20261129"
sys.path.append(str(LEAN))
import pipeline as parent
from depth_data import TABLE, PLATFORMS, base_locked, configure_features, digest, read, write
from predict_table import blind
from qwen_cache import get_replies, input_key
from metrics import init_evaluator, ious
from score_table import summary

RUN = TABLE.parent / "3eed-lean-width-20261129"
ARMS = {"w08":.8, "w10":1., "w12":1.2}
DEFAULT = "w10"
SETTINGS = (*PLATFORMS, "union")
SOURCE = tuple(f"{p}-train" for p in PLATFORMS)
EVALUATE = None


def lock():
    baseline = parent.lock()
    release = read(parent.RUN/"release-seal.json")
    assert release["pins"] == baseline
    for p,h in release["study_files"].items():
        assert digest(LEAN/p)==h,p
    pins = dict(protocol=digest(HERE/"PROTOCOL.json"), calibrator=digest(Path(__file__)),
                lean_release=digest(parent.RUN/"release-seal.json"), lean_data=digest(parent.RUN/"lock.json"),
                source_training_config=digest(parent.RUN/"training-contract.json"),
                qwen_plan=baseline["qwen_plan"], inputs=baseline["inputs"])
    RUN.mkdir(exist_ok=True,parents=True)
    path = RUN/"lock.json"
    if path.is_file():
        assert read(path)==pins
    else:
        write(path,pins)
    return pins


def scaled(frame, replies, arm, *, audit=False):
    import lean

    if arm==DEFAULT:
        return lean.pool(frame,replies,audit=audit)
    depth_support = lean.depth_support

    def shifted(frame, spec, size, window, width):
        return depth_support(frame,spec,size,window,width*ARMS[arm])
    with patch.object(lean,"depth_support",shifted):
        return lean.pool(frame,replies,audit=audit)


def predict_worker(task):
    row,replies=task
    records={}
    for a in ARMS:
        if replies is None:
            boxes,route=[None],"missing_input"
        else:
            boxes,_,meta,_=scaled(row["frame"],replies,a)
            route=meta["readout"]
        records[a]=(boxes,route)
    return dict(uid=row["uid"],recording=row["recording"],suffix=row["frame"]["suffix"],pools=records)


def selection(data):
    names=list(ARMS)
    return max(names,key=lambda a:(data[a]["acc50"],data[a]["miou"],-data[a]["fallback_rate"],
                                  -abs(ARMS[a]-1.),-ARMS[a]))


def oracle(task):
    platform,row,truth=task
    unique, mapping={},{}
    for a,(boxes,_) in row["pools"].items():
        keys=(None if b is None else tuple(b) for b in boxes)
        mapping[a]=[unique.setdefault(key,len(unique)) for key in keys]
    values=ious(truth,{i:k for k,i in unique.items()},platform,row["suffix"],EVALUATE)["official"]
    return {a:max(values[i] for i in ids) for a,ids in mapping.items()}


def initialize_scores():
    global EVALUATE
    import torch

    torch.set_num_threads(1)
    EVALUATE=init_evaluator()


def predict(workers):
    locked=lock()
    sys.addaudithook(blind)
    configure_features(False)
    inventory=read(TABLE/"inventory.json")
    cache,_=get_replies(SOURCE)
    for p,name in zip(PLATFORMS,SOURCE,strict=True):
        path=TABLE/"inputs"/f"{name}.json"
        assert digest(path)==locked["inputs"][name]==inventory["inputs"][name]
        all_rows=read(path)
        rows=[r for r in all_rows if r["role"]=="calibration"]
        calibr=inventory["platforms"][p]["train"]
        rec={r["recording"] for r in rows}
        assert len(rows)==calibr["roles"]["calibration"]
        assert rec==set(calibr["calibration_recordings"])
        assert not rec & {r["recording"] for r in all_rows if r["role"]=="train"}
        jobs=((row,None if row["missing"] else cache[input_key(row["frame"])]) for row in rows)
        with ProcessPoolExecutor(workers) as pool:
            records=list(pool.map(predict_worker,jobs,chunksize=5))
        file=RUN/f"{p}-calibration.json"
        write(file,records)
        write(file.with_suffix(".seal.json"),dict(payload=digest(file),lock=digest(RUN/"lock.json"),
                                                  n=len(records),labels_read=False))
        print("Source calibration pools sealed",p,len(records),flush=True)


def choose(workers):
    lock()
    configure_features(False)
    inventory=read(TABLE/"inventory.json")
    numbers,receipts={},{}
    with ProcessPoolExecutor(workers,initializer=initialize_scores) as pool:
        for p in PLATFORMS:
            file=RUN/f"{p}-calibration.json"
            seal=file.with_suffix(".seal.json")
            receipt=read(seal)
            assert receipt["lock"]==digest(RUN/"lock.json") and receipt["payload"]==digest(file)
            assert not receipt["labels_read"]
            records=read(file)
            assert len(records)==receipt["n"]==inventory["platforms"][p]["train"]["roles"]["calibration"]
            name=f"{p}-train"
            path=TABLE/"labels-offline"/f"{name}.json"
            assert digest(path)==inventory["labels"][name]
            labels={row["uid"]:row["box"] for row in read(path)}
            values=list(pool.map(oracle,((p,row,labels[row["uid"]]) for row in records),chunksize=12))
            numbers[p]={a:dict(summary(np.array([r[a] for r in values])),
                             fallback_rate=100*sum(row["pools"][a][1]=="qwen_fallback" for row in records)/len(records))
                        for a in ARMS}
            receipts[p]=digest(seal)
    numbers["union"]={a:{metric:float(np.mean([numbers[p][a][metric] for p in PLATFORMS]))
                          for metric in ("acc25","acc50","miou","fallback_rate")} for a in ARMS}
    result=dict(choices={s:selection(numbers[s]) for s in SETTINGS}, calibration=numbers,
                source_seals=receipts,val_labels_read=False,lock=digest(RUN/"lock.json"))
    file=RUN/"choice.json"
    if file.exists():
        assert read(file)==result
    else:
        write(file,result)
    print("Choice sealed",result["choices"],flush=True)


def decision():
    data=read(RUN/"choice.json")
    assert data["lock"]==digest(RUN/"lock.json") and not data["val_labels_read"]
    assert set(data["choices"])==set(SETTINGS) and set(data["choices"].values())<=set(ARMS)
    return data["choices"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("predict","choose"))
    p.add_argument("--workers",type=int,default=14)
    args=p.parse_args()
    {"predict":predict,"choose":choose}[args.phase](args.workers)
