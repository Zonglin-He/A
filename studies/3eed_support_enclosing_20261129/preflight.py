"""Compare support coverage, reference volume, and Oracle before matched training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PARAM_DIR=HERE.parent/"3eed_lean_params_20261129"
sys.path.append(str(PARAM_DIR))
import param_calibration as prev
import sweep
from param_calibration import PLATFORMS, SETTINGS, TABLE, configure_features, digest, read, write
from predict_table import blind
from qwen_cache import get_replies,input_key
from score_table import summary

RUN=TABLE.parent/"3eed-support-enclosing-20261129"
KINDS=("original","enclosing")


def lock():
    base=prev.lock()
    geometry,temperature,models,config=sweep.final()
    assert sweep.RUN==prev.RUN
    release=read(prev.RUN/"release-seal.json")
    assert hcheck(release["files"],PARAM_DIR)
    assert release["outputs"]["final-choice.json"]==config
    assert release["checkpoints"]=={s:v[1] for s,v in models.items()}
    assert release["outputs"]["results.json"]==digest(prev.RUN/"results.json")
    pins=dict(protocol=digest(HERE/"PROTOCOL.json"),reference=digest(HERE/"enclosing.py"),pilot=digest(Path(__file__)),
              prior=digest(prev.RUN/"release-seal.json"),configuration=config,choice=geometry,temperature=temperature,
              inputs=base["inputs"],qwen_plan=base["qwen_plan"])
    RUN.mkdir(parents=True,exist_ok=True)
    ref=RUN/"lock.json"
    if ref.is_file():
        assert read(ref)==pins
    else:
        write(ref,pins)
    return pins


def hcheck(files,folder):
    return all(digest(folder/name)==expected for name,expected in files.items())


def worker(job):
    row,replies,reference,keys=job
    from enclosing import pool

    variants={}
    for key in keys:
        shapes={name:[] for name in KINDS}
        if replies is None:
            boxes={name:[None] for name in KINDS}
            audit={name:{} for name in KINDS}
        else:
            boxes,cases,audit={},{},{}
            for name in KINDS:
                boxes[name],cases[name],_,audit[name]=pool(row["frame"],replies,key,audit=True,
                                                          enlarged=name=="enclosing",diagnostics=shapes[name])
            assert (cases["original"] is None)==(cases["enclosing"] is None)
            if cases["original"] is not None:
                for field in ("measured","selection","prior","transform"):
                    np.testing.assert_array_equal(cases["original"][field],cases["enclosing"][field])
        assert boxes["original"]==reference["pools"][key][0]
        assert all(len(a)<=18 for a in boxes.values()) and len(shapes["original"])==len(shapes["enclosing"])
        variants[key]=dict(boxes=boxes,shapes=shapes,audit=audit)
    return dict(uid=row["uid"],suffix=row["frame"]["suffix"],variants=variants)


def build(workers):
    meta=lock()
    sys.addaudithook(blind)
    configure_features(False)
    cache,_=get_replies(prev.SOURCE)
    for p,split in zip(PLATFORMS,prev.SOURCE,strict=True):
        f=TABLE/"inputs"/f"{split}.json"
        assert digest(f)==meta["inputs"][split]
        rows=[r for r in read(f) if r["role"]=="calibration"]
        key_set=sorted({meta["choice"][p],meta["choice"]["union"]})
        reference=prev.RUN/f"{p}-geometry.json"
        ref=reference.with_suffix(".seal.json")
        assert digest(ref)==prev.decision()["source_seals"][p] and read(ref)["payload"]==digest(reference)
        saved=read(reference)
        assert [r["uid"] for r in rows]==[r["uid"] for r in saved]
        jobs=((r,None if r["missing"] else cache[input_key(r["frame"])],b,key_set)
              for r,b in zip(rows,saved,strict=True))
        with ProcessPoolExecutor(workers) as ex:
            result=list(ex.map(worker,jobs,chunksize=5))
        out=RUN/f"{p}-pretrain.json"
        write(out,result)
        write(out.with_suffix(".seal.json"),dict(lock=digest(RUN/"lock.json"),payload=digest(out),labels_read=False))
        print("Paired source candidates and diagnostics sealed",p,len(result),flush=True)


def oracle(job):
    platform,row,target=job
    from calibrate import oracle as official

    arms={key+"_"+name:(value["boxes"][name],None) for key,value in row["variants"].items() for name in KINDS}
    return official((platform,dict(suffix=row["suffix"],pools=arms),target))


def diagnostic(records,key):
    meta={name:[v for r in records for v in r["variants"][key]["shapes"][name]] for name in KINDS}
    answer={}
    for name, rows in meta.items():
        sizes=np.array([r["volume"] for r in rows])
        counts=Counter()
        for r in records:
            counts.update(r["variants"][key]["audit"][name])
        answer[name]=dict(n=len(rows), covered=sum(v["inside"] for v in rows),
                          points=sum(v["points"] for v in rows), copies_by_candidate=int(sum(
                          len(r["variants"][key]["boxes"][name]) for r in records)),
                          volume_median=float(np.median(sizes)), volume_p90=float(np.quantile(sizes,.9)),
                          checks=dict(counts))
    a,b=([r["volume"] for r in meta[k]] for k in KINDS)
    fold=np.array(b)/a
    answer["paired"]=dict(median=float(np.median(fold)),p90=float(np.quantile(fold,.9)),
                          p99=float(np.quantile(fold,.99)),over2=int((fold>2).sum()))
    return answer


def score(workers):
    meta=lock()
    configure_features(False)
    from calibrate import initialize_scores

    inventory=read(TABLE/"inventory.json")
    ph={}
    with ProcessPoolExecutor(workers,initializer=initialize_scores) as ex:
        for p in PLATFORMS:
            f=RUN/f"{p}-pretrain.json"
            stamp=f.with_suffix(".seal.json")
            receipt=read(stamp)
            assert receipt["lock"]==digest(RUN/"lock.json") and receipt["payload"]==digest(f) and not receipt["labels_read"]
            labels=TABLE/"labels-offline"/f"{p}-train.json"
            assert digest(labels)==inventory["labels"][f"{p}-train"]
            records=read(f)
            assert len(records)==inventory["platforms"][p]["train"]["roles"]["calibration"]
            truth={r["uid"]:r["box"] for r in read(labels)}
            values=list(ex.map(oracle,((p,r,truth[r["uid"]]) for r in records),chunksize=10))
            ph[p]=dict(seal=digest(stamp),n=len(records),by_key={
                k:dict(evaluation={a:summary(np.array([r[k+"_"+a] for r in values])) for a in KINDS},
                       diagnostics=diagnostic(records,k))
                for k in records[0]["variants"]})
            for k,d in ph[p]["by_key"].items():
                assert d["diagnostics"]["enclosing"]["covered"]==d["diagnostics"]["enclosing"]["points"]
                assert d["evaluation"]["original"]=={m:prev.decision()["scores"][p][k][m]
                        for m in ("n","acc25","acc50","miou")}
                print("Source pre-training Oracle",p,k,{a:round(v["acc50"],2) for a,v in d["evaluation"].items()},flush=True)
    write(RUN/"pretrain.json",dict(per_platform=ph,lock=digest(RUN/"lock.json"),phase="source_only_before_training"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("build","score"))
    cli.add_argument("--workers",type=int,default=14)
    args=cli.parse_args()
    {"build":build,"score":score}[args.phase](args.workers)
