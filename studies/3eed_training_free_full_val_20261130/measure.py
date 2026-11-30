"""Reproduce the frozen TF2 entry, then pair it with historical F on full Val."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
from time import monotonic,sleep

import numpy as np

from full_val import (BATCH, COUNTS, FROZEN, METRICS, PATCH, PILOT, PLATFORMS, REGISTRATION, RUN, TABLE, WORK,
                     blind, blocks, digest, locked, read, registered_predictor, replies, roster, source_paths, write)

HERE=Path(__file__).resolve().parent
PREDICTOR=None
EVALUATOR=None
PRED_BATCH=64
ARMS=("TF2","historical_F")


def prediction_pin():
    lock=locked()
    assert not any(lock["qwen"]["absent"].values())
    value=dict(plan=digest(RUN/"plan.json"),scoring_code=digest(HERE/"measure.py"),registration=lock["method"])
    file=RUN/"prediction-lock.json"
    if file.exists():
        assert read(file)==value
    else:
        write(file,value)
    return digest(file)


def init_prediction():
    global PREDICTOR
    source_paths(WORK/"assets/upstream-3eed")
    PREDICTOR=registered_predictor(read(REGISTRATION))
    assert hasattr(PREDICTOR,"prepare_auxiliary")


@lru_cache(maxsize=4)
def load_grid(key, receipt):
    from patch_geometry import Grid

    checksum,size,grid,marks,reused=receipt
    path=(PATCH if reused else RUN)/"vision"/f"{key}.npy"
    assert digest(path)==checksum
    values=np.load(path,allow_pickle=False,mmap_mode="r")
    assert values.shape==(*grid,1024) and values.dtype==np.float16
    return Grid(values,dict(grid=grid,size=size,ground_points=marks))


def predict_query(job):
    row,reply,cache=job
    if row["missing"]:
        result=dict(box=None,candidate_count=0,selected=0,readout="missing_input",extent_corrected=False)
        return dict(uid=row["uid"],suffix=row["frame"]["suffix"],**result)
    image=row["frame"]["rgb_sha"]
    result=PREDICTOR(row["frame"],reply,auxiliary=(load_grid(image,cache),None))
    assert 0<=result["candidate_count"]<=2
    return dict(uid=row["uid"],suffix=row["frame"]["suffix"],**result)


def pilot_predictions(platform):
    directory=PILOT/"predictions"
    file=directory/f"{platform}.json"
    rec=file.with_suffix(".seal.json")
    assert digest(rec)==read(PILOT/"release-seal.json")["predictions"][platform]
    proof=read(rec)
    assert digest(file)==proof["payload"] and not proof["labels_read"]
    return {r["uid"]:r for r in read(file)}


def local_plan(data):
    known={k:(r[0],tuple(r[1]),tuple(r[2]),tuple(map(tuple,r[3])),True)
           for k,r in data["shared_images"].items()}
    return known,dict(blocks(data))


def consume(known,pending,plan_sha):
    for offset,group in list(pending.items()):
        path=RUN/"vision"/f"{offset:05d}.json"
        if not path.is_file():
            continue
        rec=read(path)
        assert rec["plan"]==plan_sha and list(rec["members"])==[i[0] for i in group]
        for key,v in rec["members"].items():
            assert key not in known and key==v["image_sha"]
            known[key]=(v["sha"],tuple(v["size"]),tuple(v["grid"]),tuple(map(tuple,v["ground_points"])),False)
        del pending[offset]


def vision_receipt():
    plan=locked()
    file=RUN/"vision/seal.json"
    receipt=read(file)
    assert receipt["plan"]==digest(RUN/"plan.json") and not receipt["labels_read"]
    assert receipt["n"]==len(plan["pending"])
    expected={f"{offset:05d}.json" for offset,_ in blocks(plan)}
    assert receipt["stamps"].keys()==expected
    for name,checksum in receipt["stamps"].items():
        assert digest(RUN/"vision"/name)==checksum
    return receipt,digest(file)


def validate_chunk(path,group,pin):
    stamp=read(path.with_suffix(".seal.json"))
    assert stamp["pin"]==pin and stamp["payload"]==digest(path) and not stamp["labels_read"]
    rows=read(path)
    assert len(rows)==stamp["n"] and [r["uid"] for r in rows]==[r["uid"] for r in group]
    return rows


def predict_all(workers):
    sys.addaudithook(blind)
    pin=prediction_pin()
    lock=locked()
    plan_sha=digest(RUN/"plan.json")
    targets,_=roster()
    cache,summary=replies(targets)
    assert lock["qwen"]==summary
    from qwen_cache import input_key

    known,pending=local_plan(lock)
    root=RUN/"predictions"
    root.mkdir(exist_ok=True)
    pilots={p:pilot_predictions(p) for p in PLATFORMS}
    jobs={}
    for p,queries in targets.items():
        directory=root/p
        directory.mkdir(exist_ok=True)
        for start in range(0,len(queries),PRED_BATCH):
            jobs[p,start]=queries[start:start+PRED_BATCH]
    done=Counter()
    with ProcessPoolExecutor(workers,initializer=init_prediction) as executor:
        last_change=monotonic()
        while jobs:
            pending_before=len(pending)
            consume(known,pending,plan_sha)
            if pending_before!=len(pending):
                last_change=monotonic()
            ready=[]
            for (p,start),group in jobs.items():
                path=root/p/f"{start:05d}.json"
                if path.with_suffix(".seal.json").is_file():
                    validate_chunk(path,group,pin)
                    ready.append((p,start))
                elif all(r["missing"] or r["frame"]["rgb_sha"] in known for r in group):
                    values=[(r,None,None) if r["missing"] else
                            (r,cache[input_key(r["frame"])],known[r["frame"]["rgb_sha"]]) for r in group]
                    rows=list(executor.map(predict_query,values,chunksize=3))
                    for r in rows:
                        old=pilots[p].get(r["uid"])
                        if old is not None:
                            assert r["box"]==old["boxes"]["TF2"],r["uid"]
                            assert r["candidate_count"]==old["stats"]["candidates"],r["uid"]
                    write(path,rows)
                    write(path.with_suffix(".seal.json"),dict(pin=pin,payload=digest(path),n=len(rows),labels_read=False))
                    ready.append((p,start))
                else:
                    continue
                done[p]+=len(group)
                if done[p]%512==0 or done[p]==COUNTS[p]:
                    print("Predictions",p,done[p],"/",COUNTS[p], "vision known",len(known),flush=True)
            for key in ready:
                del jobs[key]
            if ready:
                last_change=monotonic()
            else:
                if monotonic()-last_change>600:
                    raise TimeoutError("No new verified image or prediction batches in 10 minutes")
                sleep(4)
    # The last geometry batch may finish just before the producer writes its summary.
    f=RUN/"vision/seal.json"
    deadline=monotonic()+120
    while not f.is_file() and monotonic()<deadline:
        sleep(2)
    _,vision=vision_receipt()
    for p,queries in targets.items():
        all_rows=[]
        chunks={}
        for start in range(0,len(queries),PRED_BATCH):
            path=root/p/f"{start:05d}.json"
            all_rows.extend(validate_chunk(path,queries[start:start+PRED_BATCH],pin))
            chunks[path.name]=digest(path.with_suffix(".seal.json"))
        file=root/f"{p}.json"
        assert len(all_rows)==COUNTS[p]
        write(file,all_rows)
        write(file.with_suffix(".seal.json"),dict(pin=pin,vision=vision,payload=digest(file),n=len(all_rows),chunks=chunks,
                                                  pilot_replayed=len(pilots[p]),labels_read=False))
        print("Sealed full-platform TF2",p,len(all_rows),flush=True)


def init_eval():
    global EVALUATOR
    source_paths(WORK/"assets/upstream-3eed")
    from metrics import init_evaluator
    import torch

    torch.set_num_threads(1)
    EVALUATOR=init_evaluator()


def score_row(job):
    from metrics import ious

    p,record,suffix,truth,actual,f=job
    return dict(uid=record,**ious(truth,{"TF2":actual,"historical_F":f},p,suffix,EVALUATOR))


def load_sealed(p,lock,vision,pin):
    file=RUN/"predictions"/f"{p}.json"
    stamp=file.with_suffix(".seal.json")
    receipt=read(stamp)
    assert receipt["payload"]==digest(file) and receipt["pin"]==pin and receipt["vision"]==vision
    assert receipt["n"]==COUNTS[p] and not receipt["labels_read"]
    historical=FROZEN/"predictions"/f"{p}.json"
    reference=historical.with_suffix(".seal.json")
    prior=read(FROZEN/"release-seal.json")
    assert lock["learned_f"]==digest(FROZEN/"release-seal.json") and digest(reference)==prior["predictions"][p]
    from_f=read(reference)
    assert from_f["payload"]==digest(historical) and not from_f["labels_read"] and from_f["n"]==COUNTS[p]
    f={r["uid"]:r for r in read(historical)}
    rows=read(file)
    assert {r["uid"] for r in rows}==f.keys()
    assert all(f[r["uid"]]["suffix"]==r["suffix"] for r in rows)
    return rows,f,dict(tf2=digest(stamp),F=digest(reference))


def paired(values,groups):
    gains={}
    platform_intervals={}
    for i,p in enumerate(PLATFORMS):
        x=values[p]["TF2"]
        y=values[p]["historical_F"]
        diff=np.stack([(x>.25).astype(float)-(y>.25), (x>.50).astype(float)-(y>.50),x-y],axis=1)
        _,ids=np.unique(groups[p],return_inverse=True)
        n=ids.max()+1
        sampled=np.random.default_rng(20261130+i).integers(n,size=(10000,n))
        numerator=np.stack([np.bincount(ids,weights=v)[sampled].sum(axis=1) for v in diff.T],axis=1)
        denominator=np.bincount(ids)[sampled].sum(axis=1)[:,None]
        gains[p]=(numerator,denominator)
        platform_intervals[p]=intervals(numerator/denominator)
    point=np.mean([a/b for a,b in gains.values()],axis=0)
    pooled=sum(a for a,_ in gains.values())/sum(b for _,b in gains.values())
    return dict(platform=platform_intervals,pooled=intervals(pooled),macro=intervals(point))


def intervals(values):
    return {m:[float(v) for v in rng] for m,rng in
            zip(METRICS,np.quantile(100*values,[.025,.975],axis=0).T,strict=True)}


def aggregate(output,groups):
    from score_table import summary

    result={}
    for kind in ("official","oriented"):
        data={p:{a:np.asarray([r[kind][a] for r in output[p]]) for a in ARMS} for p in PLATFORMS}
        platform={a:{p:summary(data[p][a]) for p in PLATFORMS} for a in ARMS}
        pooled={a:summary(np.concatenate([data[p][a] for p in PLATFORMS])) for a in ARMS}
        macro={a:{m:float(np.mean([r[m] for r in rows.values()])) for m in METRICS} for a,rows in platform.items()}
        result[kind]=dict(platform=platform,pooled=pooled,macro=macro,paired=paired(data,groups))
    return result


def score(workers):
    lock=locked()
    pin=prediction_pin()
    data,inv=roster()
    vision,vision_sha=vision_receipt()
    # Finish verifying all prediction receipts before opening any GT file.
    staged={p:load_sealed(p,lock,vision_sha,pin) for p in PLATFORMS}
    for p,(ours,_,_) in staged.items():
        assert [r["uid"] for r in ours]==[r["uid"] for r in data[p]]
    output={}
    census={}
    with ProcessPoolExecutor(workers,initializer=init_eval) as pool:
        for p,(ours,historical,_) in staged.items():
            file=TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(file)==inv["labels"][f"{p}-val"]
            labels={r["uid"]:r["box"] for r in read(file)}
            assert labels.keys()==historical.keys()
            def jobs():
                for row in ours:
                    uid=row["uid"]
                    f=historical[uid]
                    yield (p,uid,row["suffix"],labels[uid],row["box"],f["pool"]["F"][f["selected"]["F"]["union"]])
            output[p]=list(pool.map(score_row,jobs(),chunksize=32))
            census[p]=dict(n=len(ours),routes=Counter(r["readout"] for r in ours),
                           proposals=Counter(str(r["candidate_count"]) for r in ours),
                           projections=sum(r["extent_corrected"] for r in ours))
            write(RUN/"predictions"/f"{p}.scores.json",output[p])
            print("Scored exact paired UID set",p,len(output[p]),flush=True)
    groups={p:[r["recording"] for r in rows] for p,rows in data.items()}
    # This imports the score module, not the prediction worker's label guard.
    source_paths(WORK/"assets/upstream-3eed")
    result=aggregate(output,groups)
    archived=read(FROZEN/"results.json")["metrics"]
    for kind,value in result.items():
        old=archived[kind]["F"]["settings"]["union"]
        for p,v in value["platform"]["historical_F"].items():
            assert v==old["per_platform"][p],(kind,p,v,old["per_platform"][p])
    file=RUN/"results.json"
    write(file,dict(result=result,census=census,pairs={p:v[2] for p,v in staged.items()},
                    inventory=lock["inventory"],counts=COUNTS,recordings={p:len(set(x)) for p,x in groups.items()},
                    missing_vehicle_recordings=inv["platforms"]["waymo"]["val"]["missing"],
                    cache=dict(qwen_replies=lock["qwen"]["present"],qwen_computed=0,ground_reused=len(lock["shared_images"]),
                               ground_added=vision["n"],ground_status=vision["status"],vision_seconds=vision["seconds"]),
                    pilot_exact=sum(read(RUN/"predictions"/f"{p}.seal.json")["pilot_replayed"] for p in PLATFORMS)))
    write(RUN/"release-seal.json",dict(result=digest(file),plan=digest(RUN/"plan.json"),
          prediction_lock=pin,vision=vision_sha,predictions={p:v[2] for p,v in staged.items()}))
    print({a:result["official"]["pooled"][a] for a in ARMS},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("predict","score"))
    cli.add_argument("--workers",type=int,default=10)
    args=cli.parse_args()
    {"predict":predict_all,"score":score}[args.phase](args.workers)
