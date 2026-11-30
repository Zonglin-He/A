"""Pair two direct depth-window variants with sealed TF2 on all available Val."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_training_free_full_val_20261130"))
import measure as previous
import full_val as base
from patch_geometry import Grid
from depth_entry import fallback,predict_pair

RUN=base.WORK/"runs/3eed-tf2-depth-only-20261130"
PLATFORMS=base.PLATFORMS
ARMS=("TF2","D1","D2")
GRIDS={}


@dataclass(frozen=True)
class GroundGrid:
    w: int
    h: int
    size: np.ndarray
    marks: np.ndarray

    indices = Grid.indices


def lock():
    pins=base.locked()
    prior=base.RUN/"release-seal.json"
    frozen=base.read(prior)
    assert frozen["plan"]==base.digest(base.RUN/"plan.json")
    assert frozen["result"]==base.digest(base.RUN/"results.json")
    assert pins==base.read(base.RUN/"plan.json")
    value=dict(tf2_full=base.digest(prior),tf2_method=pins["method"],qwen=pins["qwen"]["plan"],
               inventory=pins["inventory"],vision=frozen["vision"],
               code={x:base.digest(HERE/x) for x in ("PROTOCOL.json","depth_entry.py","experiment.py")})
    RUN.mkdir(exist_ok=True)
    target=RUN/"lock.json"
    if target.is_file():
        assert base.read(target)==value
    else:
        base.write(target,value)
    return value


def grids():
    pins=base.locked()
    known,pending=previous.local_plan(pins)
    _,receipt=previous.vision_receipt()
    assert receipt==lock()["vision"]
    previous.consume(known,pending,base.digest(base.RUN/"plan.json"))
    assert not pending and len(known)==pins["shared_image_count"]
    return {im:GroundGrid(shape[1],shape[0],np.asarray(size),np.asarray(points,float).reshape(-1,2))
            for im,(_,size,shape,points,_) in known.items()}


def init_worker(grid):
    global GRIDS
    GRIDS=grid
    base.source_paths(base.WORK/"assets/upstream-3eed")
    base.tf.configure()


def predict_row(job):
    item,reply=job
    if item["missing"]:
        options={a:fallback(None,"missing_input") for a in ARMS[1:]}
    else:
        frame=item["frame"]
        options=predict_pair(frame,reply,GRIDS[frame["rgb_sha"]])
    assert all(0<=v["candidate_count"]<=2 for v in options.values())
    return dict(uid=item["uid"],suffix=item["frame"]["suffix"],arms=options)


def archived(platform, pins):
    folder=base.RUN/"predictions"
    path=folder/f"{platform}.json"
    stamp=path.with_suffix(".seal.json")
    receipt=base.read(stamp)
    archive=base.read(base.RUN/"release-seal.json")["predictions"]
    assert base.digest(stamp)==archive[platform]["tf2"]
    assert receipt["vision"]==pins["vision"] and not receipt["labels_read"]
    assert receipt["payload"]==base.digest(path) and receipt["n"]==base.COUNTS[platform]
    return base.read(path),base.digest(stamp)


def build(workers):
    sys.addaudithook(base.blind)
    pins=lock()
    targets,_=base.roster()
    replies,receipt=base.replies(targets)
    assert receipt==base.locked()["qwen"] and not any(receipt["absent"].values())
    from qwen_cache import input_key

    grid=grids()
    dest=RUN/"predictions"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers,initializer=init_worker,initargs=(grid,)) as ex:
        for p,values in targets.items():
            start=perf_counter()
            reference,parent=archived(p,pins)
            args=((r,None if r["missing"] else replies[input_key(r["frame"])]) for r in values)
            output=list(ex.map(predict_row,args,chunksize=16))
            replay=Counter()
            for row,old in zip(output,reference,strict=True):
                assert row["uid"]==old["uid"] and row["suffix"]==old["suffix"]
                row["arms"]["TF2"]=old
                if old["readout"] != "hierarchy":
                    d1=row["arms"]["D1"]
                    assert d1["box"]==old["box"] and d1["candidate_count"]==old["candidate_count"],row["uid"]
                    assert d1["selected"]==old["selected"] and d1["extent_corrected"]==old["extent_corrected"]
                    replay[old["readout"]]+=1
            path=dest/f"{p}.json"
            base.write(path,output)
            base.write(path.with_suffix(".seal.json"),dict(lock=base.digest(RUN/"lock.json"),payload=base.digest(path),
                       n=len(output),labels_read=False,paired_tf2=parent,exact_fallback_replay=replay,
                       geometry_seconds=perf_counter()-start))
            print("Sealed",p,len(output),flush=True)


def score_row(job):
    from metrics import ious

    p,row,truth=job
    return ious(truth,{a:v["box"] for a,v in row["arms"].items()},p,row["suffix"],previous.EVALUATOR)


def group_metrics(scores,groups):
    from score_table import summary

    result={}
    for kind in ("official","oriented"):
        arr={p:{a:np.array([r[kind][a] for r in scores[p]]) for a in ARMS} for p in PLATFORMS}
        platform={a:{p:summary(arr[p][a]) for p in PLATFORMS} for a in ARMS}
        pooled={a:summary(np.concatenate([arr[p][a] for p in PLATFORMS])) for a in ARMS}
        macro={a:{m:float(np.mean([v[m] for v in parts.values()])) for m in base.METRICS} for a,parts in platform.items()}
        comparisons={}
        for a,b in (("D1","TF2"),("D2","D1"),("D2","TF2")):
            pairs={p:{"TF2":v[a],"historical_F":v[b]} for p,v in arr.items()}
            comparisons[f"{a}-{b}"]=previous.paired(pairs,groups)
        result[kind]=dict(platform=platform,pooled=pooled,macro=macro,paired=comparisons)
    return result


def audit(rows):
    out={}
    for a in ARMS[1:]:
        records=[r["arms"][a] for r in rows]
        depth=[r for r in records if r["readout"]=="depth_only"]
        out[a]=dict(routes=Counter(r["readout"] for r in records),
                    global_fit_queries=sum(r["ground_fits"]>0 for r in records),
                    local_fit_queries=sum(r["local_sites"]>0 for r in records),
                    local_anchor_queries=sum(r["local_anchors"]>0 for r in records),
                    local_sites=sum(r["local_sites"] for r in records),checked_sites=sum(r["checked_sites"] for r in records),
                    anchor_eligible=len(depth),supported_points_median=float(np.median([r["support"] for r in depth])) if depth else 0.,
                    changed_vs_tf2=sum(r["arms"][a]["box"]!=r["arms"]["TF2"]["box"] for r in rows))
    assert out["D2"]["global_fit_queries"]==0
    out["D2"]["changed_vs_D1"]=sum(r["arms"]["D2"]["box"]!=r["arms"]["D1"]["box"] for r in rows)
    return out


def score(workers):
    lock()
    inputs,inv=base.roster()
    staged,seals,replays,counts={},{},{},{}
    for p in PLATFORMS:
        folder=RUN/"predictions"
        path=folder/f"{p}.json"
        stamp=path.with_suffix(".seal.json")
        proof=base.read(stamp)
        assert not proof["labels_read"] and proof["payload"]==base.digest(path)
        assert proof["lock"]==base.digest(RUN/"lock.json") and proof["n"]==base.COUNTS[p]
        assert proof["paired_tf2"]==base.read(base.RUN/"release-seal.json")["predictions"][p]["tf2"]
        staged[p]=base.read(path)
        seals[p]=base.digest(stamp)
        replays[p]=proof["exact_fallback_replay"]
        assert [r["uid"] for r in staged[p]]==[r["uid"] for r in inputs[p]]
        counts[p]=audit(staged[p])
    scorebook={}
    # All platform seals have been checked before opening the first GT file.
    with ProcessPoolExecutor(workers,initializer=previous.init_eval) as ex:
        for p,records in staged.items():
            path=base.TABLE/"labels-offline"/f"{p}-val.json"
            assert base.digest(path)==inv["labels"][f"{p}-val"]
            gt={r["uid"]:r["box"] for r in base.read(path)}
            assert gt.keys()=={r["uid"] for r in records}
            scorebook[p]=list(ex.map(score_row,((p,r,gt[r["uid"]]) for r in records),chunksize=32))
            base.write(RUN/"predictions"/f"{p}.scores.json",[dict(uid=r["uid"],**s) for r,s in zip(records,scorebook[p],strict=True)])
            print("Scored",p,len(records),flush=True)
    base.source_paths(base.WORK/"assets/upstream-3eed")
    groups={p:[r["recording"] for r in rows] for p,rows in inputs.items()}
    metrics=group_metrics(scorebook,groups)
    archived=base.read(base.RUN/"results.json")["result"]
    for kind,value in metrics.items():
        for summary in ("platform","pooled","macro"):
            assert value[summary]["TF2"]==archived[kind][summary]["TF2"]
    result=RUN/"results.json"
    base.write(result,dict(metrics=metrics,n=base.COUNTS,audit=counts,exact_fallback_replay=replays,
                           recordings={p:len(set(g)) for p,g in groups.items()},new_model_calls=0,training_steps=0))
    base.write(RUN/"release-seal.json",dict(result=base.digest(result),lock=base.digest(RUN/"lock.json"),predictions=seals))
    print(metrics["official"]["pooled"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("build","score"))
    parser.add_argument("--workers",type=int,default=8)
    opt=parser.parse_args()
    {"build":build,"score":score}[opt.phase](opt.workers)
