"""Calibration-pool search for Lean's ground and minimum-support parameters."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent/"3eed_lean_width_20261129"
sys.path.append(str(WIDTH))
import calibrate as width
from calibrate import PLATFORMS, SETTINGS, SOURCE, TABLE, configure_features, digest, read, write
from predict_table import blind
from qwen_cache import get_replies, input_key
from score_table import summary

RUN=TABLE.parent/"3eed-lean-params-20261129"
GRID={f"n{n}g{h}":(n,h/100.) for n in (5,8,12) for h in (10,20,30)}
DEFAULT="n8g20"
TAUS={"t025":.025,"t05":.05,"t10":.10}
BASE_TAU="t05"
ORIGINAL=width.RUN


def lock():
    upstream=width.lock()
    seal=read(ORIGINAL/"release-seal.json")
    assert seal["pins"]==upstream and set(width.decision().values())=={"w08"}
    for name,value in seal["sources"].items():
        assert digest(WIDTH/name)==value
    ref=dict(protocol=digest(HERE/"PROTOCOL.json"),calibration=digest(Path(__file__)),
             parent=digest(ORIGINAL/"release-seal.json"),original_fit=digest(ORIGINAL/"fit-lock.json"),
             inputs=upstream["inputs"],qwen_plan=upstream["qwen_plan"])
    RUN.mkdir(parents=True,exist_ok=True)
    path=RUN/"lock.json"
    if path.exists():
        assert read(path)==ref
    else:
        write(path,ref)
    return ref


def support(frame,spec,size,window,span,*,minimum,ground_cut):
    import lean
    import binding

    g=lean.g
    uv,cloud=g.raw_returns(frame,spec,size)
    ids,cells=g.z_buffer(uv,cloud,np.arange(len(uv)))
    parts=g.reserve(cells)
    in_window=g.inside(uv[ids],window)
    fit,selection,audit=(cloud[ids[in_window & (parts==i)]] for i in range(3))
    if len(fit)<minimum:
        return
    scene,_=g.fit_sample(frame,spec,size)
    ground=g.regions.terrain(scene) if len(scene)>=12 else np.full(3,np.nan)
    if not np.isfinite(ground).all():
        return
    xyz=g.rigid_xyz(fit,np.linalg.inv(g.model_to_camera_matrix(spec)))
    fg=xyz[:,2]-xyz[:,:2]@ground[:2]-ground[2]>ground_cut
    with patch.object(binding,"MIN_SUPPORT",minimum):
        for indices,start in lean.depth_windows(fit[fg,2],.8*span):
            def inside(rays):
                return rays[(rays[:,2]>=start)&(rays[:,2]<=start+.8*span)]
            yield xyz[fg][indices],ground,inside(selection),inside(audit)


def pool(frame,replies,key,*,audit=False):
    import lean

    if key==DEFAULT:
        return width.scaled(frame,replies,"w08",audit=audit)
    minimum,ground_cut=GRID[key]
    with patch.object(lean,"depth_support",partial(support,minimum=minimum,ground_cut=ground_cut)):
        return lean.pool(frame,replies,audit=audit)


def worker(task):
    row,replies,reference=task
    by={}
    for h in GRID:
        if replies is None:
            boxes,route=[None],"missing_input"
        else:
            boxes,_,meta,_=pool(row["frame"],replies,h)
            route=meta["readout"]
        by[h]=boxes,route
    assert by[DEFAULT]==tuple(reference["pools"]["w08"]),row["uid"]
    return dict(uid=row["uid"],suffix=row["frame"]["suffix"],recording=row["recording"],pools=by)


def predict(workers):
    pins=lock()
    sys.addaudithook(blind)
    configure_features(False)
    inventory=read(TABLE/"inventory.json")
    cache,_=get_replies(SOURCE)
    for p,split in zip(PLATFORMS,SOURCE,strict=True):
        f=TABLE/"inputs"/f"{split}.json"
        assert digest(f)==pins["inputs"][split]==inventory["inputs"][split]
        raw=read(f)
        rows=[r for r in raw if r["role"]=="calibration"]
        assert len(rows)==inventory["platforms"][p]["train"]["roles"]["calibration"]
        assert not {r["recording"] for r in rows}&{r["recording"] for r in raw if r["role"]=="train"}
        past=ORIGINAL/f"{p}-calibration.json"
        assert read(past.with_suffix(".seal.json"))["payload"]==digest(past)
        ref=read(past)
        assert [x["uid"] for x in rows]==[x["uid"] for x in ref]
        tasks=((r,None if r["missing"] else cache[input_key(r["frame"])],b) for r,b in zip(rows,ref,strict=True))
        with ProcessPoolExecutor(workers) as executor:
            payload=list(executor.map(worker,tasks,chunksize=4))
        path=RUN/f"{p}-geometry.json"
        write(path,payload)
        write(path.with_suffix(".seal.json"),dict(n=len(payload),payload=digest(path),lock=digest(RUN/"lock.json"),labels_read=False))
        print("Sealed source geometry grid",p,len(payload),flush=True)


def pick(rows):
    return max(GRID,key=lambda h:(rows[h]["acc50"],rows[h]["miou"],-rows[h]["fallback_rate"],
               -abs(GRID[h][0]-8),-abs(GRID[h][1]-.2),-GRID[h][0],-GRID[h][1]))


def choose(workers):
    lock()
    configure_features(False)
    inv=read(TABLE/"inventory.json")
    numbers,seals={},{}
    with ProcessPoolExecutor(workers,initializer=width.initialize_scores) as executor:
        for p,split in zip(PLATFORMS,SOURCE,strict=True):
            path=RUN/f"{p}-geometry.json"
            seal=path.with_suffix(".seal.json")
            proof=read(seal)
            assert proof["payload"]==digest(path) and proof["lock"]==digest(RUN/"lock.json") and not proof["labels_read"]
            rows=read(path)
            assert len(rows)==proof["n"]==inv["platforms"][p]["train"]["roles"]["calibration"]
            labels=TABLE/"labels-offline"/f"{split}.json"
            assert digest(labels)==inv["labels"][split]
            truth={r["uid"]:r["box"] for r in read(labels)}
            scored=list(executor.map(width.oracle,((p,r,truth[r["uid"]]) for r in rows),chunksize=12))
            numbers[p]={h:dict(summary(np.array([r[h] for r in scored])),
                              fallback_rate=100*sum(r["pools"][h][1]=="qwen_fallback" for r in rows)/len(rows))
                        for h in GRID}
            seals[p]=digest(seal)
    numbers["union"]={h:{k:float(np.mean([numbers[p][h][k] for p in PLATFORMS]))
                         for k in ("acc25","acc50","miou","fallback_rate")} for h in GRID}
    result=dict(choices={p:pick(numbers[p]) for p in SETTINGS},scores=numbers,
                source_seals=seals,val_labels_read=False,lock=digest(RUN/"lock.json"))
    p=RUN/"geometry-choice.json"
    if p.exists():
        assert read(p)==result
    else:
        write(p,result)
    print("Geometry choices sealed",result["choices"],flush=True)


def decision():
    choice=read(RUN/"geometry-choice.json")
    assert choice["lock"]==digest(RUN/"lock.json") and not choice["val_labels_read"]
    assert set(choice["choices"])==set(SETTINGS)
    return choice


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("predict","choose"))
    cli.add_argument("--workers",type=int,default=14)
    args=cli.parse_args()
    {"predict":predict,"choose":choose}[args.phase](args.workers)
