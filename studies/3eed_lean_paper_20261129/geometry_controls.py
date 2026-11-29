"""Paired frozen-verifier geometry and robustness controls on a fixed Val panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import hashlib
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

from verifier_trials import RUN, PLATFORMS, base, read, write, digest

SIZE = 96
MECHANISM = {
    "fixed_width": ("binding", "width", 2.), "no_ground_filter": ("binding", "filter", -np.inf),
    "one_support": ("binding", "regions", 1), "two_supports": ("binding", "regions", 2),
    "one_heading": ("hypothesis", "heading", 1), "point_witness": ("hypothesis", "point", None),
    "ray_witness": ("hypothesis", "ray", None), "fixed_center": ("hypothesis", "center", None),
    **{f"size_{combo}": ("hypothesis", "size", combo) for combo in ("m", "p", "r", "mp", "mr", "pr")},
}
ROBUSTNESS = {
    **{f"lidar_keep_{v}": ("cloud", "sparse", v/100.) for v in (75,50,25,10)},
    **{f"lidar_{k}_{v}": ("cloud", k, v) for k,vs in dict(noise=(.02,.10,.25),outlier=(.02,.10,.20),
         occlusion=(.10,.25,.40), scanline=(2,3,5), depth=(.10,.30,.60)).items() for v in vs},
    **{f"qwen_{k}_{v}": ("prior", k, v) for k,vs in dict(translate=(.05,.10,.20), window=(.8,1.2),
         size=(.7,.8,.9,1.1,1.2,1.3), yaw=(10,20,45)).items() for v in vs},
    **{f"camera_{k}_{v}": ("calibration", k, v) for k,vs in dict(rotation=(1,2,5),translation=(.05,.15,.30),
         intrinsic=(.02,.05,.10), ground=(.10,.25,.50)).items() for v in vs},
}
SENSITIVITY = {
    **{f"depth_width_{v}": ("binding", "scale", v) for v in (.6,1.,1.2)},
    **{f"minimum_{v}": ("binding", "minimum", v) for v in (3,8,12)},
    **{f"ground_cut_{v}": ("binding", "filter", v) for v in (.10,.30)},
}
ARMS = {"full": ("base",None,None), **MECHANISM, **ROBUSTNESS, **SENSITIVITY}


def signed_interval(reference, support, selection, transform, counts, witness):
    from unified import EPS, RayProjection, AnchorInterval
    import lean

    if witness=="ray":
        # Drop both measured streams from the bound while keeping the same observed first hits.
        depth=lean.live.first_depth(reference,selection,transform)
        half=reference[3:6]/2
        eye,_,points=lean.live.protected_points(reference,support[:0],selection,depth,transform)
    else:
        depth=lean.live.first_depth(reference,selection,transform)
        half=reference[3:6]/2
        eye,fit,entries=lean.live.protected_points(reference,support,selection,depth,transform)
        points=fit if witness=="point" else np.r_[fit,entries]
    if not np.any(depth>0) or not len(points) or (np.abs(eye)<=half+EPS).all():
        return RayProjection(reference,depth,None)
    mode=np.r_[(eye[:2]<-half[:2]).astype(float)-(eye[:2]>half[:2]),1.]
    if witness=="center":
        mode[:]=0
    low,hi=points.min(0),points.max(0)
    bounds=np.where(mode>0,half+hi+EPS,np.where(mode<0,half-low+EPS,2*(np.maximum(-low,hi)+EPS)))
    return RayProjection(reference,depth,AnchorInterval(reference,mode,bounds))


def hypotheses_for(what, value):
    import lean

    hypothesis=lean.hypotheses
    j=-1

    def generate(reference,support,selection,held,prior,transform,stats):
        nonlocal j
        j+=1
        if what=="heading":
            if j%2==0:
                yield from hypothesis(reference,support,selection,held,prior,transform,stats)
            return
        if what in ("ray","point","center"):
            checker=(lambda a,b:True) if what=="point" else lean.first_hits_match
            with patch.object(lean,"project",partial(signed_interval,witness=what)), patch.object(lean,"first_hits_match",checker):
                yield from hypothesis(reference,support,selection,held,prior,transform,stats)
            return
        fixed={"r":reference,"m":reference,"p":reference}
        if len(selection):
            projection=lean.project(reference,support,selection,transform,stats)
            if projection.interval is not None:
                for key,guess in (("p",prior),("m",np.zeros(3))):
                    b=projection.project(guess)
                    if (b[3:6]>1.e-6).all() and lean.first_hits_match(projection.depth,lean.live.first_depth(b,selection,transform)):
                        fixed[key]=b
        yield from (fixed[k] for k in value)

    return generate


def alter_cloud(x,key,v,rng):
    out=x.copy()
    if key=="sparse":
        return out[rng.permutation(len(x))[:int(v*len(x))]]
    if key=="noise":
        out[:,:3]+=rng.normal(0,v,(len(x),3))
    elif key=="outlier":
        extra=x[rng.integers(len(x),size=int(v*len(x)))].copy()
        extra[:,:3]+=rng.normal(0,2.,(len(extra),3))
        out=np.concatenate((out,extra))
    elif key=="occlusion":
        deg=(np.arctan2(x[:,1],x[:,0])/(2*np.pi)+.5)%1.
        out=out[(deg-rng.random())%1.>=v]
    elif key=="scanline":
        elevation=np.rad2deg(np.arctan2(x[:,2],np.linalg.norm(x[:,:2],axis=1)))
        out=out[(np.floor(elevation/.4).astype(int)+rng.integers(v))%v!=0]
    elif key=="depth":
        out[:,:3]+=x[:,:3]*(v/np.maximum(np.linalg.norm(x[:,:3],axis=1),1.e-6))[:,None]
    return out


def alter_reply(frame,reply,key,v):
    name="2d" if key in ("translate","window") else "3d"
    if reply[name]["value"] is None:
        return reply
    value=np.array(reply[name]["value"],dtype=float)
    if name=="2d":
        center=(value[:2]+value[2:])/2
        span=value[2:]-value[:2]
        if key=="translate":
            center+=np.r_[v,-v]*span
        else:
            span*=v
        value=np.clip(np.r_[center-span/2,center+span/2],0,1000)
    elif key=="yaw":
        from geometry import camera, cook_rotation

        cm=camera(frame)[2][:3,:3]
        changed=cm @ Rotation.from_euler("z",v,degrees=True).as_matrix() @ cm.T @ cook_rotation(value)
        value[6:]=Rotation.from_matrix(changed).as_euler("xyz")/np.pi
    else:
        value[3:6]*=v
    return {**reply,name:{**reply[name],"value":value.tolist()}}


def convert(job):
    import lean
    import param_calibration as cfg
    from extent_core import describe_pool

    r, reply = job
    frame=r["frame"]
    data={}
    if reply is None:
        return dict(uid=r["uid"],result={a:([None],None,0.) for a in ARMS})
    raw=np.load(frame["points"],allow_pickle=False) if frame["points"].endswith(".npy") else np.fromfile(frame["points"],"<f4").reshape(-1,4)
    raw=raw[np.isfinite(raw[:,:3]).all(1)]
    base_support=cfg.support
    terrain=lean.g.regions.terrain
    with TemporaryDirectory(prefix="lean-stress-") as folder:
        for arm,(kind,key,v) in ARMS.items():
            f, rep=frame, reply
            with ExitStack() as ctx:
                if kind=="binding":
                    if key in ("filter","minimum"):
                        minimum,ground=cfg.GRID[base.KEY]
                        params=(int(v),ground) if key=="minimum" else (minimum,float(v))
                        ctx.enter_context(patch.dict(cfg.GRID,{base.KEY:params}))
                    else:
                        def support(frame,spec,size,window,span,**kwargs):
                            width=v/.8 if key=="width" else span*v/.8 if key=="scale" else span
                            out=base_support(frame,spec,size,window,width,**kwargs)
                            return islice(out,int(v)) if key=="regions" else out
                        ctx.enter_context(patch.object(cfg,"support",support))
                elif kind=="hypothesis":
                    ctx.enter_context(patch.object(lean,"hypotheses",hypotheses_for(key,v)))
                elif kind=="cloud" and len(raw):
                    path=Path(folder)/f"{arm}.npy"
                    random=np.random.default_rng(int(frame["seed"]))
                    np.save(path,alter_cloud(raw,key,v,random))
                    f=dict(frame,points=str(path))
                elif kind=="prior":
                    rep=alter_reply(frame,reply,key,v)
                elif kind=="calibration" and key=="ground":
                    def shifted(points):
                        return terrain(points) + np.r_[0.,0.,v]
                    ctx.enter_context(patch.object(lean.g.regions,"terrain",shifted))
                elif kind=="calibration":
                    c=read(Path(frame["calibration"]))
                    ext=np.array(c["image_extrinsic"],float)
                    intr=np.array(c["image_intrinsic"],float)
                    if key=="rotation":
                        ext[:3,:3]=Rotation.from_euler("y",v,degrees=True).as_matrix() @ ext[:3,:3]
                    elif key=="translation":
                        ext[0,3]+=v
                    else:
                        intr[[0,1],[0,1]]*=1+v
                    path=Path(folder)/f"{arm}.json"
                    write(path,dict(c,image_extrinsic=ext.tolist(),image_intrinsic=intr.tolist()))
                    f=dict(frame,calibration=str(path))
                start=perf_counter()
                boxes,case,_,_=cfg.pool(f,rep,base.KEY)
                elapsed=perf_counter()-start
            nodes,edges=describe_pool(case,boxes,False) if len(boxes)>1 else (None,None)
            data[arm]=(boxes,(nodes,edges) if nodes is not None else None,elapsed)
    return dict(uid=r["uid"],result=data)


def predict(workers):
    from qwen_cache import get_replies,input_key

    base.configure_features(False)
    sys.addaudithook(base.blind)
    from extent_core import ExtentRanker

    f,_=base.learned_checkpoints(base.lock())["equivalent_attention"]["union"]
    cache,_=get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    cap=base.CAP
    root=RUN/"stress"
    root.mkdir(exist_ok=True,parents=True)
    torch.set_float32_matmul_precision("high")
    net=ExtentRanker().eval().cuda()
    net.load_state_dict(load_file(f))
    with ProcessPoolExecutor(workers) as executor, torch.inference_mode():
        for p in PLATFORMS:
            roster=read(base.TABLE/"inputs"/f"{p}-val.json")
            rows=sorted(roster,key=lambda r:hashlib.sha256(("lean-robustness-panel|"+r["uid"]).encode()).digest())[:SIZE]
            old={r["uid"]:r for r in read(base.RUN/"predictions"/f"{p}.json")}
            out=[]
            jobs=((r,None if r["missing"] else cache[input_key(r["frame"])]) for r in rows)
            for item in executor.map(convert,jobs,chunksize=1):
                n=len(ARMS)
                x=np.zeros((n,cap,14),np.float32)
                e=np.zeros((n,cap,cap,8),np.float32)
                valid=np.zeros((n,cap),bool)
                options, times={},{}
                for i,(arm,(boxes,vals,sec)) in enumerate(item["result"].items()):
                    count=len(boxes)
                    valid[i,:count]=True
                    if vals is not None:
                        x[i,:count],e[i,:count,:count]=vals
                    options[arm]=boxes
                    times[arm]=sec
                ts=tuple(torch.as_tensor(v,device="cuda") for v in (x,e,valid))
                pick=net(*ts).masked_fill(~ts[2],-torch.inf).argmax(1).tolist()
                assert options["full"]==old[item["uid"]]["pool"]["equivalent"]
                assert pick[0]==old[item["uid"]]["selected"]["equivalent_attention"]["union"]
                out.append(dict(uid=item["uid"],suffix=old[item["uid"]]["suffix"],pool=options,pick=dict(zip(ARMS,pick)),seconds=times))
            target=root/f"{p}.json"
            write(target,out)
            write(target.with_suffix(".seal.json"),dict(payload=digest(target),labels_read=False,
                    code=digest(Path(__file__)),checkpoint=digest(f),n=len(out)))
            print("Sealed controlled geometry panel",p,len(out),len(ARMS),flush=True)


def score():
    from metrics import ious
    from run import init_worker
    import run
    from score_table import summary

    base.configure_features(False)
    init_worker()
    root=RUN/"stress"
    sources={p:root/f"{p}.json" for p in PLATFORMS}
    for p,f in sources.items():
        r=read(f.with_suffix(".seal.json"))
        assert r["payload"]==digest(f) and not r["labels_read"] and r["code"]==digest(Path(__file__))
    cards={}
    for p,f in sources.items():
        truth={r["uid"]:r["box"] for r in read(base.TABLE/"labels-offline"/f"{p}-val.json")}
        rows=read(f)
        panel={a:[] for a in ARMS}
        for r in rows:
            unique={}
            keys={a:[unique.setdefault(None if b is None else tuple(b),len(unique)) for b in v] for a,v in r["pool"].items()}
            scored=ious(truth[r["uid"]],{i:b for b,i in unique.items()},p,r["suffix"],run.EVALUATOR)
            for a,v in keys.items():
                panel[a].append([scored["official"][v[r["pick"][a]]],max(scored["official"][i] for i in v),len(v),1000*r["seconds"][a]])
        cards[p]=panel
    cards["pooled"]={a:[r for v in cards.values() for r in v[a]] for a in ARMS}
    result={p:{a:dict(selected=summary(np.array(v)[:,0]),oracle=summary(np.array(v)[:,1]),
                     mean_candidates=float(np.mean(np.array(v)[:,2])),geometry_ms_median=float(np.median(np.array(v)[:,3])))
               for a,v in card.items()} for p,card in cards.items()}
    write(RUN/"stress.json",dict(results=result,codes={a:[kind,k,v if v!=-np.inf else "all"] for a,(kind,k,v) in ARMS.items()},
              protocol="fixed hash-selected 96 Val queries/platform, frozen Union verifier, original Qwen replies"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("predict","score"))
    cli.add_argument("--workers",type=int,default=12)
    args=cli.parse_args()
    predict(args.workers) if args.phase=="predict" else score()
