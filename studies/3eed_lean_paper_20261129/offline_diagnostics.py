"""Source-calibration volume study plus post-seal Val diagnostics."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

import numpy as np

from analyze import corr,summary
from verifier_trials import RUN,PLATFORMS,base,read,write,digest


def score_geometry(job):
    from metrics import ious, box_geometry
    from run import EVALUATOR

    p,row,gt,record=job
    original=record["pool"]["equivalent"][record["selected"]["equivalent_attention"]["union"]]
    options=dict(original=original)
    if original is not None:
        for name,a,b in (("gt_center",0,3),("gt_dimensions",3,6),("gt_orientation",6,7)):
            x=original.copy()
            # Preserve the physical long-axis convention when transplanting just dimensions or yaw.
            g=gt[:7].copy()
            if (x[3]<x[4])!=(g[3]<g[4]):
                g[3],g[4]=g[4],g[3]
                g[6]+=np.pi/2
            x[a:b]=g[a:b]
            options[name]=x
    else:
        options.update(dict.fromkeys(("gt_center","gt_dimensions","gt_orientation")))
    path=row["frame"]["points"]
    density=None
    if Path(path).exists():
        cloud=np.load(path,allow_pickle=False) if path.endswith(".npy") else np.fromfile(path,"<f4").reshape(-1,4)
        c,half,rotation,_=box_geometry(gt[:7])
        close=cloud[np.max(abs(cloud[:,:3]-c),axis=1)<=np.linalg.norm(half)+1.e-6,:3]
        density=int(np.sum((abs((close-c)@rotation)<=half+1.e-6).all(1)))
    text=row["frame"]["text"].lower()
    if re.search(r"\b(?:not|un)\s*(?:occluded|obscured)",text):
        cue="explicit_clear"
    elif re.search(r"\b(?:occluded|obscured|partially hidden)\b",text):
        cue="explicit_occlusion_cue"
    else:
        cue="unspecified"
    return dict(density=density, cue=cue, iou=ious(gt,options,p,record["suffix"],EVALUATOR))


def source_volume(job):
    from metrics import ious
    from run import EVALUATOR

    p,row,truth,key=job
    case=row["variants"][key]
    boxes=case["boxes"]
    scores=ious(truth,{(name,i):b for name,rez in boxes.items() for i,b in enumerate(rez)},p,row["suffix"],EVALUATOR)["official"]
    oracles={name:max(scores[name,i] for i in range(len(rez))) for name,rez in boxes.items()}
    shapes=case["shapes"]
    ratio=max((b["volume"]/a["volume"] for a,b in zip(shapes["original"],shapes["enclosing"],strict=True)),default=None)
    return ratio,oracles["original"],oracles["enclosing"]


def stats_vol(rows):
    values=[(r,b,a) for r,a,b in rows if r is not None]
    result={"n":len(values),"spearman":corr([r for r,b,a in values],[b-a for r,b,a in values],True)}
    result["groups"]={}
    for name,lo,hi in (("1",0.,1+1.e-8),("1_to_1.5",1+1.e-8,1.5),("1.5_to_2",1.5,2.),("2_plus",2.,np.inf)):
        b,a=([x[i] for x in values if lo<=x[0]<hi] for i in (1,2))
        result["groups"][name]={"before_oracle":summary(a),"after_oracle":summary(b)}
    return result


def main():
    from run import init_worker

    base.configure_features(False)
    sep={}
    all_val,all_source=[],[]
    with ProcessPoolExecutor(12,initializer=init_worker) as pool:
        for p in PLATFORMS:
            opt=base.RUN/"predictions"/f"{p}.json"
            seal=read(opt.with_suffix(".seal.json"))
            assert digest(opt)==seal["payload"] and not seal["labels_read"]
            inp=read(base.TABLE/"inputs"/f"{p}-val.json")
            t={r["uid"]:r["box"] for r in read(base.TABLE/"labels-offline"/f"{p}-val.json")}
            job=((p,r,t[r["uid"]],b) for r,b in zip(inp,read(opt),strict=True) if r["uid"]==b["uid"])
            out=list(pool.map(score_geometry,job,chunksize=12))
            assert len(out)==seal["n"]
            data=base.parent.RUN/f"{p}-pretrain.json"
            assert digest(data)==read(data.with_suffix(".seal.json"))["payload"]
            ts={r["uid"]:r["box"] for r in read(base.TABLE/"labels-offline"/f"{p}-train.json")}
            vol=list(pool.map(source_volume,((p,r,ts[r["uid"]],base.KEY) for r in read(data)),chunksize=10))
            sep[p]=(out,vol)
            all_val.extend(out)
            all_source.extend(vol)
    sep["pooled"]=(all_val,all_source)
    result={}
    for p,(rows,vol) in sep.items():
        cur=result[p]=dict(ground_truth_substitution={},density={},caption_occlusion={},enclosure=stats_vol(vol))
        for kind in ("official","oriented"):
            cur["ground_truth_substitution"][kind]={name:summary([r["iou"][kind][name] for r in rows])
                         for name in ("original","gt_center","gt_dimensions","gt_orientation")}
        bins=defaultdict(list)
        for r in rows:
            label="unavailable" if r["density"] is None else str(int(np.searchsorted((1,6,21,101),r["density"],side="right")))
            bins[label].append(r["iou"]["official"]["original"])
        cur["density"]={k:summary(v) for k,v in bins.items()}
        cur["caption_occlusion"]={k:summary([r["iou"]["official"]["original"] for r in rows if r["cue"]==k])
               for k in ("explicit_clear","explicit_occlusion_cue","unspecified")}
    write(RUN/"offline_diagnostics.json",result)


if __name__=="__main__":
    main()
