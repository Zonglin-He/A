"""Run controlled frontend variants and paired source-matched verification."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from panel import HERE,OUT,PLATFORMS,TABLE,digest,fixed,read,write
import evidence_run as common
from patch_geometry import PatchEvidence, grid_for, visual_manifest

ARMS=("F0","F1","F2","F3","F4","F5","F6")
MODELS=tuple(a for a in ARMS if a!="F3")
POOLS=("F0","F1","F2","F4","F5")
FIELDS=("nodes","edges","valid","labels")
GRID={}
FROZEN_COMMON=TABLE.parent/"3eed-f-evidence-ablation-20261130"


def lock():
    panel,_=fixed()
    image_sets=[{r["frame"]["rgb_sha"] for splits in panel.values() for r in splits[role]}
                for role in ("train","calibration","val")]
    assert all(not a&b for i,a in enumerate(image_sets) for b in image_sets[i+1:])
    seal=OUT/"vision/seal.json"
    vision=read(seal)
    assert vision["pins"]["panel"]==digest(OUT/"panel-seal.json")
    path=OUT/"lock.json"
    value=dict(panel=digest(OUT/"panel-seal.json"),vision=digest(seal),
               prior=digest(FROZEN_COMMON/"release-seal.json"),
               codes={n:digest(HERE/n) for n in ("PROTOCOL.json","panel.py","read_vision.py","patch_geometry.py","visual_tree.py","patch_study.py","patch_fit.py")})
    assert vision["pins"]["code"]==value["codes"]["read_vision.py"]
    if path.exists():assert read(path)==value
    else:write(path,value)
    return value


def init(source,grids):
    global GRID
    GRID=grids
    common.matched.archive.RUN=OUT
    common.matched.lean_base.prev.width.parent.initialize_bank(source)


def views(frame,reply,*,training=False,truth=None,shift=0.):
    grid=grid_for(frame["rgb_sha"],GRID[frame["rgb_sha"]])
    geom=PatchEvidence(frame,grid,semantic_ground=False)
    sem=PatchEvidence(frame,grid,semantic_ground=True,shift=shift)
    outputs={}
    for arm in POOLS:
        evidence=geom if arm in ("F0","F1","F2") else sem
        boxes,details,route,count,_=evidence.generate(reply,arm)
        tensors=common.encode(boxes,details,truth)
        row=dict(boxes=boxes,route=route,counters=count,ground=bool(evidence.ground_used))
        if not training:
            row["support"]=[a.tolist() for a in evidence.project_regions()]
        outputs[arm]=(row,tensors)
        if arm=="F2" and not training:
            patch_report={}
            if evidence.raw:
                uv=evidence.raw["uv"]
                ids=grid.indices(uv)
                nn=np.bincount(ids,minlength=grid.w*grid.h)
                assert nn.sum()==len(uv)
                raw_grid=reply["2d"].get("visual_grid")
                patch_report=dict(returns=len(uv),occupied=int((nn>0).sum()),multi=int((nn>1).sum()),
                                  points_in_multi=int(nn[nn>1].sum()),grid_checked=raw_grid is not None,
                                  grid_matches=raw_grid==[1,grid.h,grid.w])
            row["alignment"]=patch_report
        if arm=="F5":
            extra=grid.descriptors(details,boxes)
            outputs["F6"]=(row,(np.concatenate((tensors[0],extra),axis=-1),*tensors[1:]))
    return outputs


def one_source(job):
    from cray_simple import geometry as g
    from features import train_case

    r,replies,label=job
    target=torch.as_tensor(label[:7],dtype=torch.float64)
    terrain=g.regions.terrain
    captured=[]
    def compute(f,reply,shift=0.):
        def shifted(pts):
            plane=np.asarray(terrain(pts)).copy()
            plane[2]+=shift
            return plane
        with patch.object(g.regions,"terrain",shifted if shift else terrain):
            captured.append(views(f,reply,training=True,truth=target,shift=shift))
        return [None],"unused",common.archive.empty()
    with patch("features.candidate_view",compute):
        meta=train_case(job)
    out={a:[] for a in MODELS}
    for (d,_),v in zip(meta,captured,strict=True):
        for a,(row,arrays) in v.items():
            out[a].append((dict(d,route=row["route"]),arrays))
    return out


def one_val(job):
    r,reply=job
    return views(r["frame"],reply)


def banks(split,workers):
    lock()
    roster,_=fixed()
    if split=="val":sys.addaudithook(common.blind)
    from qwen_cache import get_replies,input_key

    parts=tuple(f"{p}-{split}" for p in PLATFORMS)
    cache,_=get_replies(parts)
    grid=visual_manifest()
    folder=OUT/"banks"
    folder.mkdir(exist_ok=True)
    inventory=read(TABLE/"inventory.json")
    for p in PLATFORMS:
        prefix=folder/f"{p}-{split}"
        seal=prefix.with_suffix(".seal.json")
        if seal.exists():
            load_bank(p,split)
            continue
        if split=="train":
            rows=roster[p]["train"]+roster[p]["calibration"]
            labels=TABLE/"labels-offline"/f"{p}-train.json"
            assert digest(labels)==inventory["labels"][f"{p}-train"]
            gt={r["uid"]:r["box"] for r in read(labels)}
            jobs=[(r,cache[input_key(r["frame"])],gt[r["uid"]]) for r in rows]
        else:
            rows=roster[p]["val"]
            jobs=[(r,cache[input_key(r["frame"])]) for r in rows]
        with ProcessPoolExecutor(workers,initializer=init,initargs=(split=="train",grid)) as pool:
            material=list(pool.map(one_source if split=="train" else one_val,jobs,chunksize=2))
        arrays,metas={},{}
        for a in MODELS:
            cases=(item for grouped in material for item in grouped[a]) if split=="train" else (g[a] for g in material)
            metadata,data=zip(*cases,strict=True)
            metas[a]=metadata
            arrays.update({a+"_"+k:np.stack(v) for k,v in zip(FIELDS,zip(*data,strict=True))})
        with prefix.with_suffix(".tmp").open("wb") as file:
            np.savez(file,**arrays)
        prefix.with_suffix(".tmp").replace(prefix.with_suffix(".npz"))
        metadata=prefix.with_suffix(".json.gz")
        tmp=metadata.with_suffix(".tmp")
        with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=4) as file:
            json.dump(dict(uids=[r["uid"] for r in rows],arms=metas),file,separators=(",",":"),allow_nan=False)
        tmp.replace(metadata)
        write(seal,dict(lock=digest(OUT/"lock.json"),data=digest(prefix.with_suffix(".npz")),meta=digest(metadata),
                        n=len(rows),target_labels_read=False,source_labels=split=="train"))
        print("Sealed",p,split,len(rows),flush=True)


def load_bank(p,split):
    prefix=OUT/"banks"/f"{p}-{split}"
    seal=read(prefix.with_suffix(".seal.json"))
    x,m=prefix.with_suffix(".npz"),prefix.with_suffix(".json.gz")
    assert seal["lock"]==digest(OUT/"lock.json") and not seal["target_labels_read"]
    assert seal["data"]==digest(x) and seal["meta"]==digest(m) and seal["source_labels"]==(split=="train")
    with gzip.open(m,"rt",encoding="utf-8") as stream:
        values=json.load(stream)
    assert len(values["uids"])==seal["n"]
    with np.load(x,allow_pickle=False) as arr:
        return values,dict(arr)


def model_pin(a):
    return dict(arm=a,lock=digest(OUT/"lock.json"),temperature=.025,
                banks={p:digest(OUT/"banks"/f"{p}-train.seal.json") for p in PLATFORMS})


def weights_receipt():
    output={}
    for a in MODELS:
        f=OUT/"models"/a/"seal.json"
        s=read(f)
        assert s["pins"]==model_pin(a) and s["steps"]==1536 and s["presentations"]==dict.fromkeys(PLATFORMS,49152)
        assert s["checkpoint"]==digest(f.with_name("model.safetensors"))
        output[a]=digest(f)
    return output


def extension():
    from extent_core import ExtentRanker, WIDTH
    from torch import nn

    class VisualRanker(ExtentRanker):
        def __init__(self):
            super().__init__()
            self.appearance=nn.Linear(3,WIDTH,bias=False)
            nn.init.zeros_(self.appearance.weight)

        def forward(self,nodes,edges,valid):
            inputs=self.embedding(nodes[...,:14])+self.appearance(nodes[...,14:])
            hidden=self.layers[0](inputs,edges,valid)
            return self.rank(self.final(hidden)).squeeze(-1)
    return VisualRanker


def train(prior):
    lock()
    trainer=prior.trainer
    trainer.install_source_guard(OUT,TABLE)
    common.configure_features(False)
    from train_lean import archived_protocol
    import extent_core
    import patch_fit

    patch_fit.verify()
    all_data={p:load_bank(p,"train") for p in PLATFORMS}
    extended=extension()
    with patch.object(trainer,"protocol",lambda:dict(archived_protocol(),utility_temperature=.025)):
        for a in MODELS:
            data={}
            for p,(meta,arr) in all_data.items():
                identities=meta["arms"][a]
                train=[i for i,r in enumerate(identities) if r["role"]=="train"]
                cal=[i for i,r in enumerate(identities) if r["role"]=="calibration" and r["mode"]>0]
                assert len(train)==960 and len(cal)==256
                assert not {identities[i]["recording"] for i in train}&{identities[i]["recording"] for i in cal}
                arrays=tuple(torch.as_tensor(arr[a+"_"+k],device="cuda") for k in FIELDS)
                data[p]=arrays,np.array(train),np.array(cal),dict(fit_views=len(train),calibration_views=len(cal),source_views=len(identities))
            if a=="F6":
                with patch.object(extent_core,"ExtentRanker",extended):
                    patch_fit.fit(OUT/"models"/a,data,model_pin(a),prior.harness.soft_ce)
            else:
                trainer.fit(OUT/"models"/a,data,model_pin(a),prior.harness.soft_ce)
    weights_receipt()


def predict(prior):
    lock()
    source=weights_receipt()
    sys.addaudithook(common.blind)
    common.configure_features(False)
    from extent_core import ExtentRanker

    torch.set_float32_matmul_precision("high")
    archived=ExtentRanker().eval().cuda()
    archived.load_state_dict(load_file(prior.checkpoint_path("union")))
    nets={a:(extension()() if a=="F6" else ExtentRanker()).eval().cuda() for a in MODELS}
    for a,m in nets.items():m.load_state_dict(load_file(OUT/"models"/a/"model.safetensors"))
    dest=OUT/"predictions"
    dest.mkdir(exist_ok=True)
    for p in PLATFORMS:
        meta,arr=load_bank(p,"val")
        cur=FROZEN_COMMON/"predictions"/f"{p}.json"
        stamp=cur.with_suffix(".seal.json")
        assert read(FROZEN_COMMON/"release-seal.json")["predictions"][p]==digest(stamp)
        assert digest(cur)==read(stamp)["payload"]
        original={r["uid"]:r for r in read(cur)}
        outputs={}
        for a,m in nets.items():
            nodes,edges,valid=(torch.as_tensor(arr[a+"_"+k],device="cuda") for k in FIELDS[:3])
            outputs[a]=dict(frozen=prior.harness.choose(archived,(nodes[...,:14].contiguous(),edges,valid),"argmax"),
                           matched=prior.harness.choose(m,(nodes,edges,valid),"argmax"))
        rows=[]
        for i,uid in enumerate(meta["uids"]):
            arms={a:meta["arms"][a][i] for a in POOLS}
            assert arms["F0"]["boxes"]==original[uid]["cases"]["A"]["boxes"]
            assert arms["F1"]["boxes"]==original[uid]["cases"]["full"]["boxes"]
            chosen={a:{k:int(v[i]) for k,v in c.items()} for a,c in outputs.items()}
            assert chosen["F0"]["frozen"]==original[uid]["selected"]["A"]
            assert chosen["F5"]["frozen"]==chosen["F6"]["frozen"]
            rows.append(dict(uid=uid,suffix=original[uid]["suffix"],arms=arms,selected=chosen))
        file=dest/f"{p}.json"
        write(file,rows)
        write(file.with_suffix(".seal.json"),dict(lock=digest(OUT/"lock.json"),models=source,n=len(rows),payload=digest(file),labels_read=False))
        print("Sealed patch predictions",p,len(rows),flush=True)


def eval_row(job):
    from metrics import ious,box_geometry
    from run import EVALUATOR

    p,r,truth=job
    center,half,axis,_=box_geometry(truth[:7])
    output={}; recall={}
    for a,info in r["arms"].items():
        output.update({(a,i):b for i,b in enumerate(info["boxes"])})
        score=[]
        for support in info["support"]:
            xyz=np.asarray(support,float)
            score.append(float((abs((xyz-center)@axis)<=half+1e-8).all(1).mean()))
        recall[a]=max(score,default=0.)
    all_scores=ious(truth,output,p,r["suffix"],EVALUATOR)
    slots={a: "F2" if a=="F3" else "F5" if a=="F6" else a for a in ARMS}
    result={}
    for metric,values in all_scores.items():
        result[metric]={a:dict(oracle=max(values[pool,i] for i in range(len(r["arms"][pool]["boxes"]))),
              **{k:values[pool,j] for k,j in r["selected"]["F2" if a=="F3" else a].items()}) for a,pool in slots.items()}
    result["recall"]={a:recall[pool]>=.5 for a,pool in slots.items()}
    return result


def score(prior):
    lock()
    trained=weights_receipt()
    roster,prior_roster=fixed()
    common.configure_features(False)
    receipts={}; bank={}
    for p in PLATFORMS:
        f=OUT/"predictions"/f"{p}.json"
        seal=f.with_suffix(".seal.json")
        s=read(seal)
        assert s["models"]==trained and s["lock"]==digest(OUT/"lock.json") and not s["labels_read"]
        assert s["payload"]==digest(f) and s["n"]==192
        receipts[p]=digest(seal)
        bank[p]=read(f)
        assert [r["uid"] for r in bank[p]]==[r["uid"] for r in roster[p]["val"]]
    inv=read(TABLE/"inventory.json")
    scores={}
    with ProcessPoolExecutor(8,initializer=prior.harness.init_worker) as pipe:
        for p,rows in bank.items():
            file=TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(file)==inv["labels"][f"{p}-val"]
            labels={r["uid"]:r["box"] for r in read(file)}
            scores[p]=list(pipe.map(eval_row,((p,r,labels[r["uid"]]) for r in rows),chunksize=10))
            write(OUT/"predictions"/f"{p}.scores.json",[dict(uid=r["uid"],**s) for r,s in zip(rows,scores[p],strict=True)])
    dataset={kind:{a:{item:common.group_summary({p:np.array([t[kind][a][item] for t in rows]) for p,rows in scores.items()})
                       for item in ("frozen","matched","oracle")} for a in ARMS} for kind in ("official","oriented")}
    contrast={}
    groups={p:[r["recording"] for r in roster[p]["val"]] for p in PLATFORMS}
    for head in ("frozen","matched"):
        matrix={a:{p:np.asarray([x["official"][a][head] for x in rows]) for p,rows in scores.items()} for a in ARMS}
        contrast[head]={}
        for b,a in [("F0",x) for x in ARMS[1:]]+[("F1","F2"),("F3","F4"),("F4","F5"),("F5","F6")]:
            common.NEW=(a,)
            w={"A":matrix[b],a:matrix[a]}
            contrast[head][f"{a}-{b}"]=common.paired(w,groups)[a]
    recall={a:{p:float(np.mean([r["recall"][a] for r in rows])*100) for p,rows in scores.items()} for a in ARMS}
    audit={}
    for p,rows in bank.items():
        audit[p]=dict(ground_used=sum(r["arms"]["F4"]["ground"] for r in rows),routes={},alignment={})
        counts=Counter()
        for r in rows:counts.update(r["arms"]["F2"].get("alignment",{}))
        audit[p]["alignment"]=counts
        for a in ARMS:
            k="F2" if a=="F3" else "F5" if a=="F6" else a
            audit[p]["routes"][a]=Counter(r["arms"][k]["route"] for r in rows)
    assert all(v["alignment"].get("grid_matches",0)<=v["alignment"].get("grid_checked",0) for v in audit.values())
    vision=read(OUT/"vision/seal.json")
    timing=read(OUT/"timing.json")
    assert timing["lock"]==digest(OUT/"lock.json")
    result=dict(metrics=dataset,paired=contrast,support_recall_proxy=recall,timing=timing,evidence=audit,
                panel=prior_roster,vision={k:vision[k] for k in ("images","statuses","batch_seconds")},model_receipts=trained,prediction_seals=receipts)
    f=OUT/"results.json"
    write(f,result)
    write(OUT/"release-seal.json",dict(result=digest(f),lock=digest(OUT/"lock.json"),predictions=receipts))
    print({a:dataset["official"][a]["matched"]["pooled"] for a in ARMS},flush=True)


def timing():
    from panel import order
    from qwen_cache import get_replies,input_key

    lock()
    sys.addaudithook(common.blind)
    roster,_=fixed()
    init(False,visual_manifest())
    cache,_=get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    output={}
    for p in PLATFORMS:
        totals={a:[] for a in ARMS}
        rows=sorted(roster[p]["val"],key=lambda r:order("latency|"+r["uid"]))[:24]
        for i,r in enumerate(rows):
            frame=r["frame"]; reply=cache[input_key(frame)]
            grid=grid_for(frame["rgb_sha"],GRID[frame["rgb_sha"]])
            PatchEvidence(frame,grid,semantic_ground=False).generate(reply,"F0")  # Warm the raw input files.
            for a in ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]:
                start=perf_counter()
                operation="F2" if a=="F3" else "F5" if a=="F6" else a
                evidence=PatchEvidence(frame,grid,semantic_ground=operation in ("F4","F5"))
                boxes,case,_,_,_=evidence.generate(reply,operation)
                if a=="F3" and evidence.raw:
                    np.bincount(grid.indices(evidence.raw["uv"]),minlength=grid.w*grid.h)
                common.encode(boxes,case)
                if a=="F6":grid.descriptors(case,boxes)
                totals[a].append(1000*(perf_counter()-start))
        output[p]={a:dict(n=len(rows),median_ms=float(np.median(v)),p90_ms=float(np.quantile(v,.90))) for a,v in totals.items()}
    write(OUT/"timing.json",dict(lock=digest(OUT/"lock.json"),serial_geometry_features=output))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train-banks","val-banks","train","predict","score","timing"))
    parser.add_argument("--workers",type=int,default=12)
    opt=parser.parse_args()
    if opt.phase.endswith("-banks"):
        banks(opt.phase.split("-")[0],opt.workers)
    elif opt.phase=="timing":
        timing()
    else:
        import fallback_study as prior
        {"train":train,"predict":predict,"score":score}[opt.phase](prior)
