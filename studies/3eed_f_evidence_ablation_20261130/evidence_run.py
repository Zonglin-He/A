"""Build paired evidence banks, fit Union heads, and score sealed target predictions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from evidence_pool import CONFIG, NEW, Evidence, matched
from screen import PLATFORMS,TABLE,blind,configure_features,digest,read,write

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = TABLE.parent/"3eed-f-evidence-ablation-20261130"
FROZEN = TABLE.parent/"3eed-lean-depth-fallback-20261130"
archive = matched.archive
FIELDS = ("nodes","edges","valid","labels")


def lock():
    method = read(REPO/"QWEN_FINAL_METHOD.json")
    lockfile = REPO/method["method_lock"]["file"]
    release_file = FROZEN/"release-seal.json"
    release = read(release_file)
    assert digest(lockfile)==method["method_lock"]["sha256"]
    frozen_lock = read(lockfile)
    assert digest(release_file)==frozen_lock["prediction_release_sha256"]
    assert digest(FROZEN/"results.json")==release["results"]
    assert digest(FROZEN/"models/union/model.safetensors")==frozen_lock["checkpoint"]["sha256"]
    inventory = read(TABLE/"inventory.json")
    extra = ["studies/3eed_pose_consistent_visible_surface_grounding_20261121/surface_grounding.py",
             "studies/3eed_qwen_four_scale_recording_confirmation_20261121/predict.py",
             "studies/3eed_qwen_four_scale_region_grounding_20261121/region_depth.py",
             "studies/3eed_tree_direct_table2_20261129/fit.py"]
    value = dict(frozen=digest(release_file),method=digest(REPO/"QWEN_FINAL_METHOD.json"),
                 qwen=digest(TABLE/"qwen/plan.json"),inputs=inventory["inputs"],
                 codes={str(p.relative_to(REPO)):digest(p) for p in [*map(lambda n:HERE/n,("evidence_run.py","evidence_pool.py","PROTOCOL.json")), *[REPO/n for n in extra]]})
    RUN.mkdir(exist_ok=True,parents=True)
    path=RUN/"lock.json"
    if path.is_file():
        assert value==read(path)
    else:
        write(path,value)
    return value


def encode(boxes, case, truth=None):
    from extent_core import describe_pool

    nodes, edges, valid = archive.empty()
    n = len(boxes)
    assert 1 <= n <= len(valid)
    valid[:n] = True
    if n>1:
        nodes[:n],edges[:n,:n]=describe_pool(case,boxes,False)
    if truth is None:
        return nodes,edges,valid
    from geometry_models import exact_iou

    labels=np.zeros(len(valid),np.float32)
    if boxes[0] is not None:
        pred=torch.as_tensor(np.asarray(boxes),dtype=torch.float64)
        labels[:n]=exact_iou(pred,truth[None].expand_as(pred)).numpy()
    return nodes,edges,valid,labels


def generate(evidence, replies, names, *, audit=False, truth=None):
    out={}
    for name in names:
        boxes,case,route,counters,counts = evidence.pool(replies,name,audit=audit and name in ("A","D"))
        payload=dict(boxes=boxes,route=route,counters=counters,evidence=counts)
        out[name]=(payload,encode(boxes,case,truth))
    return out


def train_worker(job):
    from features import train_case
    from cray_simple import geometry as g

    _,_,label=job
    truth=torch.as_tensor(label[:7],dtype=torch.float64)
    terrain=g.regions.terrain
    views=[]
    def collect(frame,replies,shift=0.):
        def shifted(points):
            ground=np.asarray(terrain(points)).copy()
            ground[2]+=shift
            return ground
        with patch.object(g.regions,"terrain",shifted if shift else terrain):
            views.append(generate(Evidence(frame),replies,NEW,truth=truth))
        return [None],"unused",archive.empty()

    # Reuse all five archived sensor/box perturbations and their recording metadata.
    with patch("features.candidate_view",collect):
        metadata=train_case(job)
    return {name:[(dict(info,route=v[name][0]["route"]),v[name][1])
                  for (info,_),v in zip(metadata,views,strict=True)] for name in NEW}


def val_worker(job):
    row,replies=job
    results=generate(Evidence(row["frame"]),replies,CONFIG,audit=True)
    return {arm:[value] for arm,value in results.items()}


def banks(split,workers):
    lock()
    archive.RUN=RUN
    archive.ARMS=NEW if split=="train" else tuple(CONFIG)
    archive.lock=lock
    archive.initialize=matched.lean_base.prev.width.parent.initialize_bank
    archive.source_worker=train_worker
    archive.val_worker=val_worker
    if split=="val":
        sys.addaudithook(blind)
    archive.build(tuple(f"{p}-{split}" for p in PLATFORMS),workers)


def stream(p,split,arm):
    archive.RUN=RUN
    for meta,arrays in archive.batches(f"{p}-{split}"):
        yield meta,tuple(arrays[f"{arm}_{key}"] for key in (FIELDS if split=="train" else FIELDS[:3]))


def model_pin(a):
    return dict(arm=a,lock=digest(RUN/"lock.json"),tau=.025,
                inputs={p:digest(RUN/"banks"/f"{p}-train"/"seal.json") for p in PLATFORMS})


def receipts():
    output={}
    for a in NEW:
        stamp=RUN/"models"/a/"seal.json"
        proof=read(stamp)
        assert proof["pins"]==model_pin(a) and proof["steps"]==1536
        assert proof["checkpoint"]==digest(stamp.with_name("model.safetensors"))
        assert proof["presentations"]==dict.fromkeys(PLATFORMS,49152)
        output[a]=digest(stamp)
    return output


def fit(parent):
    lock()
    configure_features(False)
    from train_lean import archived_protocol

    trainer=parent.trainer
    trainer.install_source_guard(RUN,FROZEN,TABLE)
    with patch.object(trainer,"protocol",lambda:dict(archived_protocol(),utility_temperature=.025)):
        for a in NEW:
            banks={p:((m["arms"][a],arr) for m,arr in stream(p,"train",a)) for p in PLATFORMS}
            data={p:trainer.load_arrays(banks[p],p) for p in PLATFORMS}
            trainer.fit(RUN/"models"/a,data,model_pin(a),parent.harness.soft_ce)
    receipts()


def load_f(p):
    path=FROZEN/"predictions"/f"{p}.json"
    stamp=path.with_suffix(".seal.json")
    assert read(FROZEN/"release-seal.json")["predictions"][p]==digest(stamp)
    s=read(stamp)
    assert s["payload"]==digest(path) and not s["labels_read"]
    return read(path)


def predict(parent):
    lock()
    model_seals=receipts()
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    models={}
    torch.set_float32_matmul_precision("high")
    for a in NEW:
        network=ExtentRanker().eval().cuda()
        network.load_state_dict(load_file(RUN/"models"/a/"model.safetensors"))
        models[a]=network
    out=RUN/"predictions"
    out.mkdir(exist_ok=True)
    for p in PLATFORMS:
        f=iter(load_f(p))
        rows=[]
        archive.RUN=RUN
        for meta,arrays in archive.batches(f"{p}-val"):
            ranks={a:parent.harness.choose(net,tuple(torch.as_tensor(arrays[f"{a}_{k}"],device="cuda") for k in FIELDS[:3]),"argmax")
                   for a,net in models.items()}
            for i,uid in enumerate(meta["uids"]):
                frozen=next(f)
                cases={a:meta["arms"][a][i] for a in CONFIG}
                assert uid==frozen["uid"] and cases["A"]["boxes"]==frozen["pool"]["F"]
                assert cases["A"]["route"]==frozen["routes"]["F"]
                selected={a:(frozen["selected"]["F"]["union"] if a=="A" else int(ranks[a][i])) for a in CONFIG}
                assert all(0<=selected[a]<len(v["boxes"]) for a,v in cases.items())
                rows.append(dict(uid=uid,suffix=frozen["suffix"],cases=cases,selected=selected))
        assert next(f,None) is None
        path=out/f"{p}.json"
        write(path,rows)
        write(path.with_suffix(".seal.json"),dict(n=len(rows),payload=digest(path),labels_read=False,
              models=model_seals,lock=digest(RUN/"lock.json"),bank=digest(RUN/"banks"/f"{p}-val"/"seal.json")))
        print("Sealed all evidence variants",p,len(rows),flush=True)


def eval_row(job):
    from metrics import ious
    from run import EVALUATOR

    p,r,y=job
    unique={}
    mapping={a:[unique.setdefault(None if b is None else tuple(b),len(unique)) for b in v["boxes"]]
             for a,v in r["cases"].items()}
    all_ious=ious(y,{j:b for b,j in unique.items()},p,r["suffix"],EVALUATOR)
    return {kind:{a:(val[m[r["selected"][a]]],max(val[k] for k in m)) for a,m in mapping.items()}
            for kind,val in all_ious.items()}


def group_summary(arrays):
    from score_table import summary

    parts={p:summary(v) for p,v in arrays.items()}
    return dict(platform=parts,pooled=summary(np.concatenate(list(arrays.values()))),
                macro={k:float(np.mean([r[k] for r in parts.values()])) for k in ("acc25","acc50","miou")})


def paired(values,groups):
    out={a:{} for a in NEW}
    per_platform={}
    for i,p in enumerate(PLATFORMS):
        names,labels=np.unique(groups[p],return_inverse=True)
        draws=np.random.default_rng(20261130+i).integers(len(names),size=(10000,len(names)))
        per_platform[p]=(labels,draws,np.bincount(labels)[draws].sum(1))
    for a in NEW:
        for k in ("acc25","acc50","miou"):
            def transform(v):
                return (v>.25).astype(float) if k=="acc25" else (v>.50).astype(float) if k=="acc50" else v
            totals=[]
            for p,(cluster,draws,den) in per_platform.items():
                diff=transform(values[a][p])-transform(values["A"][p])
                totals.append((np.bincount(cluster,weights=diff)[draws].sum(1),den))
            num,den=zip(*totals,strict=True)
            out[a][k]=list(map(float,np.quantile(100*sum(num)/sum(den),[.025,.975])))
    return out


def score(parent):
    lock()
    proof=receipts()
    configure_features(False)
    inv=read(TABLE/"inventory.json")
    sealed,results,groups,census={},{},{},{}
    for p in PLATFORMS:
        path=RUN/"predictions"/f"{p}.json"
        stamp=path.with_suffix(".seal.json")
        r=read(stamp)
        assert r["n"]==inv["platforms"][p]["val"]["official_queries"] and not r["labels_read"]
        assert r["payload"]==digest(path) and r["models"]==proof and r["lock"]==digest(RUN/"lock.json")
        assert r["bank"]==digest(RUN/"banks"/f"{p}-val"/"seal.json")
        sealed[p]=digest(stamp)
    with ProcessPoolExecutor(8,initializer=parent.harness.init_worker) as pool:
        for p in PLATFORMS:
            part=f"{p}-val"
            plan=TABLE/"inputs"/f"{part}.json"
            label=TABLE/"labels-offline"/f"{part}.json"
            assert digest(plan)==inv["inputs"][part] and digest(label)==inv["labels"][part]
            rows=read(RUN/"predictions"/f"{p}.json")
            inputs=read(plan)
            truth={r["uid"]:r["box"] for r in read(label)}
            assert [r["uid"] for r in rows]==[r["uid"] for r in inputs] and len(rows)==len(truth)
            groups[p]=[r["recording"] for r in inputs]
            values=list(pool.map(eval_row,((p,r,truth[r["uid"]]) for r in rows),chunksize=16))
            results[p]=values
            write(RUN/"predictions"/f"{p}.scores.json",[dict(uid=r["uid"],scores=v) for r,v in zip(rows,values,strict=True)])
            census[p]={}
            for a in CONFIG:
                cases=[r["cases"][a] for r in rows]
                evidence=Counter(); counters=Counter()
                for r in cases:
                    evidence.update(r["evidence"])
                    counters.update(r["counters"])
                census[p][a]=dict(evidence=dict(evidence),geometry=dict(counters),observed=sum(bool(r["evidence"]) for r in cases),
                    routes=dict(Counter(r["route"] for r in cases)),candidate_mean=float(np.mean([sum(b is not None for b in r["boxes"]) for r in cases])))
            print("Scored evidence variants",p,len(values),flush=True)
    metrics={}
    for kind in ("official","oriented"):
        metrics[kind]={}
        for a in CONFIG:
            metrics[kind][a]={key:group_summary({p:np.array([r[kind][a][i] for r in rows]) for p,rows in results.items()})
                              for i,key in enumerate(("prediction","oracle"))}
        frozen=read(FROZEN/"results.json")["metrics"][kind]["F"]
        assert metrics[kind]["A"]["prediction"]["pooled"]==frozen["settings"]["union"]["pooled"]
        assert metrics[kind]["A"]["oracle"]["pooled"]==frozen["oracle"]["pooled"]
    raw={a:{p:np.array([r["official"][a][0] for r in rows]) for p,rows in results.items()} for a in CONFIG}
    output=RUN/"results.json"
    write(output,dict(metrics=metrics,census=census,paired95_pp=paired(raw,groups),models=proof,predictions=sealed))
    write(RUN/"release-seal.json",dict(results=digest(output),lock=digest(RUN/"lock.json"),predictions=sealed))


def timing():
    import hashlib
    from qwen_cache import get_replies,input_key

    lock()
    sys.addaudithook(blind)
    matched.lean_base.prev.width.parent.initialize_bank(False)
    cohort={}
    cache,_=get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    for p in PLATFORMS:
        rows=[r for r in read(TABLE/"inputs"/f"{p}-val.json") if not r["missing"]]
        cohort[p]=sorted(rows,key=lambda r:hashlib.sha256(("evidence-timing:"+r["uid"]).encode()).digest())[:48]
    timings={}
    from candidate_entry import pool as live_f

    for p,rows in cohort.items():
        timings[p]={a:[] for a in (*CONFIG,"frozen_live")}
        for i,row in enumerate(rows):
            frame=row["frame"]; reply=cache[input_key(frame)]
            live_f(frame,reply,depth_fallback=True)  # Warm file cache for all policies equally.
            order=(*CONFIG,"frozen_live"); shift=i%len(order)
            for a in order[shift:]+order[:shift]:
                start=perf_counter()
                if a=="frozen_live":
                    boxes,case,_,_=live_f(frame,reply,depth_fallback=True)
                else:
                    boxes,case,_,_,_=Evidence(frame).pool(reply,a)
                encode(boxes,case)
                timings[p][a].append(1000*(perf_counter()-start))
    result={p:{a:dict(n=len(t),median_ms=float(np.median(t)),mean_ms=float(np.mean(t)),p90_ms=float(np.quantile(t,.9)))
               for a,t in values.items()} for p,values in timings.items()}
    write(RUN/"timing.json",dict(geometry_and_features=result,lock=digest(RUN/"lock.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train-banks","val-banks","fit","predict","score","timing"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.phase.endswith("-banks"):
        banks(args.phase.split("-")[0],args.workers)
    elif args.phase=="timing":
        timing()
    else:
        import fallback_study as parent
        {"fit":fit,"predict":predict,"score":score}[args.phase](parent)
