"""Score frozen predictions, quantify observation ambiguity and audit ranking."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from verifier_trials import RUN, PLATFORMS, PHASES, base, digest, read, write


def summary(values):
    v=np.asarray(values)
    return dict(n=len(v),miou=100*float(v.mean()),acc25=100*float((v>.25).mean()),acc50=100*float((v>.5).mean())) if len(v) else dict(n=0)


def corr(a,b,rank=False):
    a,b=np.asarray(a),np.asarray(b)
    if len(a)<2 or np.ptp(a)<=1.e-12 or np.ptp(b)<=1.e-12:
        return None
    if rank:
        a,b=rankdata(a),rankdata(b)
    return float(np.clip(np.corrcoef(a,b)[0,1],-1,1))


def rank_stats(logits, y):
    order=np.argsort(-np.asarray(logits),kind="stable")
    truth=np.asarray(y)
    ideal=np.sort(truth)[::-1]
    weights=1/np.log2(np.arange(len(order))+2)
    return dict(oracle=float(ideal[0]), selected=float(truth[order[0]]),
                regret=float(ideal[0]-truth[order[0]]), spearman=corr(logits,truth,True),
                ndcg=float(truth[order]@weights/(ideal@weights)) if ideal[0]>0 else None,
                **{f"top{k}":float(truth[order[:k]].max()) for k in (1,2,3,5,10)})


def rays(error,y):
    if len(error)<2 or any(x is None for x in error):
        return None
    e=np.asarray(error)
    y=np.asarray(y)
    pick=np.flatnonzero(e==e.min())
    return dict(regret=float(y.max()-y[pick].mean()), min_error=float(e.min()),
                pearson=corr(e,y), spearman=corr(e,y,True), tied_winners=int(len(pick)))


def aligned_errors(box,gt):
    if box is None:
        return None
    b,g=np.array(box[:7]),np.array(gt[:7])
    for x in (b,g):
        if x[3]<x[4]:
            x[3:5]=x[3:5][::-1]
            x[6]+=np.pi/2
    d=abs(b[:3]-g[:3])
    return dict(center=float(np.linalg.norm(d)),horizontal=float(np.linalg.norm(d[:2])),vertical=float(d[2]),
                dimensions=float(abs(np.log(b[3:6]/g[3:6])).sum()),
                yaw_deg=float(np.rad2deg(abs((b[6]-g[6]+np.pi/2)%np.pi-np.pi/2))))


def group(v,cut):
    return int(np.searchsorted(cut,v,side="right"))


def label_category(r):
    from external_3eed import tokens

    f=Path(r["frame"]["rgb"]).with_name("meta_info.json")
    if not f.is_file():
        return "unknown"
    info=read(f)
    match={o["class"].lower() for o in info.get("ground_info",[]) if tokens(o.get("caption") or "")==tokens(r["frame"]["text"])}
    return next(iter(match)) if len(match)==1 else "unknown"


def evaluate(job):
    from metrics import ious
    from run import EVALUATOR

    p,row,target,ev,prior,phases=job
    assert row["uid"]==ev["uid"]==prior["uid"]
    pool=prior["pool"]
    unique={}

    def box_ids(boxes):
        return [unique.setdefault(tuple(b) if b is not None else None,len(unique)) for b in boxes]

    mapping={arm:box_ids(pool[arm]) for arm in ("equivalent","ordinary","single")}
    hypotheses=[box_ids(f["family"]) for f in ev["families"]]
    output=ious(target,{i:b for b,i in unique.items()},p,prior["suffix"],EVALUATOR)
    choices=prior["selected"]["equivalent_attention"]
    own=pool["equivalent"][choices["union"]]
    severity=max((f["range"] for f in ev["families"] if f["range"] is not None),default=None)
    stats=dict(recording=row["recording"], uid=row["uid"], category=label_category(row),
               range_bin=group(np.linalg.norm(target[:2]),(15,30)),size_bin=group(np.prod(target[3:6]),(1.,10.)),
               severity=group(severity,(.25,.55)) if severity is not None else "no_interval",
               fraction=severity,error=aligned_errors(own,target),family_size=[len(x) for x in hypotheses],
               route=ev["fallback"],timing=ev["timing"], audits={}, metrics={})
    for tag in ("selection","audit"):
        stats["audits"][tag]=[v for f in ev["families"] for v in f[tag]]
    for kind,vals in output.items():
        y={arm:[vals[k] for k in ids] for arm,ids in mapping.items()}
        run_scores={}
        for name,logits in phases.items():
            trial=next(t[name] for t in PHASES.values() if name in t)
            run_scores[name]=rank_stats(logits,y[trial.arm])
        physical=y["equivalent"][ev["physical"]]
        ambiguity=[]
        for f,ids in zip(ev["families"],hypotheses,strict=True):
            if len(ids)<2:
                continue
            v=[vals[k] for k in ids]
            roles={role:float(v[i]) if i is not None else None for role,i in f["role"].items()}
            ambiguity.append(dict(gap=max(v)-min(v), roles=roles))
        stats["metrics"][kind]=dict(trials=run_scores,physical=physical, single=y["single"][0],
                    per_source={s:y["equivalent"][i] for s,i in choices.items()},
                    ambiguity=ambiguity, rays={a:rays(e,y[a]) for a,e in ev["ray"].items()})
    return stats


def distribution(values):
    v=[x for x in values if x is not None and np.isfinite(x)]
    if not v:
        return {"n":0}
    return dict(n=len(v),mean=float(np.mean(v)),p10=float(np.quantile(v,.1)),median=float(np.median(v)),p90=float(np.quantile(v,.9)))


def summarize(rows):
    d={"n":len(rows),"by_kind":{},"audits":{},"routes":dict(Counter(r["route"] for r in rows))}
    d["geometry_ms"]=distribution(1000*r["timing"] for r in rows if r["timing"] is not None)
    d["interval_queries"]=sum(r["fraction"] is not None for r in rows)
    d["multi_equiv_queries"]=sum(max(r["family_size"],default=0)>=2 for r in rows)
    d["three_equiv_queries"]=sum(3 in r["family_size"] for r in rows)
    d["volume_freedom"]=distribution(r["fraction"] for r in rows)
    for a in ("selection","audit"):
        groups=[r["audits"][a] for r in rows if r["audits"][a]]
        values=[v for r in groups for v in r]
        d["audits"][a]=dict(queries=len(groups), queries_pass=sum(all(x[1]+x[2]==0 for x in row) for row in groups),
            comparisons=len(values), comparisons_pass=sum(x[1]+x[2]==0 for x in values), rays=sum(x[0] for x in values),
            hit_switch=sum(x[1] for x in values), depth_changed=sum(x[2] for x in values),
            nonzero_depth_histogram=[sum(x[3][j] for x in values) for j in range(5)])
    d["geometry_error"]={k:distribution(r["error"][k] for r in rows if r["error"] is not None)
                         for k in ("center","horizontal","vertical","dimensions","yaw_deg")}
    for kind in ("official","oriented"):
        sub=d["by_kind"][kind]={}
        y=[r["metrics"][kind] for r in rows]
        sub["single"]=summary([r["single"] for r in y])
        sub["physical"]=summary([r["physical"] for r in y])
        sub["trials"]={}
        for name in sorted({n for r in y for n in r["trials"]}):
            trials=[r["trials"][name] for r in y if name in r["trials"]]
            sub["trials"][name]=dict(scores=summary([t["selected"] for t in trials]),
                                     **{k:distribution(t[k] for t in trials) for k in trials[0] if k!="selected"})
        family=[f for r in y for f in r["ambiguity"]]
        sub["ambiguity"]=dict(family_gap=distribution(f["gap"] for f in family),
                              query_max_gap=distribution(max(f["gap"] for f in r["ambiguity"]) for r in y if r["ambiguity"]),
                              above={str(u):sum(f["gap"]>u for f in family) for u in (.10,.20,.30)})
        complete=[f for f in family if all(x is not None for x in f["roles"].values()) and len(set(f["roles"].values()))>1]
        winners=Counter()
        for f in complete:
            best=max(f["roles"].values())
            tied=[k for k,v in f["roles"].items() if v==best]
            for name in tied:
                winners[name]+=1/len(tied)
        sub["ambiguity"]["representative_wins_excluding_all_iou_ties"]={"n":len(complete),**winners}
        sub["ray_relationship"]={a:{k:distribution(v[k] for r in y if (v:=r["rays"].get(a)) is not None)
                                     for k in ("pearson","spearman","regret")} for a in ("equivalent","ordinary")}
    return d


def validate():
    manifests={}
    evidence=RUN/"evidence"
    published=read(base.RUN/"release-seal.json")
    for p in PLATFORMS:
        old=base.RUN/"predictions"/f"{p}.json"
        assert digest(old.with_suffix(".seal.json"))==published["predictions"][p]
        assert digest(old)==read(old.with_suffix(".seal.json"))["payload"]
        seal=read(evidence/f"{p}.seal.json")
        assert seal["payload"]==digest(evidence/f"{p}.json") and seal["previous"]==digest(old) and not seal["labels_read"]
        phases={}
        for phase in PHASES:
            f=RUN/phase/f"{p}.json"
            stamp=read(f.with_suffix(".seal.json"))
            assert digest(f)==stamp["payload"] and not stamp["labels_read"] and stamp["old"]==digest(old)
            phases[phase]=read(f)
        manifests[p]=(read(old),read(evidence/f"{p}.json"),phases)
    return manifests


def bootstrap(all_):
    answer={}
    for name in (*PHASES["p0"],"physical","single"):
        if name=="full":
            continue
        pairs, rec={},{ }
        for p,rows in all_.items():
            a,b,c=[],[],[]
            for r in rows:
                v=r["metrics"]["official"]
                current=v.get(name) if name in ("physical","single") else v["trials"].get(name,{}).get("selected")
                if current is None:
                    continue
                a.append(current)
                b.append(v["trials"]["full"]["selected"])
                c.append(r["recording"])
            if a:
                pairs[p]=(np.asarray(a),np.asarray(b))
                rec[p]=c
        answer[name]=base.driver.interval(pairs,rec)
    return answer


def main():
    from run import init_worker

    base.configure_features(False)
    manifests=validate()
    inventory=read(base.TABLE/"inventory.json")
    all_={}
    with ProcessPoolExecutor(12,initializer=init_worker) as workers:
        for p,(raw,ev,phases) in manifests.items():
            ip=base.TABLE/"inputs"/f"{p}-val.json"
            lp=base.TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(ip)==inventory["inputs"][f"{p}-val"] and digest(lp)==inventory["labels"][f"{p}-val"]
            inp=read(ip)
            gt={r["uid"]:r["box"] for r in read(lp)}
            jobs=[]
            for i,(r,e,o) in enumerate(zip(inp,ev,raw,strict=True)):
                assert all(h[i]["uid"]==r["uid"] for h in phases.values())
                logits={name:v for h in phases.values() for name,v in h[i]["scores"].items()}
                jobs.append((p,r,gt[r["uid"]],e,o,logits))
            all_[p]=list(workers.map(evaluate,jobs,chunksize=10))
            write(RUN/f"measures-{p}-private.json",all_[p])
            print("Scored evidence and trials",p,len(all_[p]),flush=True)
    pooled=[r for rows in all_.values() for r in rows]
    strat={}
    for key in ("severity","range_bin","category","size_bin"):
        groups=defaultdict(list)
        for r in pooled:
            groups[str(r[key])].append(r)
        strat[key]={k:dict(all=summarize(v)["by_kind"]["official"]["trials"]["full"]["scores"],
                          scale=summary([r["metrics"]["official"]["trials"]["scale"]["selected"] for r in v]),
                          oracle_full=summary([r["metrics"]["official"]["trials"]["full"]["oracle"] for r in v]),
                          oracle_scale=summary([r["metrics"]["official"]["trials"]["scale"]["oracle"] for r in v])) for k,v in groups.items()}
    d={**{p:summarize(rows) for p,rows in all_.items()},"pooled":summarize(pooled),"strata":strat,"paired":bootstrap(all_)}
    write(RUN/"analysis.json",d)


if __name__=="__main__":
    main()
