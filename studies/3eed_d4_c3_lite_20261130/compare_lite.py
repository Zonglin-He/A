"""Evaluate both single-step variants without modifying the frozen registrations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from c3_lite import HERE, MAX_STEP, VARIANTS, base, frozen, legacy, predict_set
from mechanism_inputs import ORACLE, REG, frozen_data, init_worker, one_iou, oracle_rows, truth
from run_templates import metrics, subsets

RUN=base.WORK/"runs/3eed-d4-c3-lite-20261130"
REGISTER=HERE.parents[1]/"QWEN_C3_CANDIDATE.json"
ARMS=("D4",*VARIANTS)
MARGINS=dict(miou=.25,acc50=.50)


def build(job):
    item,reply,previous=job
    out=predict_set(item["frame"],reply,VARIANTS)
    for arm in ("D4","C3"):
        assert out["boxes"][arm]==previous["boxes"][arm],(item["uid"],arm)
    assert out["selected"]["C3"]==previous["selected"].get("C3",{}).get("alpha",0.)
    assert out["attempted"]["Lite-A"]<=1 and out["attempted"]["Lite-B"]<=1
    out.update(uid=item["uid"],suffix=item["frame"]["suffix"])
    return out


def score_row(job):
    p,row,label,previous=job
    result=one_iou((p,row,label))
    assert result["official"]["D4"]==previous["official"]["D4"]
    assert result["oriented"]["D4"]==previous["oriented"]["D4"]
    out={f:v for f,v in row.items() if f!="boxes"}
    return out|result


def summarize(rows):
    active=[r for r in rows if r["tested"]]
    lengths=[r["requested"]["Lite-B"] for r in active]
    return dict(n=len(rows),eligible=len(active),both_lite_identical_request=sum(x==MAX_STEP for x in lengths),
                analytic_inside_budget=sum(0<x<MAX_STEP for x in lengths),
                analytic_degenerate=sum(x==0 for x in lengths),
                analytic_median_alpha=float(np.median(lengths)),
                arms={a:dict(selected=sum(r["selected"][a]>0 for r in rows),
                            attempted=sum(r["attempted"][a] for r in rows),
                            rollbacks=sum(r["rollback"][a] for r in rows),
                            alpha_hist=dict(Counter(str(r["selected"][a]) for r in active)))
                      for a in VARIANTS})


def run(mode,workers):
    if mode=="build":
        sys.addaudithook(base.blind)
    roster,inv,qwen,_=frozen_data()
    registry=base.read(REGISTER)
    assert registry["d4"]["sha256"]==base.digest(REG)
    assert registry["entry"]["sha256"]==base.digest(frozen.HERE/"c3_predict.py")
    assert registry["alignment"]["sha256"]==base.digest(legacy.HERE/"study.py")
    assert registry["image_direction"]["sha256"]==base.digest(frozen.edges.HERE/"study.py")
    old_stamp=legacy.RUN/"predictions.seal.json"
    old=base.read(old_stamp)
    assert not old["labels_read"] and old["plan"]["d4"]==base.digest(REG)
    plan=dict(code={f:base.digest(HERE/f) for f in ("c3_lite.py","compare_lite.py","benchmark_lite.py")},
              baseline=base.digest(old_stamp),registry=base.digest(REGISTER),d4=base.digest(REG),
              trials_fixed=[MAX_STEP],trials_analytic="bounded directional least squares, one attempt",
              margins_pp=MARGINS,margin_rule="lower 95% paired bounds > negative margins, both metrics")
    stamp=RUN/"predictions.seal.json"
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        if mode=="build":
            payloads={}
            for p,items in roster.items():
                f=legacy.RUN/f"{p}.predictions.json"
                assert base.digest(f)==old["payloads"][p]
                origin=base.read(f)
                assert [v["uid"] for v in origin]==[q["uid"] for q in items]
                jobs=((q,qwen[q["uid"]],b) for q,b in zip(items,origin,strict=True))
                data=list(pool.map(build,jobs,chunksize=16))
                out=RUN/f"{p}.predictions.json"
                base.write(out,data)
                payloads[p]=base.digest(out)
                print(p,len(data),"sealed",flush=True)
            base.write(stamp,dict(plan=plan,payloads=payloads,labels_read=False))
            return
        checked=base.read(stamp)
        assert checked["plan"]==plan and not checked["labels_read"]
        paths={p:RUN/f"{p}.predictions.json" for p in roster}
        assert all(base.digest(f)==checked["payloads"][p] for p,f in paths.items())
        rows={}
        for p,items in roster.items():
            gt=truth(inv,p)
            previous,_=oracle_rows(ORACLE,f"{p}.diagnosis.json")
            data=base.read(paths[p])
            assert [v["uid"] for v in data]==[v["uid"] for v in items]
            jobs=((p,r,gt[r["uid"]],previous[r["uid"]]) for r in data)
            rows[p]=list(pool.map(score_row,jobs,chunksize=20))
            base.write(RUN/f"{p}.scores.json",rows[p])
            print(p,len(data),"scored",flush=True)
    scores=metrics(rows,roster,ARMS,(("Lite-A","C3"),("Lite-B","C3"),("Lite-B","Lite-A")))
    paired=scores["official"]["paired"]
    pass_gate={a:all(paired[f"{a}_vs_C3"]["pooled"][m][0]>-margin for m,margin in MARGINS.items())
               for a in ("Lite-A","Lite-B")}
    recommended=next((a for a in ("Lite-A","Lite-B") if pass_gate[a]),"C3 compact")
    result=dict(protocol=plan,predictions=base.digest(stamp),scores=scores,
                statistics={p:summarize(g) for p,g in subsets(rows).items()},
                non_inferiority=pass_gate,recommended= recommended)
    base.write(HERE/"results.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("build","score"))
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    run(args.phase,args.workers)
