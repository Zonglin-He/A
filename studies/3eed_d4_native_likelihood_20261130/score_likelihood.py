"""Evaluate candidate ranking and matched, same-image language swaps after sealing scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from native_cohort import HERE, PARENT, RUN, base, common, read_panel
from run_templates import d3, metrics, one_iou, subsets, targets

THRESHOLD = 1e-6
ARMS = ("D4","physical_original","physical_reference","roi_iou","likelihood",
        "wrong_text","coordinate_only","oracle_same_pool")
CORE = ("physical_reference","roi_iou","likelihood","wrong_text","coordinate_only")


def main_row(work):
    platform, row, raw, signal, gt = work
    boxes = {"D4":raw["boxes"]["D4"], "physical_original":raw["boxes"]["physical"]}
    boxes.update({f"b{i}":value["completed"] for i,value in enumerate(raw["candidates"])})
    values = one_iou((platform,dict(suffix=raw["suffix"],boxes=boxes),gt))
    eligible=row["eligible"]
    refs=raw["candidates"]
    n=len(eligible)
    scores=signal["choices"]
    for text in scores:
        assert [i for i,v in enumerate(text) if v is not None]==eligible
    official=values["official"]
    labels=[official[f"b{i}"] for i in eligible]
    if len(raw["candidates"]):
        assert official["D4"] == official["b0"]
    if not n:
        chosen=dict.fromkeys(CORE,"D4")
        chosen["oracle_same_pool"]="D4"
        ranks={}
    else:
        ranking = {
            "physical_reference":[refs[i]["reference_score"] for i in eligible],
            "roi_iou":[float(image_overlap(row["choices"][i],row["prior_roi"])) for i in eligible],
            "likelihood":[scores[0][i]["all"] for i in eligible],
            "wrong_text":[scores[1][i]["all"] for i in eligible],
            "coordinate_only":[scores[0][i]["coords"] for i in eligible],
        }
        assert eligible[int(np.argmax(ranking["physical_reference"]))] == row["physical_ref"]
        assert eligible[int(np.argmax(ranking["roi_iou"]))] == row["image_ref"]
        suffix={a:eligible[int(np.argmax(s))] for a,s in ranking.items()}
        suffix["oracle_same_pool"]=eligible[int(np.argmax(labels))]
        chosen={a:f"b{i}" for a,i in suffix.items()}
        pairs=[(i,j) for i,j in combinations(range(n),2) if abs(labels[i]-labels[j])>THRESHOLD]
        ranks={}
        if pairs:
            for a,v in ranking.items():
                margins=[(v[i]-v[j]) * np.sign(labels[i]-labels[j]) for i,j in pairs]
                ranks[a]=float(np.mean((np.sign(margins)+1)*.5))
    summary={}
    for k,v in values.items():
        summary[k]={**{a:v[b] for a,b in chosen.items()},
                    "D4":v["D4"],"physical_original":v["physical_original"]}
    picked={a:int(chosen[a][1:]) if chosen[a].startswith("b") else None for a in CORE}
    return dict(uid=row["uid"],eligible=n,distinct=len({tuple(row["choices"][i]) for i in eligible}),
                ties=sum(v==max(labels) for v in labels),pairwise=ranks,picked=picked,
                total_tokens=sum(scores[0][i]["tokens"] for i in eligible),
                proposal_wins=bool(labels and max(labels)>official["D4"]+THRESHOLD), **summary)


def image_overlap(a,b):
    if b is None:
        return 0.
    from native_cohort import image_iou
    return image_iou(a,b)


def cross_row(work):
    p, row, scores, gt0, gt1, pred0, pred1 = work
    t0,t1=np.asarray(gt0[:7]),np.asarray(gt1[:7])
    distinct_gt=not np.allclose(t0,t1,atol=THRESHOLD,rtol=0)
    boxes=dict(A=pred0["boxes"]["D4"],B=pred1["boxes"]["D4"])
    q=[one_iou((p,dict(suffix=pred0["suffix"],boxes=boxes),gt))["official"] for gt in (gt0,gt1)]
    candidates_represent_distinct=distinct_gt and (q[0]["A"]>q[0]["B"]+THRESHOLD
                                    and q[1]["B"]>q[1]["A"]+THRESHOLD)
    measurements={}
    for kind,matrix in scores.items():
        for field in ("all","coords"):
            aa,ab=(x[field] for x in matrix[0])
            ba,bb=(x[field] for x in matrix[1])
            margin_a=aa-ab
            margin_b=bb-ba
            measures=dict(contrast=margin_a+margin_b,
                          accuracy=float((np.sign(margin_a)+np.sign(margin_b)+2)/4),
                          both=bool(margin_a>0 and margin_b>0),
                          same_preferred=bool(margin_a*margin_b<0))
            measurements[kind+"_"+field]=measures
    return dict(recording=row["recording"],distinct_gt=distinct_gt,mapped_both=candidates_represent_distinct,
                measurements=measurements)


def mean(x):
    values=list(x)
    return float(np.mean(values)) if values else None


def stats(rows):
    active=[r for r in rows if r["eligible"]]
    informative=[r for r in rows if r["pairwise"]]
    return dict(n=len(rows),physical_eligible=len(active),  minimum_two=sum(r["eligible"]>=2 for r in rows),
                minimum_two_distinct=sum(r["distinct"]>=2 for r in rows),
                collision=sum(r["distinct"]<r["eligible"] for r in active),
                informative=len(informative), mean_candidates=mean(r["eligible"] for r in active),
                potential_improvement=sum(r["proposal_wins"] for r in rows),
                pairwise={a:mean(r["pairwise"][a] for r in informative) for a in CORE},
                likelihood_choice_differs_from_wrong=sum(r["picked"]["likelihood"]!=r["picked"]["wrong_text"]
                                                         for r in active),
                likelihood_applied_to_d4=sum(r["picked"]["likelihood"]==0 for r in active),
                threshold_changes={a:dict(gained=sum(r["official"][a]>.5>=r["official"]["D4"] for r in rows),
                                          lost=sum(r["official"]["D4"]>.5>=r["official"][a] for r in rows))
                                   for a in ARMS[1:]})


def crossover(intervals):
    output={}
    for name,rows in (("all",intervals),("different_gt",[r for r in intervals if r["distinct_gt"]]),
                      ("both_candidates_match_own_gt",[r for r in intervals if r["mapped_both"]])):
        values={}
        if rows:
            for k in rows[0]["measurements"]:
                a=[r["measurements"][k] for r in rows]
                values[k]=dict(contrast_mean=mean(v["contrast"] for v in a),
                               contrast_positive=mean((np.sign(v["contrast"])+1)*.5 for v in a),
                               average_choice_accuracy=mean(v["accuracy"] for v in a),
                               correct_switch=sum(v["both"] for v in a),
                               same_preferred=sum(v["same_preferred"] for v in a))
        output[name]=dict(n=len(rows),recordings=len({r["recording"] for r in rows}),values=values)
    return output


def run(workers):
    plan, candidate=read_panel()
    roster, inventory, parent, old=common()
    stamp_path=RUN/"likelihood.seal.json"
    seal=base.read(stamp_path)
    assert seal["candidates"]==base.digest(RUN/"candidates.seal.json") and seal["labels_read"] is False
    prepared={}
    for p in candidate:
        source=RUN/f"{p}.likelihood.json"
        assert base.digest(source)==seal["payloads"][p]
        payload=base.read(source)
        raw=PARENT/f"{p}.prediction.json"
        assert base.digest(raw)==parent["payloads"][p]
        preds={r["uid"]:r for r in base.read(raw)}
        by_id={r["uid"]:r for r in roster[p]}
        prepared[p]=(payload,preds,by_id)
    scored,cross,groups={},{},{}
    with ProcessPoolExecutor(workers,initializer=d3.previous.init_eval) as pool:
        for p,block in candidate.items():
            payload,preds,by_id=prepared[p]
            gt=targets(p,inventory,list(preds.values()))
            main=((p,r,preds[r["uid"]],s,gt[r["uid"]]) for r,s in zip(block["main"],payload["main"],strict=True))
            scored[p]=list(pool.map(main_row,main,chunksize=12))
            groups[p]=[by_id[r["uid"]] for r in block["main"]]
            assert [r["uid"] for r in scored[p]]==old["queries"][p]
            prior={r["uid"]:r for r in base.read(PARENT/f"{p}.scores.json")}
            for row in scored[p]:
                original=prior[row["uid"]]
                for metric in ("official","oriented"):
                    assert row[metric]["D4"]==original[metric]["D4"]
                    assert row[metric]["physical_original"]==original[metric]["physical"]
            pairs=((p,r,s,*[gt[k] for k in r["uids"]],*[preds[k] for k in r["uids"]])
                   for r,s in zip(block["pairs"],payload["pairs"],strict=True))
            cross[p]=list(pool.map(cross_row,pairs,chunksize=8))
            base.write(RUN/f"{p}.scored.json", scored[p])
            print(p,"scored",len(scored[p]),len(cross[p]),flush=True)
    out=dict(
        protocol=plan,execution=seal["execution"],likelihood_seal=base.digest(stamp_path),
        recordings={p:len({q["recording"] for q in s}) for p,s in groups.items()},
        main=metrics(scored,groups,ARMS,tuple(("likelihood",b) for b in
                       ("wrong_text","roi_iou","physical_reference","physical_original"))),
        ranking={p:stats(v) for p,v in subsets(scored).items()},
        crossover={p:crossover(v) for p,v in subsets(cross).items()},
    )
    base.write(HERE/"results.json",out)
    base.write(RUN/"results.json",out)
    print(out["main"]["official"]["scores"]["pooled"],out["crossover"]["pooled"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=8)
    run(ap.parse_args().workers)
