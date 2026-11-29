"""Nominate on source recordings and evaluate paired scores on frozen Val pools."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DIRECT = HERE.parent / "3eed_direct_physical_search_20261129"
sys.path.append(str(DIRECT))
import study
from study import BASE, PLATFORMS, QUEUE, TABLE, configure_features, digest, read, write
from metrics import ious
from qwen_cache import get_replies, input_key
from score_table import summary

RUN = TABLE.parent / "3eed-direct-interval-scores-20261129"
SOURCE = "waymo-train"
SETS = (SOURCE, *QUEUE)


def lock():
    original = study.lock()
    release = read(study.RUN / "release-seal.json")
    assert release["pins"] == original
    state = dict(original=original, original_seal=digest(study.RUN / "release-seal.json"),
                 protocol=digest(HERE / "PROTOCOL.json"), scores=digest(HERE / "ray_scores.py"),
                 runner=digest(Path(__file__)))
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / "lock.json"
    if path.exists():
        assert read(path) == state
    else:
        write(path, state)
    return state


def chooser(task):
    from ray_scores import select
    from search import search

    row, reply, known = task
    if reply is None:
        boxes, expected, audit = np.empty((0,7)), 0, dict(method="missing_input")
    elif known is None:
        boxes, expected, audit = search(row["frame"], reply)
    else:
        boxes, expected, audit = known
    picks = select(row["frame"], reply, boxes, expected, audit)
    return dict(uid=row["uid"], suffix=row["frame"]["suffix"], recording=row["recording"],
                searched=audit["method"] == "search", slots=picks,
                boxes=[boxes[k].tolist() if len(boxes) else None for k in picks])


def predict(names, workers):
    lock()
    sys.addaudithook(study.blind)
    configure_features(False)
    roster = read(TABLE / "inventory.json")
    cache, _ = get_replies(tuple(names))
    for name in names:
        folder = TABLE / "inputs" / f"{name}.json"
        assert digest(folder) == roster["inputs"][name]
        rows = read(folder)
        is_source = name == SOURCE
        bank_hash = None
        if is_source:
            rows = [r for r in rows if r["role"] == "calibration"]
            assert len(rows) == roster["platforms"]["waymo"]["train"]["roles"]["calibration"]
            tasks = ((r, None if r["missing"] else cache[input_key(r["frame"])], None) for r in rows)
        else:
            platform = name.split("-")[0]
            direct = study.RUN / "predictions" / platform / "seal.json"
            bank_hash = digest(direct)
            assert bank_hash == read(study.RUN / "release-seal.json")["prediction_seals"][platform]
            receipt = read(direct)
            assert len(rows) == receipt["n"] and not receipt["labels_read"]

            def tasks_for_val():
                for row,(record,boxes,pick) in zip(rows,study.read_pool(platform,receipt),strict=True):
                    assert record["uid"] == row["uid"]
                    yield row,None if row["missing"] else cache[input_key(row["frame"])],(boxes,pick,record["stats"])
            tasks = tasks_for_val()
        with ProcessPoolExecutor(workers) as pool:
            selected = list(pool.map(chooser,tasks,chunksize=8))
        assert len(selected)==len(rows)
        filename = RUN / f"{name}-picks.json"
        write(filename, selected)
        write(filename.with_suffix(".seal.json"),dict(count=len(selected),payload=digest(filename),
              lock=digest(RUN/"lock.json"),baseline_bank=bank_hash,labels_read=False))
        print(name,len(rows),"paired score-only selections sealed",flush=True)


def measurements(name):
    from ray_scores import ARMS

    platform = name.split("-")[0]
    p = RUN / f"{name}-picks.json"
    proof = read(p.with_suffix(".seal.json"))
    assert proof["payload"] == digest(p) and not proof["labels_read"]
    assert proof["lock"] == digest(RUN/"lock.json")
    picked = read(p)
    assert len(picked)==proof["count"]
    inventory = read(TABLE/"inventory.json")
    actual = TABLE/"labels-offline"/f"{name}.json"
    assert digest(actual)==inventory["labels"][name]
    labels = {r["uid"]:r["box"] for r in read(actual)}
    if name==SOURCE:
        assert {r["recording"] for r in picked} == set(inventory["platforms"]["waymo"]["train"]["calibration_recordings"])
    else:
        assert labels.keys()=={r["uid"] for r in picked}
    values={kind:[] for kind in study.KINDS}
    for row in picked:
        unique={None if b is None else tuple(b) for b in row["boxes"]}
        scores=ious(labels[row["uid"]],{b:b for b in unique},platform,row["suffix"],study.EVALUATOR)
        for kind in study.KINDS:
            values[kind].append([scores[kind][None if b is None else tuple(b)] for b in row["boxes"]])
    return {k:np.array(v) for k,v in values.items()}, np.array([r["recording"] for r in picked])


def bootstrap_groups(values, groups, seed=29432):
    """Stratified, recording-cluster bootstrap of paired, query-weighted deltas."""
    rng=np.random.default_rng(seed)
    draws=5000
    sums = np.zeros((draws,2))
    sizes = np.zeros(draws)
    for v,g in zip(values,groups,strict=True):
        unique,ids=np.unique(g,return_inverse=True)
        n=np.bincount(ids)
        effect=np.column_stack((v[:,1]-v[:,0],(v[:,1]>.5).astype(float)-(v[:,0]>.5)))
        totals=np.array([np.bincount(ids,weights=c) for c in effect.T]).T
        samples=rng.integers(0,len(unique),size=(draws,len(unique)))
        sums+=totals[samples].sum(axis=1)
        sizes+=n[samples].sum(axis=1)
    result=np.quantile(100*sums/sizes[:,None],[.025,.975],axis=0).T
    return dict(miou_ci=result[0].tolist(),acc50_ci=result[1].tolist())


def score():
    from ray_scores import ARMS

    lock()
    files={n:digest(RUN/f"{n}-picks.seal.json") for n in SETS}
    study.initialize_score()
    source,_=measurements(SOURCE)
    scores={a:summary(source["official"][:,i]) for i,a in enumerate(ARMS)}
    reference=scores["first_hit"]
    eligible=[a for a in ARMS[1:] if all(scores[a][k]>reference[k] for k in ("acc50","miou"))]
    winner=max(eligible,key=lambda a:(scores[a]["acc50"],scores[a]["miou"])) if eligible else None
    decision=dict(nominee=winner,calibration=scores,seal=files[SOURCE])
    destination=RUN/"source-decision.json"
    if destination.exists():
        assert read(destination)==decision
    else:
        write(destination,decision)
    print("Source decision sealed",decision,flush=True)

    target={}
    for p in PLATFORMS:
        target[p]=measurements(f"{p}-val")
        print(p,"paired scores complete",flush=True)
    baseline=read(study.RUN/"results.json")["evaluation"]
    results={}
    for kind in study.KINDS:
        predicted={p:out[0][kind] for p,out in target.items()}
        result={}
        for i,a in enumerate(ARMS):
            by={p:summary(m[:,i]) for p,m in predicted.items()}
            joined=np.concatenate(list(predicted.values()))
            pooled=summary(joined[:,i])
            assert pooled["n"]==9694
            rescued=int(((joined[:,0]<=.5)&(joined[:,i]>.5)).sum())
            lost=int(((joined[:,0]>.5)&(joined[:,i]<=.5)).sum())
            result[a]=dict(pooled=pooled,by_platform=by,rescued_acc50=rescued,lost_acc50=lost,
                           **bootstrap_groups([v[:,[0,i]] for v in predicted.values()],
                                              [g for _,g in target.values()]))
        reference=baseline[kind]["direct"]["selected"]
        pairs=[(result["first_hit"]["pooled"],reference["pooled"])]
        pairs.extend((result["first_hit"]["by_platform"][p], reference["per_platform"][p]) for p in PLATFORMS)
        for a,b in pairs:
            assert all(abs(a[k]-b[k])<1.e-10 for k in a)
        results[kind]=result
    write(RUN/"results.json",dict(calibration=decision,metrics=results,selection_seals=files,
          nominated_before_val_scores=True,query_total=9694,lock=digest(RUN/"lock.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("predict","score"))
    cli.add_argument("--workers",type=int,default=14)
    args=cli.parse_args()
    if args.phase=="predict":
        predict(SETS,args.workers)
    else:
        configure_features(False)
        score()
