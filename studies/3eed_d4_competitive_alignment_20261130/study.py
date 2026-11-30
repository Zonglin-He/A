"""Run and audit the fixed 2-by-2 alignment study."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from alignment import ARMS, CELL_FRACTION, MIN_SUPPORT, STEP_FRACTION, WIDTH, align
from decode_competitors import decode
from read_competitors import HERE, REG, RUN, base, panel, quantize
from run_templates import CORE, bbox_scene, center, d3, init_worker, metrics, one_iou, subsets, unpack

PAIR_NAMES = (
    ("space_competitive", "depth_competitive"),
    ("space_competitive", "space_single"),
)


def inputs():
    chosen, inventory, plan = panel()
    core_seal = base.read(CORE / "core-seal.json")
    assert core_seal["plan"] == base.digest(CORE / "plan.json")
    assert base.read(CORE / "plan.json")["registration"] == base.digest(REG)
    competitor_manifest = RUN / "competitor-plan.json"
    semantic = base.read(RUN / "competitors.seal.json")
    assert not semantic["labels_read"] and semantic["plan"] == base.digest(competitor_manifest)
    reader = base.read(competitor_manifest)
    assert all(reader[k] == v for k,v in plan.items())
    assert reader["reader"] == base.digest(HERE / "read_competitors.py")
    groups, parsed = {}, {}
    for p, group in chosen.items():
        baseline = CORE / "predictions" / f"{p}.json"
        receipt = baseline.with_suffix(".seal.json")
        pin = base.read(receipt)
        assert base.digest(receipt) == core_seal["predictions"][p]
        assert pin["payload"] == base.digest(baseline) and not pin["labels_read"]
        frozen = {r["uid"]:r for r in base.read(baseline)}
        path = RUN / f"{p}.competitors.json"
        assert base.digest(path) == semantic["payloads"][p]
        negative = base.read(path)
        corrected = []
        statuses = Counter()
        for item, reply in group:
            uid = item["uid"]
            target = None if reply is None else quantize(reply["2d"]["value"])
            boxes, status = decode(negative[uid], target)
            corrected.append((item, reply, frozen[uid], boxes))
            statuses[status] += 1
            statuses["nonempty"] += bool(boxes)
        groups[p] = corrected
        parsed[p] = dict(strict=semantic["counts"][p], decoded=dict(statuses))
    original = HERE.parent
    fixed_paths = (
        REG, original/"3eed_d4_physical_evidence_20261130/physical_entry.py",
        original/"3eed_unified_hypotheses_20261129/unified.py",
        original/"3eed_training_free_20261130/training_free_entry.py",
    )
    plan.update(code={f:base.digest(HERE/f) for f in ("alignment.py","study.py","decode_competitors.py")},
                baseline=base.digest(CORE/"core-seal.json"),
                competitors=base.digest(RUN/"competitors.seal.json"),
                completion={f.name:base.digest(f) for f in fixed_paths},
                minimum=MIN_SUPPORT, width=WIDTH, cell_fraction=CELL_FRACTION,
                offset_fraction=STEP_FRACTION, arms=list(ARMS),
                signed_fallback="D4 if fewer than five positive returns or zero negative returns",
                seed_rules="3D single seeds all target ROI; competitive seeds target-exclusive ROI",
                trainable_parameters=0, modules_updated=0)
    return groups, inventory, plan, parsed


def evaluator_init():
    init_worker()
    root = HERE.parent / "3eed_d4_language_selection_20261130"
    sys.path.insert(0, str(root))
    from evaluate import truth_membership
    assert Path(sys.modules[truth_membership.__module__].__file__).resolve().parent == root


def score_row(task):
    from evaluate import truth_membership

    p, item, reply, row, gt = task
    values = one_iou((p,row,gt))
    errors = {
        a:None if b is None else (np.asarray(b[:3]) - gt[:3]).tolist()
        for a,b in row["boxes"].items()
    }
    evidence, target_count, support = row["evidence"], 0, {}
    if row["supports"]:
        scene, _, ids = bbox_scene(item, reply)
        assert len(ids)==row["roi"]
        actual = truth_membership(scene,gt,ids)
        target_count = int(actual.sum())
        evidence["positive_gt"] = int((unpack(evidence["mask"],len(ids)) & actual).sum())
        for a, code in row["supports"].items():
            selected = unpack(code,len(ids))
            support[a] = (int(selected.sum()), int((selected & actual).sum()))
    return dict(uid=row["uid"], semantic_ready=row["semantic_ready"], support=support, gt=target_count,
                fitted=list(row["details"]), counts=row["counts"], evidence=evidence,
                boxes_2d=row["boxes_2d"], errors=errors, **values)


def mean(values):
    v = list(values)
    return float(np.mean(v)) if v else None


def diagnostics(rows):
    subset = [r for r in rows if r["semantic_ready"]]
    available = [r for r in rows if r["evidence"] is not None]
    counts = {}
    for arm in ARMS:
        support = [r for r in rows if r["support"].get(arm,(0,0))[0] > 0]
        target = [r for r in available if r["gt"] > 0]
        counts[arm] = dict(
            fitted=sum(arm in r["fitted"] for r in rows),
            valid_support=len(support),
            roi_precision=mean(r["support"][arm][1] / r["support"][arm][0] for r in support),
            roi_recall=mean(r["support"][arm][1] / r["gt"] for r in target),
            missed_all_roi_target=sum(r["support"][arm][1] == 0 for r in target),
            centers=center([r["errors"][arm] for r in rows]),
        )
    for arm in ("space_single","space_competitive"):
        counts[arm]["centers_tried"] = mean(r["counts"][arm][0] for r in rows if arm in r["counts"])
        counts[arm]["centers_eligible"] = mean(r["counts"][arm][1] for r in rows if arm in r["counts"])
    return dict(n=len(rows), with_competitors=sum(r["boxes_2d"] > 0 for r in rows),
                ready=len(subset), roi_gt=sum(r["gt"]>0 for r in available),
                neutral_returns=mean(r["evidence"]["neutral"] / (r["evidence"]["positive"]+r["evidence"]["neutral"])
                                     for r in subset),
                semantic_precision=mean(r["evidence"]["positive_gt"] / r["evidence"]["positive"] for r in subset),
                semantic_recall=mean(r["evidence"]["positive_gt"] / r["gt"] for r in subset if r["gt"] > 0),
                arms=counts)


def factorial(rows, roster, kind):
    from score_table import METRICS

    by_platform, bootstrap = {}, []
    for i, (p, group) in enumerate(rows.items()):
        if not group:
            continue
        record = [entry["recording"] for entry in roster[p]]
        _, labels = np.unique(record, return_inverse=True)
        n = labels.max()+1
        all_scores = [np.asarray([row[kind][a] for row in group]) for a in ARMS]
        changes = np.asarray([np.stack((b>.25,b>.5,b),axis=1) for b in all_scores], dtype=float)
        y00,y01,y10,y11 = changes
        delta = np.stack((y10-y00, y01-y00, y11-y10, y11-y01, y11-y10-y01+y00),axis=1)
        sample = np.random.default_rng(20261130+i).integers(n,size=(10000,n))
        base_count = np.bincount(labels)[sample].sum(1)
        numerators = np.stack([np.bincount(labels,weights=values)[sample].sum(1)
                               for values in delta.reshape(len(group),-1).T],axis=1)
        bootstrap.append((len(group),delta.sum(0),base_count,numerators))
        by_platform[p] = summarize_contrasts(delta.mean(0),numerators/base_count[:,None],METRICS)
    if not bootstrap:
        return {}
    denom = sum(part[0] for part in bootstrap)
    mu = sum(part[1] for part in bootstrap) / denom
    distribution = sum(part[3] for part in bootstrap) / sum(part[2] for part in bootstrap)[:,None]
    return {**by_platform,"pooled":summarize_contrasts(mu,distribution,METRICS)}


def summarize_contrasts(values, draws, metrics):
    names = ("space_given_single","negative_given_depth","negative_given_space","space_given_negative","interaction")
    ci = np.quantile(100*draws.reshape(-1,len(names),len(metrics)),[.025,.975],axis=0)
    return {name:{m:dict(delta=100*float(values[i,j]), ci95=ci[:,i,j].tolist())
                  for j,m in enumerate(metrics)} for i,name in enumerate(names)}


def predict(groups, plan, workers):
    lock = RUN/"protocol.json"
    if lock.is_file():
        assert base.read(lock)==plan
    else:
        base.write(lock,plan)
    payloads = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, work in groups.items():
            rows = list(pool.map(align,work,chunksize=4))
            assert [r["uid"] for r in rows] == [item["uid"] for item,*_ in work]
            assert all(r["boxes"]["D4"] == r["boxes"][a] for r in rows if not r["semantic_ready"]
                       for a in ("depth_competitive","space_competitive"))
            destination = RUN/f"{p}.predictions.json"
            base.write(destination,rows)
            payloads[p] = base.digest(destination)
            print(p, len(rows), "sealed", sum(r["semantic_ready"] for r in rows),
                  sum("space_competitive" in r["details"] for r in rows), flush=True)
    base.write(RUN/"predictions.seal.json",
               dict(protocol=base.digest(lock), payloads=payloads, labels_read=False))


def evaluate(groups, inventory, plan, semantic, workers):
    lock = RUN/"protocol.json"
    assert base.read(lock)==plan
    stamp = RUN/"predictions.seal.json"
    seal = base.read(stamp)
    assert seal["protocol"]==base.digest(lock) and not seal["labels_read"]
    bank = {}
    for p in groups:
        path = RUN/f"{p}.predictions.json"
        assert base.digest(path)==seal["payloads"][p]
        bank[p] = base.read(path)
    all_scores, all_roster, completed = {}, {}, {}
    with ProcessPoolExecutor(workers, initializer=evaluator_init) as pool:
        for p, work in groups.items():
            path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert base.digest(path)==inventory["labels"][f"{p}-val"]
            truth = {v["uid"]:v["box"] for v in base.read(path)}
            jobs = ((p,item,reply,record,truth[item["uid"]])
                    for (item,reply,*_),record in zip(work,bank[p],strict=True))
            scores = list(pool.map(score_row,jobs,chunksize=5))
            all_scores[p] = scores
            all_roster[p] = [item for item,*_ in work]
            prior = {r["uid"]:r for r in base.read(base.WORK/"runs/3eed-d4-physical-evidence-20261130"/f"{p}.scores.json")}
            assert all(r[m]["D4"] == prior[r["uid"]][m]["D4"] for r in scores for m in ("official","oriented"))
            base.write(RUN/f"{p}.scores.json",scores)
            changes = [r["details"].get(a) for r in bank[p] for a in ("space_single","space_competitive")]
            audits = [a for a in changes if a is not None]
            completed[p] = dict(references=len(audits), contracted=sum(a["contracted"] for a in audits),
                                rays=sum(a["rays"] for a in audits), rollbacks=sum(a["rollback"] for a in audits),
                                max_depth_delta=max((a["max_depth_change"] for a in audits),default=0.))
            print(p, len(scores), "scored", flush=True)
    # Pre-label applicability conditions define the conditional comparison.
    active = {p:[i for i,r in enumerate(group) if r["semantic_ready"]] for p,group in all_scores.items()}
    ready = {p:[all_scores[p][i] for i in ix] for p,ix in active.items()}
    ready_roster = {p:[all_roster[p][i] for i in ix] for p,ix in active.items()}
    reports = {}
    for name, rows, roster in (("all",all_scores,all_roster),("semantic_ready",ready,ready_roster)):
        reports[name] = dict(official_evaluator=metrics(rows,roster,ARMS,PAIR_NAMES) if all(rows.values()) else None,
                             contrasts=factorial(rows,roster,"official"),
                             diagnostics={p:diagnostics(v) for p,v in subsets(rows).items()})
    result = dict(protocol=plan,seal=base.digest(stamp),qwen=semantic,results=reports,first_hits=completed,
                  recordings={p:len({v["recording"] for v in group}) for p,group in all_roster.items()})
    base.write(RUN/"results.json",result)
    base.write(HERE/"results.json",result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("predict","score"))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    if args.phase == "predict":
        sys.addaudithook(base.blind)
    groups, inventory, plan, semantics = inputs()
    if args.phase == "predict":
        predict(groups, plan, args.workers)
    else:
        evaluate(groups, inventory, plan, semantics, args.workers)
