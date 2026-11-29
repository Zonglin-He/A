"""Seal and score the four candidate pools on recording-held source calibration."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "3eed_lean_core_ablation_20261129"))
import core_run as lean_base
from core_run import PLATFORMS, TABLE, blind, configure_features, digest, read, write
from spatial import ARMS, pool

RUN = TABLE.parent / "3eed-lean-spatial-factorial-20261130"
EXPECTED = dict(waymo=758, drone=922, quad=781)
CONTRASTS = {"B-A": (("B", "A"),), "C-A": (("C", "A"),), "D-A": (("D", "A"),),
             "D-B": (("D", "B"),), "D-C": (("D", "C"),),
             "binding_main": (("B", "A"), ("D", "C")),
             "heading_main": (("C", "A"), ("D", "B")),
             "interaction": (("D", "C"), ("A", "B"))}


def lock(smoke=False):
    base = lean_base.lock()
    seal = lean_base.RUN / "release-seal.json"
    assert read(seal)["lock"] == base
    files = {"protocol": HERE / "PROTOCOL.json", "pool": HERE / "spatial.py", "screen": Path(__file__),
             "hierarchy": HERE.parent/"3eed_unified_hypotheses_20261129/hierarchy.py",
             "baseline_pool": HERE.parent/"3eed_lean_shared_extent_20261129/lean.py",
             "baseline_config": HERE.parent/"3eed_lean_params_20261129/param_calibration.py",
             "pose": HERE.parent/"3eed_s5_simplification_20261128/extent_core.py"}
    pins = dict(frozen=digest(seal), inputs=base["inputs"], qwen_plan=base["qwen_plan"],
                code={k: digest(v) for k, v in files.items()})
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / ("smoke-lock.json" if smoke else "screen-lock.json")
    if path.exists():
        assert read(path) == pins
    else:
        write(path, pins)
    return pins


def create_candidates(job):
    row, replies, first, index, check_audit = job
    order = tuple(ARMS)
    shift = index % len(order)
    generated = {}
    for arm in order[shift:]+order[:shift]:
        start = perf_counter()
        boxes, _, route, audit = pool(row["frame"], replies, arm, audit=True)
        generated[arm] = dict(boxes=boxes, route=route, audit=audit, seconds=perf_counter()-start)
        if check_audit:
            without_audit, _, _, _ = pool(row["frame"], replies, arm)
            assert without_audit == boxes, (row["uid"], arm)
    assert generated["A"]["boxes"] == first, row["uid"]
    return dict(uid=row["uid"], recording=row["recording"], suffix=row["frame"]["suffix"], arms=generated)


def candidates(workers, smoke):
    pins = lock(bool(smoke))
    sys.addaudithook(blind)
    configure_features(False)
    from qwen_cache import get_replies, input_key

    assert digest(TABLE/"qwen/plan.json") == pins["qwen_plan"]
    cache, _ = get_replies(tuple(f"{p}-train" for p in PLATFORMS))
    output = RUN/("smoke" if smoke else "screen")
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as env:
        for platform in PLATFORMS:
            part = f"{platform}-train"
            roster = TABLE/"inputs"/f"{part}.json"
            assert digest(roster) == pins["inputs"][part]
            rows = [r for r in read(roster) if r["role"] == "calibration"]
            assert len(rows) == EXPECTED[platform]
            archived = lean_base.prev.RUN/f"{platform}-geometry.json"
            assert read(archived.with_suffix(".seal.json"))["payload"] == digest(archived)
            baseline = read(archived)
            assert [r["uid"] for r in rows] == [r["uid"] for r in baseline]
            if smoke:
                rows, baseline = rows[:smoke], baseline[:smoke]
            jobs = ((r, None if r["missing"] else cache[input_key(r["frame"])], old["pools"][lean_base.KEY][0],
                     index, index % 111 == 0) for index, (r,old) in enumerate(zip(rows,baseline,strict=True)))
            payload = list(env.map(create_candidates, jobs, chunksize=4))
            f = output/f"{platform}.json"
            write(f, payload)
            lock_path = RUN/("smoke-lock.json" if smoke else "screen-lock.json")
            write(f.with_suffix(".seal.json"), dict(n=len(payload), payload=digest(f), lock=digest(lock_path),
                                                     labels_read=False, audit_ablation_cases=sum(i%111==0 for i in range(len(payload)))))
            print("Sealed source candidate pools", platform, len(payload), flush=True)


def compare(job):
    from metrics import ious
    from run import EVALUATOR

    platform, row, truth = job
    unique = {}
    indices = {a: [unique.setdefault(None if b is None else tuple(b), len(unique)) for b in r["boxes"]]
               for a,r in row["arms"].items()}
    scores = ious(truth, {i:b for b,i in unique.items()}, platform, row["suffix"], EVALUATOR)
    result = {}
    for arm, ids in indices.items():
        item = row["arms"][arm]
        official = np.asarray([scores["official"][i] for i in ids])
        centers = [float(np.linalg.norm(np.asarray(b[:3])-truth[:3])) for b in item["boxes"] if b is not None]
        result[arm] = dict(official=float(official.max()), oriented=max(scores["oriented"][i] for i in ids),
                          center_first=centers[0] if centers else None,
                          center_oracle=centers[int(official.argmax())] if centers else None,
                          center_best=min(centers) if centers else None, candidates=len(centers),
                          route=item["route"], seconds=item["seconds"], audit=item["audit"])
    return dict(uid=row["uid"], recording=row["recording"], arms=result)


def describe(rows, arm):
    from score_table import summary

    data = [r["arms"][arm] for r in rows]
    size = np.array([r["candidates"] for r in data])
    centers = {}
    for k in ("center_first", "center_oracle", "center_best"):
        v = np.array([r[k] for r in data if r[k] is not None])
        centers[k] = dict(n=len(v), median=float(np.median(v)) if len(v) else None,
                          mean=float(v.mean()) if len(v) else None)
    audit = Counter()
    for r in data:
        audit.update(r["audit"])
    times = np.array([r["seconds"] for r in data])*1e3
    return dict(official=summary(np.array([r["official"] for r in data])),
                oriented=summary(np.array([r["oriented"] for r in data])),
                centers=centers, candidates_mean=float(size.mean()), candidate_max=int(size.max()),
                routes=dict(Counter(r["route"] for r in data)), audit=dict(audit),
                cpu_ms=dict(mean=float(times.mean()), median=float(np.median(times)), p90=float(np.quantile(times,.90))))


def bootstrap(rows_by_platform):
    draws = {}
    for n,(p,rows) in enumerate(rows_by_platform.items()):
        recordings, unit = np.unique([r["recording"] for r in rows], return_inverse=True)
        m=len(recordings)
        resample=np.random.default_rng(20261130+n).integers(m,size=(10000,m))
        counts=np.bincount(unit,minlength=m)[resample].sum(1)
        values={a:np.array([r["arms"][a]["official"] for r in rows]) for a in ARMS}
        metrics={a:np.stack(((v>.25).astype(float),(v>.50).astype(float),v)) for a,v in values.items()}
        draws[p]={}
        for k,terms in CONTRASTS.items():
            diff=sum(metrics[a]-metrics[b] for a,b in terms) * (0.5 if k.endswith("_main") else 1.)
            number=np.stack([np.bincount(unit,weights=d,minlength=m)[resample].sum(1) for d in diff])
            draws[p][k]=(diff.mean(1)*100,number/counts*100)
    panels={**draws,"macro":{k:(np.mean([by[k][0] for by in draws.values()],axis=0),
                                np.mean([by[k][1] for by in draws.values()],axis=0)) for k in CONTRASTS}}
    return {p:{k:{metric:dict(delta=float(d),ci95=list(map(float,np.quantile(res,[.025,.975]))))
                 for metric,d,res in zip(("acc25","acc50","miou"),mean,boot,strict=True)}
               for k,(mean,boot) in curves.items()} for p,curves in panels.items()}


def score(workers):
    from score_table import avg
    from run import init_worker

    lock()
    configure_features(False)
    outputs = RUN/"screen"
    plans = {}
    for p in PLATFORMS:
        f = outputs/f"{p}.json"
        proxy = f.with_suffix(".seal.json")
        seal = read(proxy)
        assert seal["n"] == EXPECTED[p] and not seal["labels_read"] and seal["payload"] == digest(f)
        assert seal["lock"] == digest(RUN/"screen-lock.json")
        plans[p] = digest(proxy)
    inventory = read(TABLE/"inventory.json")
    judged = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as env:
        for p in PLATFORMS:
            path = TABLE/"labels-offline"/f"{p}-train.json"
            assert digest(path) == inventory["labels"][f"{p}-train"]
            labels = {r["uid"]: r["box"] for r in read(path)}
            rows = read(outputs/f"{p}.json")
            assert len({r["uid"] for r in rows}) == EXPECTED[p]
            records = list(env.map(compare, ((p, row, labels[row["uid"]]) for row in rows), chunksize=8))
            judged[p] = records
            write(outputs/f"{p}.metrics.json", records)
            print("Scored source calibration", p, len(records), flush=True)
    all_rows = [r for value in judged.values() for r in value]
    report = {p:{a:describe(rows,a) for a in ARMS} for p,rows in {**judged,"pooled":all_rows}.items()}
    macro = {a:{k:avg([report[p][a][k] for p in PLATFORMS]) for k in ("official", "oriented")} for a in ARMS}
    keep = [a for a in ARMS if a!="A" and any(macro[a]["official"][k]>macro["A"]["official"][k] for k in ("miou","acc50"))]
    result = dict(oracle=report, macro=macro, pairs=bootstrap(judged), arms_for_fit=keep, sealed=plans,
                  n=sum(EXPECTED.values()), lock=digest(RUN/"screen-lock.json"),
                  audit_toggle_cases=sum(read((outputs/f"{p}.json").with_suffix(".seal.json"))["audit_ablation_cases"] for p in PLATFORMS))
    write(RUN/"selection.json", result)
    print("Eligible challengers", keep, macro, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("candidates","score"))
    cli.add_argument("--workers",type=int,default=8)
    cli.add_argument("--smoke",type=int,default=0)
    arg = cli.parse_args()
    if arg.phase=="candidates":
        candidates(arg.workers,arg.smoke)
    else:
        score(arg.workers)
