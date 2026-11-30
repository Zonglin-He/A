"""Replay the frozen F control and seal TF proposals before offline attribution."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from training_free_entry import configure, prepare, fit_region, appearance_choice, predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_i_seed_ground_20261130"))
import run_study as previous
from run_study import f_patch, prior, TABLE, PATCH_OUT, PLATFORMS, digest, fixed, grid_for, read, visual_manifest, write

OUT = TABLE.parent/"3eed-training-free-20261130"
FROZEN = TABLE.parent/"3eed-lean-depth-fallback-20261130"
ARMS = ("TF0","TF1","TF2","TF3","TF4")
GRID = {}


def lock():
    i = previous.lock()
    here = previous.OUT/"release-seal.json"
    old = FROZEN/"release-seal.json"
    assert read(here)["lock"]==digest(previous.OUT/"lock.json")
    assert read(old)["lock"]==digest(FROZEN/"lock.json")
    assert read(old)["results"]==digest(FROZEN/"results.json")
    pins = dict(panel=i["panel"],patch=i["patch"],qwen_plan=i["qwen_plan"],reference_i=digest(here),reference_f=digest(old),
                code={n:digest(HERE/n) for n in ("PROTOCOL.json","tf_regions.py","training_free_entry.py","experiment.py")})
    OUT.mkdir(exist_ok=True)
    target=OUT/"lock.json"
    if target.exists():
        assert pins==read(target)
    else:
        write(target,pins)
    return pins


def init(grids):
    global GRID
    GRID = grids
    configure()


def row_geometry(job):
    r,reply,check_entry = job
    f = r["frame"]
    grid = grid_for(f["rgb_sha"],GRID[f["rgb_sha"]])
    scene = prepare(f,reply,grid,maximum=3)
    if scene is None or not scene.regions:
        fallback = None if scene is None else scene.fallback[0]
        selected = dict.fromkeys(("TF1","TF2","TF3"),fallback)
        record = dict(boxes=selected,pools={a:[v] for a,v in selected.items()},regions=[],
                      stats=dict(route="missing_3d" if scene is None else scene.route,candidates=int(fallback is not None)))
    else:
        poses = [fit_region(scene,item) for item in scene.regions]
        visual_idx = appearance_choice(scene)
        standard,visual = poses[0],poses[visual_idx]
        record = dict(boxes=dict(TF1=standard["reference"],TF2=standard["box"],TF3=visual["box"]),
                      pools=dict(TF1=[x[0] for x in standard["choices"]],TF2=[x[1] for x in standard["choices"]],
                                 TF3=[x[1] for x in visual["choices"]]),
                      regions=[dict(selected=m["box"],poses=[x[1] for x in m["choices"]],
                                    associated=r.associated.tolist(),score=r.score)
                               for r,m in zip(scene.regions,poses,strict=True)],
                      stats=dict(route=scene.route,candidates=standard["candidates"],regions=len(poses),
                                 appearance_changed=visual_idx!=0,fitted_changed=standard["box"]!=standard["reference"],
                                 pca_chosen=standard["selected"]==1,
                                 **{k:standard[k] for k in ("rays","projectable","contracted","rollbacks","protected_rays","local_anchors")}))
        assert 1<=record["stats"]["candidates"]<=2
        assert all(x.score>=y.score for x,y in zip(scene.regions,scene.regions[1:]))
    if check_entry:
        result = predict(f,reply,auxiliary=(grid,None))
        assert result["box"]==record["boxes"]["TF2"] and result["candidate_count"]==record["stats"]["candidates"]
    return dict(uid=r["uid"],suffix=f["suffix"],**record)


def formal_f(p):
    file=FROZEN/"predictions"/f"{p}.json"
    stamp=file.with_suffix(".seal.json")
    assert digest(stamp)==read(FROZEN/"release-seal.json")["predictions"][p]
    seal=read(stamp)
    assert seal["payload"]==digest(file) and not seal["labels_read"]
    rows=read(file)
    return {r["uid"]:r for r in rows}


def build(workers):
    lock()
    sys.addaudithook(f_patch.common.blind)
    from qwen_cache import get_replies,input_key

    roster,_ = fixed()
    cache,_ = get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    grids=visual_manifest()
    dest=OUT/"predictions"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers,initializer=init,initargs=(grids,)) as pool:
        for p in PLATFORMS:
            refs=formal_f(p)
            jobs=((r,cache[input_key(r["frame"])],i<3) for i,r in enumerate(roster[p]["val"]))
            rows=list(pool.map(row_geometry,jobs,chunksize=4))
            for row in rows:
                archive=refs[row["uid"]]
                assert archive["suffix"]==row["suffix"]
                row["pools"]["TF0"]=archive["pool"]["F"]
                row["boxes"]["TF0"]=archive["pool"]["F"][archive["selected"]["F"]["union"]]
                row["tf0_choices"]=archive["selected"]["F"]
            file=dest/f"{p}.json"
            write(file,rows)
            write(file.with_suffix(".seal.json"),dict(n=len(rows),labels_read=False,payload=digest(file),lock=digest(OUT/"lock.json"),
                  formal_f=digest(FROZEN/"predictions"/f"{p}.seal.json")))
            print("Sealed",p,len(rows),Counter(x["stats"]["route"] for x in rows),flush=True)


def oracle_region(frame, truth, options):
    from cray_simple import geometry as g
    from metrics import box_geometry

    if not options:
        return None,False
    spec,size,transform=g.camera(frame)
    _,rays=g.raw_returns(frame,spec,size)
    raw=g.rigid_xyz(rays,np.linalg.inv(transform))
    c,h,axes,_=box_geometry(truth[:7])
    target=(abs((raw-c)@axes)<=h+1e-8).all(1)
    total=int(target.sum())
    if not total:
        return 0,False
    values=[2*int(target[region["associated"]].sum())/(len(region["associated"])+total) for region in options]
    return int(np.argmax(values)),max(values)>0


def eval_row(job):
    from metrics import ious
    from run import EVALUATOR

    p,r,frame,truth=job
    option,match=oracle_region(frame,truth,r["regions"])
    boxes=dict(r["boxes"])
    pools=dict(r["pools"])
    if option is None:
        boxes["TF4"]=boxes["TF2"]
        pools["TF4"]=pools["TF2"]
        regional=pools["TF2"]
    else:
        boxes["TF4"]=r["regions"][option]["selected"]
        pools["TF4"]=r["regions"][option]["poses"]
        regional=[b for region in r["regions"] for b in region["poses"]]
    distinct={}
    def index(b):
        return distinct.setdefault(None if b is None else tuple(b),len(distinct))
    chosen={a:index(b) for a,b in boxes.items()}
    members={a:[index(b) for b in pool] for a,pool in pools.items()}
    regional=[index(b) for b in regional]
    before={s:index(pools["TF0"][k]) for s,k in r["tf0_choices"].items()}
    score=ious(truth,{i:b for b,i in distinct.items()},p,r["suffix"],EVALUATOR)
    out={}
    for metric,measures in score.items():
        out[metric]=dict(final={a:measures[i] for a,i in chosen.items()},
                         oracle={a:max(measures[i] for i in indices) for a,indices in members.items()},
                         regional=max(measures[i] for i in regional),tf0_by_source={s:measures[i] for s,i in before.items()})
    return dict(**out,oracle_match=match,oracle_switch=option is not None and option!=0)


def score():
    lock()
    from fallback_study import harness
    from score_table import summary
    import evidence_run as common
    from unittest.mock import patch

    roster,panel = fixed()
    inputs,seals={},{}
    for p in PLATFORMS:
        file=OUT/"predictions"/f"{p}.json"
        stamp=file.with_suffix(".seal.json")
        meta=read(stamp)
        assert meta["payload"]==digest(file) and not meta["labels_read"] and meta["n"]==192
        assert meta["lock"]==digest(OUT/"lock.json") and meta["formal_f"]==digest(FROZEN/"predictions"/f"{p}.seal.json")
        inputs[p]=read(file)
        seals[p]=digest(stamp)
        assert [r["uid"] for r in inputs[p]]==[r["uid"] for r in roster[p]["val"]]
    inv=read(TABLE/"inventory.json")
    f_patch.common.configure_features(False)
    scores={}
    with ProcessPoolExecutor(8,initializer=harness.init_worker) as pool:
        for p,rows in inputs.items():
            label=TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(label)==inv["labels"][f"{p}-val"]
            truth={r["uid"]:r["box"] for r in read(label)}
            scores[p]=list(pool.map(eval_row,((p,r,v["frame"],truth[r["uid"]]) for r,v in zip(rows,roster[p]["val"],strict=True)),chunksize=8))
            write(OUT/"predictions"/f"{p}.scores.json",[dict(uid=r["uid"],**s) for r,s in zip(rows,scores[p],strict=True)])
    groups={p:[r["recording"] for r in roster[p]["val"]] for p in PLATFORMS}
    metrics={}
    for name in ("official","oriented"):
        dist={role:{a:{p:np.asarray([r[name][role][a] for r in scores[p]]) for p in PLATFORMS}
                    for a in ARMS} for role in ("final","oracle")}
        view={role:{a:common.group_summary(d) for a,d in arrays.items()} for role,arrays in dist.items()}
        view["regional_oracle"]=common.group_summary({p:np.asarray([r[name]["regional"] for r in scores[p]]) for p in PLATFORMS})
        comparisons={}
        for base,arms in (("TF0",("TF2",)),("TF1",("TF2",)),("TF2",("TF3","TF4"))):
            with patch.object(common,"NEW",arms):
                pairs=common.paired({"A":dist["final"][base],**{a:dist["final"][a] for a in arms}},groups)
            comparisons.update({f"{a}-{base}":limits for a,limits in pairs.items()})
        cross={}
        for source in PLATFORMS:
            for target in PLATFORMS:
                if target!=source:
                    cross[f"{source}->{target}"]=summary(np.asarray([r[name]["tf0_by_source"][source] for r in scores[target]]))
        view.update(paired=comparisons,tf0_transfer=cross)
        metrics[name]=view
    audit={}
    for p,rows in inputs.items():
        result=Counter()
        for r in rows:
            result.update({k:int(v) for k,v in r["stats"].items() if k!="route"})
        audit[p]=dict(routes=Counter(r["stats"]["route"] for r in rows),totals=result,
                      max_candidates=max(r["stats"]["candidates"] for r in rows),
                      matched_oracle_regions=sum(x["oracle_match"] for x in scores[p]),
                      oracle_switches=sum(x["oracle_switch"] for x in scores[p]))
    result=OUT/"results.json"
    write(result,dict(metrics=metrics,audit=audit,panel=panel,new_vlm_calls=0,training_steps=0,trainable_parameters=0))
    write(OUT/"release-seal.json",dict(result=digest(result),lock=digest(OUT/"lock.json"),predictions=seals))
    print({a:metrics["official"]["final"][a]["pooled"] for a in ARMS},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("build","score"))
    ap.add_argument("--workers",type=int,default=12)
    args=ap.parse_args()
    if args.stage=="build":
        build(args.workers)
    else:
        score()
