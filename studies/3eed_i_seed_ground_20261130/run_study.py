"""Compare direct Qwen ground marks and geometric fallback with frozen F6 heads."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"3eed_h_patch_ground_20261130"))
import study as prior
from study import f_patch, previous, PATCH_OUT, PLATFORMS, TABLE, SETTINGS
from study import digest, fixed, grid_for, read, visual_manifest, write
from patch_geometry import PatchEvidence
from seed_ground import SeedEvidence

OUT = TABLE.parent/"3eed-i-seed-ground-20261130"
ARMS = ("I0","I1","I2")
FIELDS = previous.FIELDS[:3]
GRID = {}


def lock():
    h = prior.lock()
    release = prior.OUT/"release-seal.json"
    info = read(release)
    assert info["result"] == digest(prior.OUT/"results.json") and info["lock"] == digest(prior.OUT/"lock.json")
    source_tree = HERE.parent/"3eed_f_patch_evidence_20261130/visual_tree.py"
    value = dict(reference=digest(release),panel=h["panel"],qwen_plan=h["qwen_plan"],patch=h["patch"],
                 models=h["models"],visual_tree=digest(source_tree),
                 code={p:digest(HERE/p) for p in ("PROTOCOL.json","recovery_tree.py","seed_ground.py","run_study.py")})
    OUT.mkdir(exist_ok=True)
    path = OUT/"lock.json"
    if path.exists():
        assert value == read(path)
    else:
        write(path,value)
    return value


def initialize(grids):
    global GRID
    GRID = grids
    previous.initialize(False,grids)


def construct(job):
    row,reply = job
    frame = row["frame"]
    grid = grid_for(frame["rgb_sha"],GRID[frame["rgb_sha"]])
    new = SeedEvidence(frame,grid)
    controls = {"I1":new,"I2":PatchEvidence(frame,grid,semantic_ground=False)}
    results = {}
    for a,evidence in controls.items():
        boxes,case,route,_,_ = evidence.generate(reply,"F5")
        nodes,edges,valid = f_patch.common.encode(boxes,case)
        nodes = np.concatenate((nodes,grid.descriptors(case,boxes)),axis=-1)
        results[a] = dict(boxes=boxes,route=route),(nodes,edges,valid)
    if not new.audit["local_fg_sites"] and not new.audit["local_anchors"]:
        a,b = (results[k] for k in ("I1","I2"))
        assert a[0] == b[0],row["uid"]
        assert all(np.array_equal(x,y) for x,y in zip(a[1],b[1],strict=True)),row["uid"]
    return dict(uid=row["uid"],arms={a:r[0] for a,r in results.items()},audit=new.audit),{a:r[1] for a,r in results.items()}


def input_files(parent,p):
    return tuple(OUT/parent/f"{p}.{suffix}" for suffix in ("json","npz","seal.json"))


def build(workers):
    lock()
    sys.addaudithook(f_patch.common.blind)
    from qwen_cache import get_replies,input_key

    roster,_ = fixed()
    cache,_ = get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    grids = visual_manifest()
    (OUT/"banks").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=(grids,)) as pool:
        for p in PLATFORMS:
            val = roster[p]["val"]
            cases,features = zip(*pool.map(construct,((r,cache[input_key(r["frame"])]) for r in val),chunksize=4),strict=True)
            packed = {f"{a}_{k}":np.stack([v[a][i] for v in features]) for a in ARMS[1:] for i,k in enumerate(FIELDS)}
            rows,tensors,seal = input_files("banks",p)
            write(rows,cases)
            with tensors.with_suffix(".tmp").open("wb") as f:
                np.savez(f,**packed)
            tensors.with_suffix(".tmp").replace(tensors)
            write(seal,dict(lock=digest(OUT/"lock.json"),n=len(val),rows=digest(rows),tensors=digest(tensors),labels_read=False))
            print("Sealed candidate bank",p,len(val),sum(r["audit"]["local_anchors"]>0 for r in cases),flush=True)


def original(p):
    folder = prior.OUT/"predictions"
    payload = folder/f"{p}.json"
    seal = payload.with_suffix(".seal.json")
    assert read(prior.OUT/"release-seal.json")["predictions"][p] == digest(seal)
    proof = read(seal)
    assert proof["payload"] == digest(payload) and proof["n"] == 192 and not proof["labels_read"]
    return read(payload)


def bank(p):
    rows,tensors,seal = input_files("banks",p)
    value = read(seal)
    assert value["lock"] == digest(OUT/"lock.json") and not value["labels_read"]
    assert value["rows"] == digest(rows) and value["tensors"] == digest(tensors)
    cases = read(rows)
    assert len(cases) == value["n"] == 192
    with np.load(tensors,allow_pickle=False) as f:
        return cases,dict(f)


def predict():
    lock()
    sys.addaudithook(f_patch.common.blind)
    from fallback_study import harness

    f_patch.common.configure_features(False)
    torch.set_float32_matmul_precision("high")
    models = {}
    for setting in SETTINGS:
        net = f_patch.extension()().cuda().eval()
        net.load_state_dict(load_file(previous.weight_loc("G0",setting)/"model.safetensors"))
        models[setting] = net.requires_grad_(False)
    folder = OUT/"predictions"
    folder.mkdir(exist_ok=True)
    for p in PLATFORMS:
        cases,features = bank(p)
        archive = original(p)
        baseline,values = f_patch.load_bank(p,"val")
        assert baseline["uids"] == [r["uid"] for r in cases] == [r["uid"] for r in archive]
        arrays = {**features,**{f"I0_{k}":values["F6_"+k] for k in FIELDS}}
        selected = {}
        for a in ARMS:
            data = tuple(torch.as_tensor(arrays[f"{a}_{k}"],device="cuda") for k in FIELDS)
            selected[a] = {s:harness.choose(m,data,"argmax") for s,m in models.items()}
        payload = []
        for i,(row,base) in enumerate(zip(cases,archive,strict=True)):
            picks = {a:{s:int(v[i]) for s,v in selected[a].items()} for a in ARMS}
            assert picks["I0"] == base["choices"]["H0"]
            if not row["audit"]["local_fg_sites"] and not row["audit"]["local_anchors"]:
                assert picks["I1"] == picks["I2"]
            boxes = {"I0":base["boxes"]["H0"],**{a:r["boxes"] for a,r in row["arms"].items()}}
            payload.append(dict(uid=row["uid"],suffix=base["suffix"],boxes=boxes,choices=picks,
                                audit=row["audit"],routes={a:r["route"] for a,r in row["arms"].items()}))
        file = folder/f"{p}.json"
        write(file,payload)
        write(file.with_suffix(".seal.json"),dict(lock=digest(OUT/"lock.json"),n=len(payload),payload=digest(file),
              bank=digest(input_files("banks",p)[2]),labels_read=False))
        print("Sealed target predictions",p,len(payload),flush=True)


def compare(dist,groups):
    change = {f"H{i}":dist[a] for i,a in enumerate(ARMS)}
    return {k:{x.replace("H","I"):v for x,v in block.items()} for k,block in dict(
        union=prior.paired(change,groups,lambda _p:("union",),equal_platforms=False),
        oracle=prior.paired(change,groups,lambda _p:("oracle",),equal_platforms=False),
        cross=prior.paired(change,groups,lambda p:tuple(s for s in PLATFORMS if p!=s),equal_platforms=True)).items()}


def aggregate(scores,groups,summary):
    result = {}
    for metric in ("official","oriented"):
        dist = {a:{s:{p:np.asarray([r[metric][a][s] for r in scores[p]]) for p in PLATFORMS}
                   for s in ("oracle",*SETTINGS)} for a in ARMS}
        all_settings = {a:{s:f_patch.common.group_summary(v) for s,v in modes.items()} for a,modes in dist.items()}
        cross = {}
        for a in ARMS:
            cells = {f"{s}->{p}":summary(dist[a][s][p]) for s in PLATFORMS for p in PLATFORMS if p!=s}
            cross[a] = dict(directions=cells,macro={k:float(np.mean([c[k] for c in cells.values()])) for k in prior.METRICS})
        result[metric] = dict(by_source=all_settings,cross=cross,contrast=compare(dist,groups))
    return result


def assess_ground(rows):
    audit = [r["audit"] for r in rows]
    anchors = sum(r["anchors"] for r in audit)
    local = sum(r["local_anchors"] for r in audit)
    return dict(n=len(rows),attempted=sum(r["fg_sites"]>0 for r in audit),
                with_points=sum(r["points"]>0 for r in audit),minimum_points=sum(r["points"]>=5 for r in audit),
                with_foreground_local=sum(r["local_fg_sites"]>0 for r in audit),
                with_local_anchors=sum(r["local_anchors"]>0 for r in audit),anchors=anchors,local=local,
                plane_fits=sum(r["plane_fits"] for r in audit),
                no_plane_fit_among_attempted=sum(r["fg_sites"]>0 and not r["plane_fits"] for r in audit),
                fg_sites=sum(r["fg_sites"] for r in audit),local_fg_sites=sum(r["local_fg_sites"] for r in audit),
                routes={a:Counter(r["routes"][a] for r in rows) for a in ARMS[1:]},
                mean_ground_points=float(np.mean([r["points"] for r in audit])),
                mean_candidates={a:float(np.mean([len(r["boxes"][a]) for r in rows])) for a in ARMS})


def score():
    pins = lock()
    from fallback_study import harness
    from score_table import summary

    roster,panel = fixed()
    inputs,seals = {},{}
    for p in PLATFORMS:
        file = OUT/"predictions"/f"{p}.json"
        stamp = file.with_suffix(".seal.json")
        rec = read(stamp)
        assert rec["n"]==192 and rec["payload"]==digest(file) and not rec["labels_read"]
        assert rec["lock"]==digest(OUT/"lock.json") and rec["bank"]==digest(input_files("banks",p)[2])
        inputs[p] = read(file)
        seals[p] = digest(stamp)
        assert [r["uid"] for r in inputs[p]]==[r["uid"] for r in roster[p]["val"]]
    inv = read(TABLE/"inventory.json")
    f_patch.common.configure_features(False)
    scores = {}
    with ProcessPoolExecutor(8,initializer=harness.init_worker) as pool:
        for p,rows in inputs.items():
            label = TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(label)==inv["labels"][f"{p}-val"]
            gt = {r["uid"]:r["box"] for r in read(label)}
            scores[p] = list(pool.map(prior.score_row,((p,r,gt[r["uid"]]) for r in rows),chunksize=12))
            write(OUT/"predictions"/f"{p}.scores.json",[dict(uid=r["uid"],**s) for r,s in zip(rows,scores[p],strict=True)])
    groups = {p:[r["recording"] for r in roster[p]["val"]] for p in PLATFORMS}
    metrics = aggregate(scores,groups,summary)
    reference = read(prior.OUT/"results.json")
    for m in metrics:
        assert metrics[m]["by_source"]["I0"] == reference["metrics"][m]["by_source"]["H0"]
        assert metrics[m]["cross"]["I0"] == reference["metrics"][m]["cross"]["H0"]
    audit = {p:assess_ground(rows) for p,rows in inputs.items()}
    for p,rows in inputs.items():
        touched = [i for i,r in enumerate(rows) if r["audit"]["local_anchors"]]
        audit[p]["local_anchor_subset"] = {a:summary(np.asarray([scores[p][i]["official"][a]["union"] for i in touched]))
                                            for a in ARMS} if touched else {}
    result = OUT/"results.json"
    write(result,dict(metrics=metrics,panel=panel,models=pins["models"],audit=audit,new_checkpoints=0,new_vlm_calls=0))
    write(OUT/"release-seal.json",dict(result=digest(result),lock=digest(OUT/"lock.json"),predictions=seals))
    print({a:metrics["official"]["by_source"][a]["union"]["pooled"] for a in ARMS},flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("build","predict","score"))
    ap.add_argument("--workers",type=int,default=10)
    args = ap.parse_args()
    if args.stage=="build":
        build(args.workers)
    elif args.stage=="predict":
        predict()
    else:
        score()
