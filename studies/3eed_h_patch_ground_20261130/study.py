"""Evaluate one ground-fit intervention with four frozen F6 scoring heads."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_f_mask_evidence_20261130"))
import mask_study as previous
from mask_geometry import PATCH_OUT, PLATFORMS, TABLE
from panel import digest, fixed, read, write
from patch_geometry import grid_for, visual_manifest
import patch_study as f_patch
from patch_ground import PatchGroundEvidence

OUT = TABLE.parent / "3eed-h-patch-ground-20261130"
ARMS = ("H0", "H1", "H2")
SETTINGS = previous.SETTINGS
FIELDS = previous.FIELDS[:3]
REFERENCES = {"H0": "G0", "H2": "G3"}
METRICS = ("acc25", "acc50", "miou")
GRID = {}


def lock():
    _, panel = fixed()
    previous_lock = previous.OUT / "lock.json"
    previous_release = previous.OUT / "release-seal.json"
    release = read(previous_release)
    assert release["lock"] == digest(previous_lock)
    assert release["result"] == digest(previous.OUT / "results.json")
    assert read(previous_lock)["panel"] == digest(PATCH_OUT / "panel-seal.json")
    assert read(previous_lock)["prior"] == digest(PATCH_OUT / "release-seal.json")
    assert read(previous_lock)["masks"] == release["masks"]
    assert sum(v["val"] for v in panel["counts"].values()) == 576
    value = dict(panel=digest(PATCH_OUT / "panel-seal.json"),
                 qwen_plan=digest(TABLE / "qwen/plan.json"),
                 patch=digest(PATCH_OUT / "vision/seal.json"),
                 previous=digest(previous_release),
                 models={s:previous.verify_model("G0",s) for s in SETTINGS},
                 code={n:digest(HERE / n) for n in ("PROTOCOL.json","patch_ground.py","study.py")})
    OUT.mkdir(exist_ok=True)
    path = OUT / "lock.json"
    if path.exists():
        assert read(path) == value
    else:
        write(path,value)
    return value


def initialize(grids):
    global GRID
    GRID = grids
    previous.initialize(False, grids)


def h1_worker(job):
    row, reply = job
    frame = row["frame"]
    grid = grid_for(frame["rgb_sha"], GRID[frame["rgb_sha"]])
    start = perf_counter()
    evidence = PatchGroundEvidence(frame, grid)
    pool, case, route, _, _ = evidence.generate(reply, "F5")
    nodes, edges, valid = f_patch.common.encode(pool,case)
    nodes = np.concatenate((nodes,grid.descriptors(case,pool)),axis=-1)
    return dict(boxes=pool, route=route, applied=evidence.ground_used_h1,
                patch_fraction=evidence.patch_fraction,low_cells=evidence.projected_cell_support,
                geometry_s=perf_counter()-start), (nodes, edges, valid)


def reference(p, pins):
    parent = previous.OUT / "predictions" / f"{p}.json"
    stamp = parent.with_suffix(".seal.json")
    index = read(previous.OUT / "release-seal.json")["predictions"]
    assert digest(stamp) == index[p]
    proof = read(stamp)
    assert not proof["labels_read"] and proof["payload"] == digest(parent) and proof["n"] == 192
    assert all(proof["models"][f"G0-{s}"] == pins["models"][s] for s in SETTINGS)
    meta0, bank0 = f_patch.load_bank(p,"val")
    meta2, bank2 = previous.load_bank(p,"val")
    assert proof["bank"] == digest(previous.bank_paths(p,"val")[0])
    rows = read(parent)
    assert meta0["uids"] == meta2["uids"] == [r["uid"] for r in rows]
    features = {"H0":tuple(bank0["F6_"+key] for key in FIELDS),
                "H2":tuple(bank2["G3_"+key] for key in FIELDS)}
    return rows,features


def predict(workers):
    pins = lock()
    sys.addaudithook(f_patch.common.blind)
    from qwen_cache import get_replies,input_key
    from fallback_study import harness

    roster, _ = fixed()
    cache, _ = get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    grids = visual_manifest()
    f_patch.common.configure_features(False)
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    models = {}
    for s in SETTINGS:
        model = f_patch.extension()().to(device).eval()
        model.load_state_dict(load_file(previous.weight_loc("G0",s)/"model.safetensors"))
        model.requires_grad_(False)
        models[s] = model

    dest = OUT/"predictions"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=(grids,)) as workers:
        for p in PLATFORMS:
            refs, features = reference(p,pins)
            val = roster[p]["val"]
            assert [r["uid"] for r in val] == [r["uid"] for r in refs]
            jobs = ((r,cache[input_key(r["frame"])]) for r in val)
            rows1, tensors = zip(*workers.map(h1_worker,jobs,chunksize=4),strict=True)
            features["H1"] = tuple(np.stack(v) for v in zip(*tensors,strict=True))
            picks = {}
            for arm,values in features.items():
                data = tuple(torch.as_tensor(a,device=device) for a in values)
                picks[arm] = {s:harness.choose(m,data,"argmax") for s,m in models.items()}
            payload = []
            for i, (original,new) in enumerate(zip(refs,rows1,strict=True)):
                boxes = {arm:original["candidates"][ref]["boxes"] for arm,ref in REFERENCES.items()}
                boxes["H1"] = new["boxes"]
                choices = {a:{s:int(seq[i]) for s,seq in picks[a].items()} for a in ARMS}
                assert all(choices["H0"][s] == original["selected"][f"G0-{s}"] for s in SETTINGS)
                assert choices["H2"]["union"] == original["selected"]["G3"]
                if not new["applied"]:
                    assert new["boxes"] == boxes["H0"] and choices["H1"] == choices["H0"]
                payload.append(dict(uid=original["uid"],suffix=original["suffix"],boxes=boxes,choices=choices,
                                    h1={k:v for k,v in new.items() if k!="boxes"},
                                    h2_applied=original["candidates"]["G3"]["applied"]))
            path = dest/f"{p}.json"
            write(path,payload)
            write(path.with_suffix(".seal.json"),dict(lock=digest(OUT/"lock.json"),n=len(payload),payload=digest(path),
                                                      device=device,labels_read=False))
            print("Sealed",p,len(payload),sum(r["h1"]["applied"] for r in payload),flush=True)


def score_row(job):
    from metrics import ious
    from run import EVALUATOR

    p,r,truth = job
    unique = {}
    mapping = {a:[unique.setdefault(None if b is None else tuple(b),len(unique)) for b in boxes]
               for a,boxes in r["boxes"].items()}
    scored = ious(truth,{j:b for b,j in unique.items()},p,r["suffix"],EVALUATOR)
    return {metric:{a:dict(oracle=max(values[j] for j in m),**{s:values[m[k]] for s,k in r["choices"][a].items()})
                    for a,m in mapping.items()} for metric,values in scored.items()}


def indicators(values):
    return np.stack([values>.25, values>.50, values],axis=-1)


def paired(matrix, groups, choices, *, equal_platforms):
    outputs = {}
    for a,b in (("H1","H0"),("H2","H0"),("H1","H2")):
        summaries,counts = [],[]
        for i,p in enumerate(PLATFORMS):
            options = choices(p)
            deltas = np.mean([indicators(matrix[a][s][p])-indicators(matrix[b][s][p])
                              for s in options],axis=0)
            _,ids = np.unique(groups[p],return_inverse=True)
            n = ids.max()+1
            selected = np.random.default_rng(20261130+i).integers(n,size=(10000,n))
            summaries.append(np.stack([np.bincount(ids,weights=column)[selected].sum(axis=1)
                                       for column in deltas.T],axis=-1))
            counts.append(np.bincount(ids)[selected].sum(axis=1,keepdims=True))
        boots = np.mean([s/c for s,c in zip(summaries,counts,strict=True)],axis=0) if equal_platforms else sum(summaries)/sum(counts)
        outputs[f"{a}-{b}"] = {metric:[float(v) for v in limits] for metric,limits in
                                zip(METRICS,np.quantile(100*boots,[.025,.975],axis=0).T,strict=True)}
    return outputs


def aggregate(scores, groups, summary):
    measures = {}
    for metric in ("official","oriented"):
        dist = {a:{s:{p:np.array([r[metric][a][s] for r in scores[p]]) for p in PLATFORMS}
                   for s in ("oracle",*SETTINGS)} for a in ARMS}
        union = {a:{s:f_patch.common.group_summary(v) for s,v in modes.items()} for a,modes in dist.items()}
        cross = {}
        for a in ARMS:
            cells = {f"{s}->{p}":summary(dist[a][s][p]) for s in PLATFORMS for p in PLATFORMS if p!=s}
            cross[a] = dict(directions=cells,macro={k:float(np.mean([r[k] for r in cells.values()])) for k in METRICS})
        contrast = dict(union=paired(dist,groups,lambda _p:("union",),equal_platforms=False),
                        oracle=paired(dist,groups,lambda _p:("oracle",),equal_platforms=False),
                        cross=paired(dist,groups,lambda p:tuple(s for s in PLATFORMS if s!=p),equal_platforms=True))
        measures[metric] = dict(by_source=union,cross=cross,contrast=contrast)
    return measures


def score():
    pins = lock()
    from fallback_study import harness
    from score_table import summary

    roster,panel = fixed()
    inputs,seals = {},{}
    for p in PLATFORMS:
        path = OUT/"predictions"/f"{p}.json"
        stamp = path.with_suffix(".seal.json")
        s = read(stamp)
        assert s["n"] == 192 and s["payload"] == digest(path)
        assert s["lock"] == digest(OUT/"lock.json") and not s["labels_read"]
        inputs[p] = read(path)
        seals[p] = digest(stamp)
        assert [r["uid"] for r in inputs[p]] == [r["uid"] for r in roster[p]["val"]]
    inv = read(TABLE/"inventory.json")
    f_patch.common.configure_features(False)
    scores,audit = {},{}
    with ProcessPoolExecutor(8,initializer=harness.init_worker) as pool:
        for p,rows in inputs.items():
            file = TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(file) == inv["labels"][f"{p}-val"]
            gt = {r["uid"]:r["box"] for r in read(file)}
            scores[p] = list(pool.map(score_row,((p,r,gt[r["uid"]]) for r in rows),chunksize=12))
            write(OUT/"predictions"/f"{p}.scores.json",[dict(uid=r["uid"],**s) for r,s in zip(rows,scores[p],strict=True)])
            active = [r["h1"] for r in rows if r["h1"]["applied"]]
            medians = {k:float(np.median([r[k] for r in active])) for k in ("patch_fraction","low_cells")} if active else {}
            audit[p] = dict(n=len(rows),h1_ground=len(active),h2_ground=sum(r["h2_applied"] for r in rows),
                            h1_marked=sum(r["h1"]["patch_fraction"] is not None for r in rows),medians=medians,
                            h1_routes=dict(Counter(r["h1"]["route"] for r in rows)),
                            avg_candidates={a:float(np.mean([len(r["boxes"][a]) for r in rows])) for a in ARMS})
    groups = {p:[r["recording"] for r in roster[p]["val"]] for p in PLATFORMS}
    measures = aggregate(scores,groups,summary)
    earlier = read(previous.OUT/"results.json")
    for metric in measures:
        prior = earlier["metrics"][metric]
        current = measures[metric]["by_source"]
        for p in PLATFORMS:
            for a,key in (("H0","G0-union"),("H2","G3")):
                assert current[a]["union"]["platform"][p] == prior[key]["platform"][p]
    payload = OUT/"results.json"
    write(payload,dict(panel=panel,metrics=measures,audit=audit,models=pins["models"],
                       previous=pins["previous"],new_checkpoints=0))
    write(OUT/"release-seal.json",dict(result=digest(payload),lock=digest(OUT/"lock.json"),predictions=seals))
    print({a:measures["official"]["by_source"][a]["union"]["pooled"] for a in ARMS},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("predict","score"))
    cli.add_argument("--workers",type=int,default=10)
    args = cli.parse_args()
    if args.command == "predict":
        predict(args.workers)
    else:
        score()
