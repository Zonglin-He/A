"""Generate blind target pools and fit matched source-only ranking heads."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from mask_geometry import ARM_POOLS, HERE, OUT, PATCH_OUT, PLATFORMS, TABLE, MaskEvidence, model_mask
from panel import digest, fixed, read, write
from patch_geometry import PatchEvidence, grid_for, visual_manifest
import patch_study as old

common = old.common
FIELDS = old.FIELDS
SETTINGS = (*PLATFORMS, "union")
GRID = {}


def lock():
    _, panel_seal = fixed()
    past = PATCH_OUT / "release-seal.json"
    release = read(past)
    assert release["result"] == digest(PATCH_OUT / "results.json")
    assert release["lock"] == digest(PATCH_OUT / "lock.json")
    folder = OUT / "masks"
    mask_seal = read(folder / "seal.json")
    assert not mask_seal["labels_read"]
    assert mask_seal["pins"]["panel"] == digest(PATCH_OUT / "panel-seal.json")
    assert mask_seal["pins"]["source"] == digest(HERE / "read_masks.py")
    assert mask_seal["pins"]["protocol"] == digest(HERE / "PROTOCOL.json")
    assert mask_seal["summary"]["target"]["n"] == sum(sum(v.values()) for v in panel_seal["counts"].values())
    value = dict(prior=digest(past), masks=digest(folder / "seal.json"),
                 panel=digest(PATCH_OUT / "panel-seal.json"),
                 code={p.name:digest(p) for p in (Path(__file__), HERE/"mask_geometry.py", HERE/"PROTOCOL.json")})
    path = OUT / "lock.json"
    if path.exists():
        assert read(path) == value
    else:
        write(path, value)
    return value


def masks_manifest():
    folder = OUT / "masks"
    seal = read(folder / "seal.json")
    masks = {"target":{}, "ground":{}}
    for name, checksum in seal["stamps"].items():
        stamp = folder / name
        assert digest(stamp) == checksum
        value = read(stamp)
        records = masks[name.split("-")[0]]
        assert value["pins"] == seal["pins"] and not records.keys() & value["records"].keys()
        records.update(value["records"])
    assert {k:len(v) for k,v in masks.items()} == {k:v["n"] for k,v in seal["summary"].items()}
    return masks


def initialize(source, grids):
    global GRID
    GRID = grids
    common.matched.lean_base.prev.width.parent.initialize_bank(source)


def prepare(arm, frame, reply, grid, masks, truth=None, shift=0.):
    start = perf_counter()
    target, ground = masks
    new = MaskEvidence(frame, grid, arm, target=target, ground=ground if arm != "G2" else None, shift=shift)
    boxes, case, route, counts, _ = new.hypothesis(reply)
    if arm == "G3":
        applied = new.mask_ground_used
    else:
        applied = route == "physical"
    row = dict(route=route, counters=counts, associated=new.associated, applied=applied,
               ground_used=new.mask_ground_used, target_mask=target is not None, ground_mask=ground is not None)
    if applied or truth is not None:
        evidence = new
        if not applied:
            evidence = PatchEvidence(frame, grid, semantic_ground=True, shift=shift)
            boxes, case, route, counts, _ = evidence.generate(reply, "F5")
            row.update(route=route, counters=counts)
        data = common.encode(boxes, case, truth)
        extra = grid.descriptors(case, boxes)
        data = (np.concatenate((data[0], extra), axis=-1), *data[1:])
        row["boxes"] = boxes
        if truth is None:
            row["support"] = [points.tolist() for points in evidence.project_regions()]
    else:
        data = None
    row["geometry_s"] = perf_counter() - start
    return row, data


def target_worker(job):
    r, reply, masks, original, archived = job
    frame = r["frame"]
    grid = grid_for(frame["rgb_sha"], GRID[frame["rgb_sha"]])
    binary = tuple(model_mask(masks, k) for k in ("target","ground"))
    result = {}
    for arm in ARM_POOLS:
        row, data = prepare(arm, frame, reply, grid, binary)
        if not row["applied"]:
            row.update({k:original[k] for k in ("boxes","support","route","counters")})
            data = archived
        result[arm] = row, data
    return result


def source_worker(job):
    from cray_simple import geometry as g
    from features import train_case

    r, reply, label, masks = job
    target = torch.as_tensor(label[:7], dtype=torch.float64)
    frame = r["frame"]
    grid = grid_for(frame["rgb_sha"], GRID[frame["rgb_sha"]])
    binary = tuple(model_mask(masks, k) for k in ("target","ground"))
    terrain = g.regions.terrain
    views = []

    def collect(f, answer, shift=0.):
        def shifted(points):
            plane = np.asarray(terrain(points)).copy()
            plane[2] += shift
            return plane
        with patch.object(g.regions, "terrain", shifted if shift else terrain):
            views.append(prepare("G4", f, answer, grid, binary, target, shift))
        return [None], "unused", common.archive.empty()

    with patch("features.candidate_view", collect):
        metadata = train_case((r, reply, label))
    return {"G4":[(dict(info, **row), arrays) for (info,_),(row,arrays) in
                  zip(metadata,views,strict=True)]}


def archived_target(p):
    payload = PATCH_OUT / "predictions" / f"{p}.json"
    seal = payload.with_suffix(".seal.json")
    assert read(PATCH_OUT / "release-seal.json")["predictions"][p] == digest(seal)
    value = read(seal)
    assert value["payload"] == digest(payload) and not value["labels_read"] and value["n"] == 192
    return read(payload)


def bank_paths(p, split):
    folder = OUT / "banks"
    folder.mkdir(exist_ok=True)
    return (folder/f"{p}-{split}.seal.json", folder/f"{p}-{split}.npz", folder/f"{p}-{split}.json.gz")


def load_bank(p, split):
    seal, data, meta = bank_paths(p, split)
    s = read(seal)
    assert s["lock"] == digest(OUT / "lock.json") and not s["target_labels_read"]
    assert (s["data"],s["meta"]) == (digest(data),digest(meta))
    with gzip.open(meta,"rt",encoding="utf-8") as f:
        metadata = json.load(f)
    with np.load(data,allow_pickle=False) as f:
        fields = dict(f)
    assert len(metadata["uids"]) == s["n"]
    return metadata, fields


def source_geometry_guard(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, Path)):
        return
    path = Path(os.path.abspath(os.fsdecode(args[0])))
    in_study = any(path.is_relative_to(root) for root in (OUT, TABLE, PATCH_OUT))
    if in_study and any(Path(part).stem.endswith("-val") or part == "predictions" for part in path.parts):
        raise PermissionError(f"Target data unavailable to source bank workers: {path}")


def banks(split, workers):
    lock()
    roster, _ = fixed()
    source = split == "train"
    if source:
        sys.addaudithook(source_geometry_guard)
    else:
        sys.addaudithook(common.blind)
    from qwen_cache import get_replies,input_key

    cache,_ = get_replies(tuple(f"{p}-{split}" for p in PLATFORMS))
    grids = visual_manifest()
    masks = masks_manifest()
    inv = read(TABLE / "inventory.json")
    for p in PLATFORMS:
        stamp, data, meta = bank_paths(p,split)
        if stamp.exists():
            load_bank(p,split)
            continue
        rows = roster[p]["train"] + roster[p]["calibration"] if source else roster[p]["val"]
        jobs=[]
        if source:
            path = TABLE / "labels-offline" / f"{p}-train.json"
            assert digest(path) == inv["labels"][f"{p}-train"]
            labels = {r["uid"]:r["box"] for r in read(path)}
        else:
            prior = archived_target(p)
            metadata, array = old.load_bank(p,"val")
            assert metadata["uids"] == [r["uid"] for r in rows] == [r["uid"] for r in prior]
            x = tuple(array[f"F6_{key}"] for key in FIELDS[:3])
        for i,r in enumerate(rows):
            f = r["frame"]
            key = r["uid"]
            pair = dict(target=masks["target"][key],ground=masks["ground"][f["rgb_sha"]])
            assert pair["target"]["image"] == pair["ground"]["image"] == f["rgb_sha"]
            job = r,cache[input_key(f)],pair
            if source:
                job = *job[:2],labels[key],pair
            else:
                job = *job,prior[i]["arms"]["F5"],tuple(v[i].copy() for v in x)
            jobs.append(job)
        with ProcessPoolExecutor(workers, initializer=initialize, initargs=(source,grids)) as pool:
            results = list(pool.map(source_worker if source else target_worker,jobs,chunksize=2))
        tensors, payload = {}, {}
        for arm in ("G4",) if source else ARM_POOLS:
            views = (item for group in results for item in group[arm]) if source else (group[arm] for group in results)
            metadata, views = zip(*views,strict=True)
            payload[arm] = metadata
            for key, values in zip(FIELDS if source else FIELDS[:3],zip(*views,strict=True),strict=True):
                tensors[f"{arm}_{key}"] = np.stack(values)
        with data.with_suffix(".tmp").open("wb") as f:
            np.savez(f,**tensors)
        data.with_suffix(".tmp").replace(data)
        with gzip.open(meta.with_suffix(".tmp"),"wt",encoding="utf-8",compresslevel=4) as f:
            json.dump(dict(uids=[r["uid"] for r in rows],arms=payload),f,separators=(",",":"),allow_nan=False)
        meta.with_suffix(".tmp").replace(meta)
        write(stamp,dict(lock=digest(OUT/"lock.json"),data=digest(data),meta=digest(meta),n=len(rows),
                         source_labels=source,target_labels_read=False))
        print("Sealed",p,split,len(rows),flush=True)


def sources(setting):
    return PLATFORMS if setting == "union" else (setting,)


def weight_loc(arm, setting):
    if arm == "G0" and setting == "union":
        return PATCH_OUT / "models" / "F6"
    return OUT / "models" / f"{arm}-{setting}"


def model_pin(arm, setting):
    if arm == "G0":
        bank = {p:digest(PATCH_OUT/"banks"/f"{p}-train.seal.json") for p in sources(setting)}
        return dict(arm=arm,source=setting,banks=bank,tau=.025,fit_code=digest(Path(__file__)))
    bank = {p:digest(bank_paths(p,"train")[0]) for p in sources(setting)}
    return dict(arm=arm,source=setting,banks=bank,tau=.025,lock=digest(OUT/"lock.json"))


def verify_model(arm, setting):
    directory = weight_loc(arm,setting)
    stamp = directory/"seal.json"
    meta = read(stamp)
    pins = old.model_pin("F6") if arm == "G0" and setting == "union" else model_pin(arm,setting)
    assert meta["pins"] == pins and meta["steps"] == 1536
    assert meta["presentations"] == dict.fromkeys(sources(setting),147456//len(sources(setting)))
    assert meta["checkpoint"] == digest(directory/"model.safetensors")
    return digest(stamp)


def collect_train_data(arm, p):
    load = old.load_bank if arm == "G0" else load_bank
    index = "F6" if arm == "G0" else "G4"
    meta, array = load(p,"train")
    ids = meta["arms"][index]
    fit = [i for i,row in enumerate(ids) if row["role"] == "train"]
    cal = [i for i,row in enumerate(ids) if row["role"] == "calibration" and row["mode"] > 0]
    assert len(fit) == 960 and len(cal) == 256
    assert not {ids[i]["recording"] for i in fit} & {ids[i]["recording"] for i in cal}
    return (tuple(torch.as_tensor(array[f"{index}_{k}"],device="cuda") for k in FIELDS), np.array(fit), np.array(cal),
            dict(fit_views=len(fit),calibration_views=len(cal),source_views=len(ids)))


def train(arm):
    if arm == "G5":
        lock()
    from fallback_study import trainer, harness
    from train_lean import archived_protocol

    trainer.install_source_guard(OUT,PATCH_OUT,TABLE)
    common.configure_features(False)
    import extent_core
    import patch_fit

    patch_fit.verify()
    extended = old.extension()
    with patch.object(trainer,"protocol",lambda:dict(archived_protocol(),utility_temperature=.025)), \
         patch.object(extent_core,"ExtentRanker",extended):
        for setting in SETTINGS:
            if arm != "G0" or setting != "union":
                data = {p:collect_train_data(arm,p) for p in sources(setting)}
                patch_fit.fit(weight_loc(arm,setting),data,model_pin(arm,setting),harness.soft_ce)
            verify_model(arm,setting)


def predict():
    lock()
    sys.addaudithook(common.blind)
    from fallback_study import harness

    common.configure_features(False)
    torch.set_float32_matmul_precision("high")
    receipts = {}
    models = {}
    for arm in ("G0","G5"):
        for setting in SETTINGS:
            a = f"{arm}-{setting}"
            receipts[a] = verify_model(arm,setting)
            net = old.extension()().cuda().eval()
            net.load_state_dict(load_file(weight_loc(arm,setting)/"model.safetensors"))
            models[a] = net
    dest = OUT/"predictions"
    dest.mkdir(exist_ok=True)
    for p in PLATFORMS:
        metadata, arrays = load_bank(p,"val")
        historical, hx = old.load_bank(p,"val")
        prior = archived_target(p)
        assert metadata["uids"] == historical["uids"] == [r["uid"] for r in prior]
        def choose(model, table, prefix):
            data = tuple(torch.as_tensor(table[f"{prefix}_{k}"],device="cuda") for k in FIELDS[:3])
            return harness.choose(models[model],data,"argmax")
        selected = {f"G0-{s}":choose(f"G0-{s}",hx,"F6") for s in SETTINGS}
        selected.update({f"G5-{s}":choose(f"G5-{s}",arrays,"G4") for s in SETTINGS})
        selected.update({a:choose("G0-union",arrays,a) for a in ARM_POOLS})
        rows = []
        for i, uid in enumerate(metadata["uids"]):
            candidates = {a:metadata["arms"][a][i] for a in ARM_POOLS}
            candidates["G0"] = prior[i]["arms"]["F5"]
            indices = {k:int(v[i]) for k,v in selected.items()}
            assert indices["G0-union"] == prior[i]["selected"]["F6"]["matched"]
            for arm in ARM_POOLS:
                if not candidates[arm]["applied"]:
                    assert indices[arm] == indices["G0-union"] and candidates[arm]["boxes"] == candidates["G0"]["boxes"]
            rows.append(dict(uid=uid,suffix=prior[i]["suffix"],candidates=candidates,selected=indices))
        payload = dest/f"{p}.json"
        write(payload,rows)
        write(payload.with_suffix(".seal.json"),dict(n=len(rows),payload=digest(payload),models=receipts,
              bank=digest(bank_paths(p,"val")[0]),lock=digest(OUT/"lock.json"),labels_read=False))
        print("Sealed target predictions",p,len(rows),flush=True)


def eval_row(job):
    from metrics import ious,box_geometry
    from run import EVALUATOR

    p,r,truth = job
    center,half,axis,_ = box_geometry(truth[:7])
    unique = {}
    mapping = {a:[unique.setdefault(None if b is None else tuple(b),len(unique)) for b in v["boxes"]]
               for a,v in r["candidates"].items()}
    scores = ious(truth,{j:b for b,j in unique.items()},p,r["suffix"],EVALUATOR)
    output = {}
    for metric, vals in scores.items():
        output[metric] = {f"{a}-oracle":max(vals[j] for j in m) for a,m in mapping.items()}
        for key,j in r["selected"].items():
            arm = "G4" if key.startswith("G5-") else key.split("-")[0]
            output[metric][key] = vals[mapping[arm][j]]
    def overlap(support):
        if not support:return 0.
        xyz = np.asarray(support,float)
        return float((abs((xyz-center)@axis)<=half+1e-8).all(1).mean())
    output["membership_proxy"] = {a:max(map(overlap,v["support"]),default=0.) for a,v in r["candidates"].items()}
    return output


def score():
    lock()
    from fallback_study import harness
    from score_table import summary
    from panel import fixed

    roster, panel = fixed()
    common.configure_features(False)
    inputs, seals = {}, {}
    model_seals = {f"{a}-{s}":verify_model(a,s) for a in ("G0","G5") for s in SETTINGS}
    for p in PLATFORMS:
        payload = OUT/"predictions"/f"{p}.json"
        stamp = payload.with_suffix(".seal.json")
        seal = read(stamp)
        assert seal["payload"] == digest(payload) and seal["models"] == model_seals and not seal["labels_read"]
        assert seal["lock"] == digest(OUT/"lock.json") and seal["bank"] == digest(bank_paths(p,"val")[0])
        inputs[p] = read(payload)
        seals[p] = digest(stamp)
        assert seal["n"] == len(inputs[p]) == 192
        assert [r["uid"] for r in inputs[p]] == [r["uid"] for r in roster[p]["val"]]
    inv = read(TABLE/"inventory.json")
    scores = {}
    with ProcessPoolExecutor(8,initializer=harness.init_worker) as pool:
        for p,rows in inputs.items():
            label = TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(label) == inv["labels"][f"{p}-val"]
            truth = {r["uid"]:r["box"] for r in read(label)}
            scores[p] = list(pool.map(eval_row,((p,r,truth[r["uid"]]) for r in rows),chunksize=12))
            write(OUT/"predictions"/f"{p}.scores.json",[dict(uid=r["uid"],**s) for r,s in zip(rows,scores[p],strict=True)])
    groups = {p:[r["recording"] for r in roster[p]["val"]] for p in PLATFORMS}
    fields = list(scores[PLATFORMS[0]][0]["official"])
    matrix = {m:{a:{p:np.array([r[m][a] for r in scores[p]]) for p in PLATFORMS} for a in fields}
              for m in ("official","oriented")}
    metrics = {m:{a:common.group_summary(v) for a,v in b.items()} for m,b in matrix.items()}
    cross = {}
    for m in matrix:
        cross[m] = {}
        for a in ("G0","G5"):
            cells = {f"{s}->{p}":summary(matrix[m][f"{a}-{s}"][p]) for s in PLATFORMS for p in PLATFORMS if p != s}
            cross[m][a] = dict(directions=cells,macro={k:float(np.mean([c[k] for c in cells.values()]))
                                                      for k in ("acc25","acc50","miou")})
    pairs = {}
    for base,arms in (("G0-union",(*ARM_POOLS,"G5-union")),("G4",("G5-union",)),("G0-oracle",tuple(f"{a}-oracle" for a in ARM_POOLS))):
        with patch.object(common,"NEW",arms):
            intervals = common.paired(dict(A=matrix["official"][base],**{a:matrix["official"][a] for a in arms}),groups)
        pairs.update({f"{a} minus {base}":intervals[a] for a in arms})
    audit, timings = {}, {}
    for p,rows in inputs.items():
        audit[p], timings[p] = {}, {}
        for a in ARM_POOLS:
            case = [r["candidates"][a] for r in rows]
            counts = np.asarray([len(r["boxes"]) for r in case])
            active = np.asarray([r["applied"] for r in case],dtype=bool)
            audit[p][a] = dict(applied=int(active.sum()),ground_used=sum(r["ground_used"] for r in case),
                               associated=int(sum(r["associated"] for r in case)),
                               routes=dict(Counter(r["route"] for r in case)),average_candidates=float(counts.mean()),
                               membership_proxy=float(np.mean([r["membership_proxy"][a]>=.5 for r in scores[p]])),
                               g0_membership_proxy=float(np.mean([r["membership_proxy"]["G0"]>=.5 for r in scores[p]])))
            wall = [r["geometry_s"] for r in case]
            timings[p][a] = dict(parallel_wall_median_ms=float(1000*np.median(wall)),
                                 parallel_wall_p90_ms=float(1000*np.quantile(wall,.9)))
    value = dict(panel=panel,metrics=metrics,strict_cross=cross,paired=pairs,audit=audit,timing=timings,
                 model_seals=model_seals,prediction_seals=seals,segmentation=read(OUT/"masks/seal.json")["summary"])
    path = OUT/"results.json"
    write(path,value)
    write(OUT/"release-seal.json",dict(result=digest(path),masks=digest(OUT/"masks/seal.json"),predictions=seals,
                                     lock=digest(OUT/"lock.json")))
    print({a:metrics["official"][a]["pooled"] for a in ("G0-union",*ARM_POOLS,"G5-union")},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train-banks","val-banks","fit-g0","fit-g5","predict","score"))
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    if args.phase.endswith("-banks"):
        banks(args.phase.split("-")[0],args.workers)
    elif args.phase.startswith("fit-"):
        train(args.phase[-2:].upper())
    elif args.phase == "predict":
        predict()
    else:
        score()
