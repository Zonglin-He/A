"""Inventory all official annotations and independently cross-check the loader."""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from math import ceil
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from common import DATA, HERE, PLATFORMS, RUN, UPSTREAM, VIEWS, configure, digest, image_hash, key, read, write

LOADER = UPSTREAM/"src/joint_det_dataset.py"
ARCHIVE = DATA.parents[1]/"archives/3eed_dataset.zip"


def source_definitions():
    return ast.parse(LOADER.read_text())


def constants(syntax, names):
    return {v.targets[0].id: ast.literal_eval(v.value) for v in syntax.body if isinstance(v, ast.Assign)
            and isinstance(v.targets[0], ast.Name) and v.targets[0].id in names}


def audit_loader(syntax, dataset, split, rows, constants):
    """Execute the official roster routine, avoiding unused text-span tensor materialization."""
    import json
    import os
    from types import SimpleNamespace

    cls = next(v for v in syntax.body if isinstance(v, ast.ClassDef) and v.name == "Joint3DDataset")
    names = ("load_3eed_annos", "_format_caption", "_get_frame_paths")
    methods = [v for v in cls.body if isinstance(v, ast.FunctionDef) and v.name in names]
    module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
    fields = dict(json=json, os=os, re=re, tqdm=lambda seq, **_: seq,
                  torch=SimpleNamespace(tensor=lambda v, **_:v, long=None),
                  get_positive_map=lambda *args:None, **constants)
    exec(compile(module, str(LOADER), "exec"), fields)
    reader = type("OfficialRoster", (), {k: fields[k] for k in names})()
    reader.split, reader.data_path, reader.split_dir = split, str(DATA), str(UPSTREAM/"data/splits")
    reader.tokenizer = SimpleNamespace(batch_encode_plus=lambda *args, **kwargs:None)
    native = reader.load_3eed_annos(dataset=dataset)
    expected = Counter((a["scan_id"], a["utterance"]) for a in native)
    ours = Counter(("/".join((a["recording"], a["frame_dir"])), a["frame"]["text"]) for a in rows)
    assert expected == ours, (dataset, split, expected-ours, ours-expected)
    return len(native)


def inventory_frame(job):
    from crossplatform.round7.camera_projection import read_camera_allowlist

    platform, recording, path, split, synonyms, classes, role = job
    rgb = path/"image.jpg"
    point = path/("lidar.npy" if platform == "waymo" else "lidar.bin")
    metadata = path/"meta_info.json"
    if not metadata.is_file():
        raise FileNotFoundError(f"Official metadata missing: {metadata}")
    annotation = read(metadata)
    stats = Counter(annotation_slots=len(annotation["ground_info"]))
    missing = [r.name for r in (rgb, point) if not r.is_file()]
    fields = read_camera_allowlist(metadata)
    camera = RUN/"camera"/f"{key(platform,recording,path.name)[:24]}.json"
    write(camera, {k:np.asarray(v, float).tolist() for k,v in fields.items() if v is not None})
    suffix = int(path.name.rsplit("_", 1)[1]) if platform == "waymo" else 0
    rows, truth = [], []
    for slot, obj in enumerate(annotation["ground_info"]):
        caption = obj["caption"]
        category = obj["class"].lower()
        text = " " + " ".join(caption.replace(",", " ,").split()) + " "
        words = synonyms.get(category, [category])
        if not any(re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) for word in words):
            stats["official_synonym_rejected"] += 1
            continue
        assert category in classes
        box = np.asarray(obj["bbox_3d"], float)
        assert box.shape == ((7,) if platform == "waymo" else (9,)) and np.isfinite(box).all() and min(box[3:6]) > 0
        uid = key("table2-single", platform, recording, path.name, slot)[:24]
        identity = f"{platform}|{metadata.relative_to(DATA).as_posix()}|{slot}"
        from hashlib import sha256
        seed = int(sha256(("R97point|"+identity).encode()).hexdigest()[:16], 16)
        frame = dict(uid=uid, target=platform, text=caption, rgb=str(rgb), points=str(point), calibration=str(camera),
                     rgb_sha=image_hash(str(rgb)) if rgb.is_file() else None, suffix=suffix,
                     seed=seed, waymo_view=VIEWS[suffix])
        rows.append(dict(uid=uid, recording=recording, frame_dir=path.name, slot=slot,
                         platform=platform, split=split, role=role, missing=missing, frame=frame))
        truth.append(dict(uid=uid, box=box.tolist()))
        if missing:
            stats["missing_input_queries"] += 1
    stats["official_queries"] = len(rows)
    return rows, truth, stats


def main():
    configure()
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN/"camera").mkdir(exist_ok=True)
    syntax = source_definitions()
    specs = constants(syntax, ("WAYMO_SYNONYMS","M3ED_SYNONYMS","CLASS_MAPPINGS"))
    with ZipFile(ARCHIVE) as zip_file:
        members = {tuple(p.split("/")[:3]) for p in zip_file.namelist() if p.startswith("3eed_dataset/") and p.count("/")>=3}
    audit, manifest, labels = {}, {}, {}
    for platform in PLATFORMS:
        audits = audit[platform] = {}
        synonyms = specs["WAYMO_SYNONYMS" if platform == "waymo" else "M3ED_SYNONYMS"]
        observed = {}
        for split in ("train", "val"):
            split_file = UPSTREAM/"data/splits"/f"{platform}_{split}.txt"
            if (DATA/"splits"/split_file.name).is_file():
                assert digest(split_file) == digest(DATA/"splits"/split_file.name)
            names = split_file.read_text().splitlines()
            assert len(names) == len(set(names)) and all(x.strip() == x and x for x in names)
            present = [r for r in names if (DATA/platform/r).is_dir()]
            missing = sorted(set(names)-set(present))
            missing_archive = [n for n in missing if ("3eed_dataset", platform, n) not in members]
            assert missing == missing_archive
            observed[split] = set(names)
            fold = sorted(present, key=lambda r:key("table2-source-calibration-v1", platform, r))
            calibration = set(fold[:max(1,ceil(.20*len(fold)))]) if split == "train" else set()
            jobs = [(platform,r,path,split,synonyms,specs["CLASS_MAPPINGS"],
                     "calibration" if r in calibration else "train" if split == "train" else "target")
                    for r in present for path in sorted((DATA/platform/r).iterdir()) if path.is_dir()]
            with ThreadPoolExecutor(12) as workers:
                chunks = list(workers.map(inventory_frame, jobs))
            rows = list(chain.from_iterable(r for r,_,_ in chunks))
            truth = list(chain.from_iterable(t for _,t,_ in chunks))
            totals = sum((stats for _,_,stats in chunks), Counter())
            official = audit_loader(syntax, platform, split, rows, specs)
            assert official == totals["official_queries"] == len(rows)
            audits[split] = dict(split_sha=digest(split_file), official_recordings=len(names),
                                 published_recordings=len(present), missing=missing, frames=len(jobs),
                                 nonempty_recordings=len({r["recording"] for r in rows}),
                                 calibration_recordings=sorted(calibration), **totals)
            audits[split]["roles"] = dict(Counter(r["role"] for r in rows))
            name = f"{platform}-{split}"
            manifest[name], labels[name] = rows, truth
            print(name, audits[split], flush=True)
        assert not observed["train"] & observed["val"]
    for part, data in (("inputs",manifest),("labels-offline",labels)):
        (RUN/part).mkdir(exist_ok=True)
        for name,rows in data.items():
            write(RUN/part/f"{name}.json", rows)
    write(RUN/"inventory.json", dict(platforms=audit, loader_sha=digest(LOADER),
          inventory_code=digest(Path(__file__)), zip_sha=digest(ARCHIVE),
          inputs={name:digest(RUN/"inputs"/f"{name}.json") for name in manifest},
          labels={name:digest(RUN/"labels-offline"/f"{name}.json") for name in labels}))


if __name__ == "__main__":
    main()
