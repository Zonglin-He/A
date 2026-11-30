"""Run a paired, no-training D3 semantic-ground ablation on full 3EED Val."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_tf2_depth_only_20261130"))
import experiment as d2

from depth_entry import LocalEvidence, LocalGroundHeight, choose, fallback, prepare
from ground_polygons import BATCH, MAX_TOKENS, PROMPT, consume, generate, rasterize
from polygon_layout import decode

base = d2.base
previous = d2.previous
RUN = base.WORK / "runs/3eed-tf2-semantic-ground-20261130"
PLATFORMS = base.PLATFORMS
MASKS = {}
EARLY_ACQUISITION_PLAN = "491df6ca7b288b7506afcc966ab1859be6c54922fc21838bf8f2a989ac57931c"


def provenance():
    base.source_paths(base.WORK / "assets/upstream-3eed")
    tf_lock = base.locked()
    parent, release = base.checked_release(d2.RUN, "result")
    assert base.read(d2.RUN / "lock.json") == d2.lock()
    pins = tf_lock["patch"]["pins"]
    files = ("run.py", "ground_polygons.py", "polygon_layout.py", "PROTOCOL.json")
    return dict(depth_only_release=release, d2_seals=parent["predictions"],
                qwen=tf_lock["qwen"]["plan"], inventory=tf_lock["inventory"],
                model={k: pins[k] for k in ("revision", "config", "processor")},
                code={f: base.digest(HERE / f) for f in files},
                generation=dict(prompt=PROMPT, batch=BATCH, max_new_tokens=MAX_TOKENS))


def plan_run():
    pins = provenance()
    rows, _ = base.roster()
    grid = d2.grids()
    images = {}
    for platform in ("drone", "quad", "waymo"):
        for r in rows[platform]:
            if not r["missing"]:
                f = r["frame"]
                key = f["rgb_sha"]
                v = grid[key]
                images.setdefault(key, [key, f["rgb"], v.size.tolist(), [v.h, v.w]])
    assert len(images) == len(grid)
    value = dict(pins=pins, images=list(images.values()), n=base.COUNTS, labels_read=False)
    path = RUN / "plan.json"
    RUN.mkdir(exist_ok=True)
    if path.exists():
        assert base.read(path) == value
    else:
        base.write(path, value)
    print("Locked D3", base.digest(path), "images", len(images), "queries", sum(base.COUNTS.values()), flush=True)
    return value


def locked():
    value = base.read(RUN / "plan.json")
    current = provenance()
    if base.digest(RUN / "plan.json") == EARLY_ACQUISITION_PLAN:
        # The initial acquisition cached the same raw answers before layout normalization.
        assert {k: v for k, v in current.items() if k != "code"} == {
            k: v for k, v in value["pins"].items() if k != "code"}
        assert current["code"]["ground_polygons.py"] == value["pins"]["code"]["ground_polygons.py"]
    else:
        assert current == value["pins"]
    return value


def analysis_pin(vision, *, create=False):
    path = RUN / "analysis-lock.json"
    expected = dict(provenance=provenance(), acquisition=base.digest(RUN / "plan.json"), vision=vision)
    if create and not path.exists():
        base.write(path, expected)
    assert base.read(path) == expected
    return base.digest(path)


class SemanticEvidence(LocalEvidence):
    """Supply a binary image mask for filtering and an unknown height for fitting."""

    def __init__(self, frame, grid, mask, window, raw):
        super().__init__(frame, grid)
        self.mask = mask
        self.window = window
        self.raw = raw
        self.removed = 0

    def ground_scene(self, spec, size):
        self.ground = LocalGroundHeight(np.empty((0, 3)), np.empty((0, 3)), None)
        return self.ground

    def foreground(self, xyz, ground, cut):
        uv = self.raw["uv"]
        codes = self.grid.indices(uv[self.g.inside(uv, self.window)])
        assert len(codes) == len(xyz)
        removed = self.mask[codes]
        self.audit["fg_sites"] += len(removed)
        self.removed += int(removed.sum())
        return ~removed


def init_masks(grids, masks):
    global MASKS
    d2.init_worker(grids)
    MASKS = masks


def predict(job):
    item, reply = job
    evidence = None
    if item["missing"]:
        out = fallback(None, "missing_input")
        image = None
    else:
        frame = item["frame"]
        image = frame["rgb_sha"]
        grid = d2.GRIDS[image]
        scene, span = prepare(frame, reply, grid)
        if scene is None:
            out = fallback(None, "missing_3d")
        else:
            mask = MASKS[image]
            evidence = SemanticEvidence(frame, grid, mask, scene.window, scene.evidence.raw)
            out = choose(replace(scene, evidence=evidence), span)
    out["removed"] = evidence.removed if evidence is not None else 0
    assert out["ground_fits"] == out["local_anchors"] == out["local_sites"] == 0
    assert 0 <= out["removed"] <= out["checked_sites"] and 0 <= out["candidate_count"] <= 2
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], image=image, D3=out)


def vision_cache(plan):
    members, stamps = consume(RUN, plan, base.digest, base.read, complete=True)
    path = RUN / "vision/seal.json"
    seal = base.read(path)
    assert seal["stamps"] == stamps
    assert not seal["labels_read"] and len(members) == seal["images"] == len(plan["images"])
    assert seal["plan"] == base.digest(RUN / "plan.json")
    normalized = {}
    for k, x in members.items():
        polygons, status = decode(x["raw"])
        normalized[k] = dict(x, polygons=polygons, status=status, raw_status=x["status"])
    return normalized, base.digest(path)


def reference(platform, pins):
    path = d2.RUN / "predictions" / f"{platform}.json"
    stamp = path.with_suffix(".seal.json")
    rec = base.read(stamp)
    assert not rec["labels_read"] and rec["payload"] == base.digest(path)
    assert base.digest(stamp) == pins["d2_seals"][platform]
    assert rec["n"] == base.COUNTS[platform]
    return base.read(path)


def build(workers):
    sys.addaudithook(base.blind)
    plan = locked()
    roster, _ = base.roster()
    replies, receipt = base.replies(roster)
    assert receipt == base.locked()["qwen"] and not any(receipt["absent"].values())
    from qwen_cache import input_key

    members, vision = vision_cache(plan)
    analysis = analysis_pin(vision, create=True)
    masks = {k: rasterize(x["polygons"], x["grid"]) for k, x in members.items()}
    dest = RUN / "predictions"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=init_masks, initargs=(d2.grids(), masks)) as pool:
        for p in ("drone", "quad", "waymo"):
            start = perf_counter()
            values = roster[p]
            args = ((r, None if r["missing"] else replies[input_key(r["frame"])]) for r in values)
            rows = list(pool.map(predict, args, chunksize=16))
            archived = reference(p, plan["pins"])
            for row, old in zip(rows, archived, strict=True):
                assert row["uid"] == old["uid"] and row["suffix"] == old["suffix"]
                row["D2"] = old["arms"]["D2"]
                assert row["D3"]["checked_sites"] == row["D2"]["checked_sites"]
            path = dest / f"{p}.json"
            base.write(path, rows)
            base.write(path.with_suffix(".seal.json"), dict(plan=base.digest(RUN / "plan.json"),
                       vision=vision, analysis=analysis, parent=plan["pins"]["d2_seals"][p], payload=base.digest(path),
                       n=len(rows), labels_read=False, geometry_seconds=perf_counter()-start))
            print("Sealed", p, len(rows), flush=True)


def score_row(job):
    from metrics import ious

    platform, row, truth = job
    boxes = {arm: row[arm]["box"] for arm in ("D2", "D3")}
    return dict(uid=row["uid"], **ious(truth, boxes, platform, row["suffix"], previous.EVALUATOR))


def audit(rows, members):
    r = [x["D3"] for x in rows]
    images = {x["image"] for x in rows if x["image"] is not None}
    return dict(unique_images=len(images), responses=Counter(members[i]["status"] for i in images),
                mean_patch_fraction=float(np.mean([rasterize(members[i]["polygons"], members[i]["grid"]).mean()
                                                    for i in images])),
                checked=sum(x["checked_sites"] for x in r), removed=sum(x["removed"] for x in r),
                queries_removed=sum(x["removed"] > 0 for x in r), routes=Counter(x["readout"] for x in r),
                d2_routes=Counter(x["D2"]["readout"] for x in rows),
                changed=sum(x["D2"]["box"] != x["D3"]["box"] for x in rows))


def score(workers):
    from score_table import summary

    plan = locked()
    members, vision = vision_cache(plan)
    analysis = analysis_pin(vision)
    roster, inv = base.roster()
    book, seals, data, counts = {}, {}, {}, {}
    for p in PLATFORMS:
        path = RUN / "predictions" / f"{p}.json"
        stamp = path.with_suffix(".seal.json")
        proof = base.read(stamp)
        assert not proof["labels_read"] and proof["payload"] == base.digest(path)
        assert proof["plan"] == base.digest(RUN / "plan.json") and proof["vision"] == vision
        assert proof["analysis"] == analysis
        assert proof["parent"] == plan["pins"]["d2_seals"][p] and proof["n"] == base.COUNTS[p]
        rows = base.read(path)
        assert [r["uid"] for r in rows] == [r["uid"] for r in roster[p]]
        data[p], seals[p], counts[p] = rows, base.digest(stamp), audit(rows, members)
    # Open target labels only after verifying all platform prediction seals.
    with ProcessPoolExecutor(workers, initializer=previous.init_eval) as ex:
        for p, rows in data.items():
            path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert inv["labels"][f"{p}-val"] == base.digest(path)
            truth = {x["uid"]: x["box"] for x in base.read(path)}
            assert truth.keys() == {r["uid"] for r in rows}
            book[p] = list(ex.map(score_row, ((p, r, truth[r["uid"]]) for r in rows), chunksize=32))
            base.write(RUN / "predictions" / f"{p}.scores.json", book[p])
            print("Scored", p, len(rows), flush=True)
    groups = {p: [x["recording"] for x in rs] for p, rs in roster.items()}
    metrics = {}
    old = base.read(d2.RUN / "results.json")["metrics"]
    for metric in ("official", "oriented"):
        arrays = {p: {a: np.array([r[metric][a] for r in book[p]]) for a in ("D2", "D3")} for p in PLATFORMS}
        platform = {a: {p: summary(v[a]) for p, v in arrays.items()} for a in ("D2", "D3")}
        assert platform["D2"] == old[metric]["platform"]["D2"]
        pools = {a: summary(np.concatenate([v[a] for v in arrays.values()])) for a in platform}
        assert pools["D2"] == old[metric]["pooled"]["D2"]
        macro = {a: {m: float(np.mean([v[m] for v in parts.values()])) for m in base.METRICS}
                 for a, parts in platform.items()}
        pairs = {p: {"TF2": v["D3"], "historical_F": v["D2"]} for p, v in arrays.items()}
        metrics[metric] = dict(platform=platform, pooled=pools, macro=macro, paired=previous.paired(pairs, groups))
    path = RUN / "results.json"
    base.write(path, dict(metrics=metrics, counts=counts, n=base.COUNTS, unique_images=len(members),
                          responses=Counter(x["status"] for x in members.values()),
                          acquisition_responses=Counter(x["raw_status"] for x in members.values()),
                          layout_recovered=sum(x["status"] == "ok" and x["raw_status"] != "ok"
                                               for x in members.values()),
                          recording_counts={p: len(set(r)) for p, r in groups.items()},
                          training_steps=0, additional_models=0,
                          geometry_seconds={p: base.read(RUN / "predictions" / f"{p}.seal.json")["geometry_seconds"]
                                            for p in PLATFORMS}))
    base.write(RUN / "release-seal.json", dict(result=base.digest(path), predictions=seals, vision=vision,
                                               plan=base.digest(RUN / "plan.json"), analysis=analysis))
    print(metrics["official"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "vision", "build", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase in ("plan", "vision"):
        sys.addaudithook(base.blind)
    if args.phase == "plan":
        plan_run()
    elif args.phase == "vision":
        generate(RUN, locked())
    else:
        {"build": build, "score": score}[args.phase](args.workers)
