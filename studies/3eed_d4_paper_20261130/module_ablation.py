"""Remove either complete D4 module and evaluate its contribution on the same queries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from core_ablation import RUN, base, d3, one_iou, plan, prepare, depth_regions, UngroundedEvidence

OUT = RUN / "module-ablation"
ARMS = ("D4", "all_roi", "no_amodal_fit")


def lock(*, create=False):
    parent_plan = plan()
    original = base.read(RUN / "core-seal.json")
    assert original["result"] == base.digest(RUN / "core-results.json")
    assert original["plan"] == base.digest(RUN / "plan.json")
    specification = dict(
        code=base.digest(Path(__file__)), registration=parent_plan["registration"],
        parent=base.digest(RUN / "core-seal.json"), prior=original["predictions"],
        arms=list(ARMS), queries=base.COUNTS,
        all_roi="Reuse sealed all-window returns with the same minimum support and amodal fitting",
        no_amodal_fit="Use D4-selected window. Set the native upright Qwen box center to the coordinate-wise median of its support in LiDAR space. Keep its dimensions and yaw.",
    )
    file = OUT / "plan.json"
    if create and not file.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        base.write(file, specification)
    assert base.read(file) == specification
    return specification


def predict_no_amodal_fit(task):
    row, replies = task
    frame = row["frame"]
    if row["missing"]:
        return row["uid"], None, False
    scene, span = prepare(frame, replies, None)
    if scene is None:
        return row["uid"], None, False
    if scene.window is None:
        return row["uid"], scene.fallback[0], False
    evidence = UngroundedEvidence(frame, None)
    evidence.raw = scene.evidence.raw
    scene = replace(scene, evidence=evidence)
    regions = depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
    if not regions:
        return row["uid"], scene.fallback[0], False
    points = evidence.g.rigid_xyz(regions[0].points, scene.raw_from_model)
    center = np.median(points, axis=0)
    box = scene.upright.copy()
    box[:3] = center
    return row["uid"], box.tolist(), True


def predict(workers):
    sys.addaudithook(base.blind)
    pins = lock(create=True)
    roster, _ = base.roster()
    replies, cached = base.replies(roster)
    assert cached == base.locked()["qwen"] and not any(cached["absent"].values())
    from qwen_cache import input_key

    with ProcessPoolExecutor(workers, initializer=d3.d2.init_worker, initargs=({},)) as pool:
        for platform, cases in roster.items():
            original = RUN / "predictions" / f"{platform}.json"
            stamp = original.with_suffix(".seal.json")
            assert base.digest(stamp) == pins["prior"][platform]
            proof = base.read(stamp)
            assert proof["payload"] == base.digest(original) and not proof["labels_read"]
            replies_for_platform = ((r, None if r["missing"] else replies[input_key(r["frame"])]) for r in cases)
            rows = []
            items = pool.map(predict_no_amodal_fit, replies_for_platform, chunksize=24)
            for (uid, removed_box, positioned), prior, case in zip(items, base.read(original), cases, strict=True):
                assert uid == prior["uid"] == case["uid"] and prior["suffix"] == case["frame"]["suffix"]
                boxes = {arm: prior["boxes"][arm] for arm in ARMS[:2]}
                native = prior["boxes"]["frozen_qwen"]
                if positioned:
                    assert removed_box[3:] == native[3:]
                else:
                    assert removed_box == boxes["D4"] == native
                boxes["no_amodal_fit"] = removed_box
                rows.append(dict(uid=uid, suffix=prior["suffix"], boxes=boxes, positioned=positioned))
            payload = OUT / f"{platform}.json"
            base.write(payload, rows)
            base.write(payload.with_suffix(".seal.json"),
                       dict(plan=base.digest(OUT / "plan.json"), payload=base.digest(payload),
                            queries=len(rows), labels_read=False))
            print("Sealed", platform, len(rows), flush=True)


def score(workers):
    from score_table import summary

    lock()
    roster, inventory = base.roster()
    data, seals = {}, {}
    for platform, cases in roster.items():
        path = OUT / f"{platform}.json"
        stamp = path.with_suffix(".seal.json")
        proof = base.read(stamp)
        assert not proof["labels_read"] and proof["queries"] == len(cases)
        assert proof["plan"] == base.digest(OUT / "plan.json") and proof["payload"] == base.digest(path)
        data[platform] = base.read(path)
        assert [r["uid"] for r in data[platform]] == [r["uid"] for r in cases]
        seals[platform] = base.digest(stamp)
    prior = base.read(RUN / "core-results.json")["metrics"]
    raw = {}
    # The entire prediction panel is sealed before opening labels.
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for platform, rows in data.items():
            path = base.TABLE / "labels-offline" / f"{platform}-val.json"
            assert inventory["labels"][f"{platform}-val"] == base.digest(path)
            truth = {x["uid"]: x["box"] for x in base.read(path)}
            assert truth.keys() == {r["uid"] for r in rows}
            tasks = ((platform, row, truth[row["uid"]]) for row in rows)
            raw[platform] = list(pool.map(one_iou, tasks, chunksize=32))
            earlier = base.read(RUN / "predictions" / f"{platform}.scores.json")
            for r, scored, old in zip(rows, raw[platform], earlier, strict=True):
                assert r["uid"] == old["uid"]
                for arm in ARMS[:2]:
                    assert all(scored[m][arm] == old[m][arm] for m in ("official", "oriented"))
            base.write(OUT / f"{platform}.scores.json",
                       [dict(uid=r["uid"], **s) for r, s in zip(rows, raw[platform], strict=True)])
    groups = {p: [r["recording"] for r in rows] for p, rows in roster.items()}
    result = {}
    for kind in ("official", "oriented"):
        values = {p: {a: np.array([r[kind][a] for r in rows]) for a in ARMS} for p, rows in raw.items()}
        pooled = {a: summary(np.concatenate([rows[a] for rows in values.values()])) for a in ARMS}
        assert all(pooled[a] == prior[kind]["pooled"][a] for a in ARMS[:2])
        intervals = {a: d3.previous.paired({p: {"TF2": v[a], "historical_F": v["D4"]}
                                          for p, v in values.items()}, groups) for a in ARMS[1:]}
        result[kind] = dict(
            pooled=pooled,
            platform={p: {a: summary(v[a]) for a in ARMS} for p, v in values.items()},
            paired=intervals,
        )
    dest = OUT / "results.json"
    base.write(dest, dict(metrics=result, queries=base.COUNTS,
                          median_center_queries={p: sum(r["positioned"] for r in rows) for p, rows in data.items()},
                          model_calls=0, training_steps=0))
    base.write(OUT / "release-seal.json", dict(plan=base.digest(OUT / "plan.json"),
                       result=base.digest(dest), predictions=seals))
    print(result["official"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    {"predict": predict, "score": score}[args.phase](args.workers)
