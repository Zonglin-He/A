"""Evaluate paired point purity, recall and 3EED official accuracy after box sealing."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from semantic_regions import HERE, select
from semantic_panel import BASE, OUT, panels
from p3_predict import prepare, solve_p3
from run_p3 import OUT as FROZEN, archived, init_worker, one_iou
from panels import install_scoring_geometry, read_inputs, targets

ARMS = ("P3", "correct", "same-image wrong")


def predict_case(task):
    item, geometry, frozen, grids = task
    assert item["uid"] == geometry["uid"] == frozen["uid"]
    box = frozen["boxes"]["P3"]
    regions = geometry["regions"]
    selected = dict.fromkeys(ARMS, 0 if regions else None)
    boxes = dict.fromkeys(ARMS, box)
    if len(regions) >= 2:
        scene, world = prepare(item["frame"], item["answers"])
        grids = np.asarray(grids)
        fitted = {0: box}
        for arm, conditional in zip(ARMS[1:], grids[:2], strict=True):
            index, _ = select(regions, geometry["heights"], scene.uv, scene.size, conditional, grids[2])
            if index not in fitted:
                projected, _ = solve_p3(scene, world, np.asarray(regions[index]))
                fitted[index] = projected["1.0"]
            selected[arm] = index
            boxes[arm] = fitted[index]
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], boxes=boxes,
                selected=selected, regions=regions)


def build(workers):
    sys.addaudithook(BASE.blind)
    _, data = panels()
    source, _ = read_inputs()
    receipt = BASE.read(OUT / "visual-seal.json")
    assert not receipt["labels_read"] and receipt["panel_sha256"] == BASE.digest(OUT / "panel-seal.json")
    bank = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, pairs in data.items():
            visual = OUT / f"{p}.visual.json"
            assert receipt["payloads"][p] == BASE.digest(visual)
            items = {r["uid"]: r for r in source[p]}
            fixed = {r["uid"]: r for r in archived(FROZEN, f"{p}.predictions.json", "seal.json", None)}
            jobs = []
            for pair, fields in zip(pairs, BASE.read(visual), strict=True):
                assert pair["rgb_sha"] == fields["rgb_sha"]
                for i, r in enumerate(pair["queries"]):
                    fields_ordered = [fields["grids"][j] for j in (i, 1 - i, 2)]
                    jobs.append((items[r["uid"]], r, fixed[r["uid"]], fields_ordered))
            variants = list(pool.map(predict_case, jobs, chunksize=6))
            file = OUT / f"{p}.sealed.json"
            BASE.write(file, variants)
            bank[p] = BASE.digest(file)
            print(p, len(variants), "boxes sealed before labels", flush=True)
    BASE.write(OUT / "box-seal.json", dict(source=BASE.digest(OUT / "visual-seal.json"), payloads=bank,
                labels_read=False))


def inside(points, gt):
    from metrics import box_geometry

    c, half, axes, _ = box_geometry(gt[:7])
    return (np.abs((points - c) @ axes) <= half + 1e-8).all(axis=1)


def score_case(task):
    p, item, label, other, row, old = task
    assert item["uid"] == row["uid"] == old["uid"]
    gt = label["box"]
    compared = one_iou((p, row, gt))
    assert compared["official"]["P3"] == old["official"]["P3"]
    scene, world = prepare(item["frame"], item["answers"])
    roi_target = 0
    hits, counts = [], []
    if world is not None:
        roi = ((scene.uv >= scene.window[:2]) & (scene.uv <= scene.window[2:])).all(axis=1)
        is_target = inside(world, gt)
        roi_target = int(is_target[roi].sum())
        hits = [int(is_target[r].sum()) for r in row["regions"]]
        counts = [len(r) for r in row["regions"]]
    purity = {}
    recall = {}
    for arm, j in row["selected"].items():
        purity[arm] = None if j is None else hits[j] / counts[j]
        recall[arm] = None if roi_target == 0 else (0. if j is None else hits[j] / roi_target)
    return dict(uid=row["uid"], platform=p, recording=label["recording"],
                distinct=not np.allclose(gt[:7], other["box"][:7], atol=1e-5, rtol=0),
                ground_truth_in_roi=roi_target, roi_recoverable=bool(hits and max(hits) > hits[0]),
                regions=len(counts), selected=row["selected"], purity=purity, recall=recall, **compared)


def summarize(rows):
    result = dict(n=len(rows), eligible_target_recovery=sum(r["roi_recoverable"] for r in rows),
                  competitive=sum(r["regions"] >= 2 for r in rows),
                  correct_changes=sum(r["selected"]["correct"] != r["selected"]["P3"] for r in rows),
                  wrong_changes=sum(r["selected"]["same-image wrong"] != r["selected"]["P3"] for r in rows),
                  correct_wrong_disagree=sum(r["selected"]["correct"] != r["selected"]["same-image wrong"] for r in rows))
    if not rows:
        return result
    labels = {"purity": lambda r, a: r["purity"][a], "recall": lambda r, a: r["recall"][a],
              "acc50": lambda r, a: float(r["official"][a] > .5),
              "miou": lambda r, a: r["official"][a]}
    for name, metric in labels.items():
        used = [r for r in rows if all(metric(r, a) is not None for a in ARMS)]
        if not used:
            result[name] = {"n": 0}
            continue
        by_recording = defaultdict(list)
        for i, r in enumerate(used):
            by_recording[r["platform"], r["recording"]].append(i)
        blocks = list(by_recording.values())
        n = np.asarray([len(b) for b in blocks])
        samples = np.random.default_rng(20261130).integers(len(blocks), size=(5000, len(blocks)))

        def effect(d):
            per_recording = np.array([d[b].sum() for b in blocks])
            boot = 100 * per_recording[samples].sum(1) / n[samples].sum(1)
            return {"pp": 100 * float(d.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()}

        vals = {a: np.array([metric(r, a) for r in used]) for a in ARMS}
        result[name] = {"n": len(used), "recordings": len(blocks), "percent": {a: 100 * float(v.mean()) for a, v in vals.items()},
                        "correct_vs_p3": effect(vals["correct"] - vals["P3"]),
                        "correct_vs_wrong": effect(vals["correct"] - vals["same-image wrong"])}
    return result


def score(workers):
    seal, groups = panels()
    boxes = BASE.read(OUT / "box-seal.json")
    assert not boxes["labels_read"] and boxes["source"] == BASE.digest(OUT / "visual-seal.json")
    source, _ = read_inputs()
    install_scoring_geometry()
    results = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for platform, pairs in groups.items():
            file = OUT / f"{platform}.sealed.json"
            assert BASE.digest(file) == boxes["payloads"][platform]
            data = BASE.read(file)
            index = {r["uid"]: r for r in source[platform]}
            mapping = {q["uid"]: pair["queries"][1-i]["uid"] for pair in pairs for i, q in enumerate(pair["queries"])}
            labels = targets(platform, [index[r["uid"]] for r in data])
            old = {r["uid"]:r for r in BASE.read(FROZEN / f"{platform}.scored.json")}
            jobs = ((platform, index[r["uid"]], labels[r["uid"]], labels[mapping[r["uid"]]], r, old[r["uid"]])
                    for r in data)
            results[platform] = list(pool.map(score_case, jobs, chunksize=8))
            BASE.write(OUT / f"{platform}.scored.json", results[platform])
    results["3EED"] = [r for p in groups for r in results[p]]
    BASE.write(HERE / "results.json", dict(protocol=seal["plan"], panel_counts=seal["panels"],
        visual_receipt=BASE.read(OUT / "visual-seal.json"), prediction_seal=BASE.digest(OUT / "box-seal.json"),
        panels={p: {"same_gt_excluded":sum(not r["distinct"] for r in group),
                    "paired_distinct":summarize([r for r in group if r["distinct"]]),
                    "competitive_distinct":summarize([r for r in group if r["distinct"] and r["regions"] >= 2])}
                for p, group in results.items()}))
    print("Paired semantic geometry experiment complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
