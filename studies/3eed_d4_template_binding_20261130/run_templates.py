"""Compare sparse full-3D template binding to the original D4 depth window."""
import argparse
from base64 import b64decode, b64encode
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from template_binding import MAX_SEEDS, MIN_SUPPORT, STEP_FRACTION, select_templates

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_viewpoint_anchor_20261130"))
from run_anchor import targets, metrics, center, stored_scores, subsets
from diagnose import (CORE, D4_REGISTRATION, Region, UngroundedEvidence, base, d3, depth_regions,
                      fit_region, init_worker, one_iou, prepare, validate_rows)

sys.path.insert(0, str(HERE.parent / "3eed_direct_physical_search_20261129"))
RUN = base.WORK / "runs/3eed-d4-template-binding-20261130"
ARMS = ("D4", "rank_windows", "crop_templates", "translate_templates")


def data():
    core = base.read(CORE / "core-seal.json")
    assert core["plan"] == base.digest(CORE / "plan.json")
    assert core["result"] == base.digest(CORE / "core-results.json")
    assert base.read(CORE / "plan.json")["registration"] == base.digest(D4_REGISTRATION)
    roster, inventory = base.roster()
    replies, cached = base.replies(roster)
    assert cached == base.locked()["qwen"] and not any(cached["absent"].values())
    protocol = dict(
        registration=base.digest(D4_REGISTRATION), d4_seal=base.digest(CORE / "core-seal.json"),
        inputs={p: inventory["inputs"][f"{p}-val"] for p in roster},
        labels={p: inventory["labels"][f"{p}-val"] for p in roster},
        code={f: base.digest(HERE / f) for f in ("run_templates.py", "template_binding.py")},
        direct_geometry=base.digest(HERE.parent / "3eed_direct_physical_search_20261129" / "search.py"),
        qwen=cached, arms=list(ARMS), max_seeds=MAX_SEEDS, min_support=MIN_SUPPORT,
        step_fraction=STEP_FRACTION, rotation="full Qwen x/y/z rotation in camera frame",
        centers="median in native local axes, at most six signed axial shifts per seed",
        score="fraction of all ROI returns in template * positive first-depth agreement over projected hits * 2D IoU",
        evidence="All valid calibrated ROI returns for membership and for the hit-conditioned depth score",
        tie="first seed by support count, then no offset then fixed offset order",
        fallback="Use D4 for missing templates or no eligible window",
    )
    RUN.mkdir(parents=True, exist_ok=True)
    lock = RUN / "protocol.json"
    if not lock.exists():
        base.write(lock, protocol)
    assert protocol == base.read(lock)
    predictions = {}
    for p, group in roster.items():
        f = CORE / "predictions" / f"{p}.json"
        stamp = f.with_suffix(".seal.json")
        assert core["predictions"][p] == base.digest(stamp)
        receipt = base.read(stamp)
        assert receipt["payload"] == base.digest(f) and receipt["labels_read"] is False
        predictions[p] = base.read(f)
        validate_rows(predictions[p], group)
    return roster, inventory, replies, predictions


def pack(mask):
    return b64encode(np.packbits(mask)).decode("ascii")


def unpack(value, n):
    return np.unpackbits(np.frombuffer(b64decode(value), dtype=np.uint8), count=n).astype(bool)


def bbox_scene(item, reply):
    scene, span = prepare(item["frame"], reply, None)
    if scene is None or scene.window is None:
        return scene, span, np.empty(0, dtype=int)
    evidence = UngroundedEvidence(item["frame"], None)
    evidence.raw = scene.evidence.raw
    scene = replace(scene, evidence=evidence)
    indices = np.flatnonzero(evidence.g.inside(scene.uv, scene.window))
    return scene, span, indices


def predict_row(task):
    from geometry import cook_rotation

    item, reply, frozen = task
    scene, span, ids = bbox_scene(item, reply)
    base_box = frozen["boxes"]["D4"]
    boxes = dict.fromkeys(ARMS, base_box)
    result = dict(uid=item["uid"], suffix=frozen["suffix"], boxes=boxes, roi=len(ids),
                  memberships={}, windows=[], cropped=[], proposals={}, trials=0, valid=0)
    if scene is None or len(ids) < MIN_SUPPORT:
        assert base_box == (None if scene is None else scene.fallback[0])
        return result
    windows = depth_regions(scene.evidence, scene.spec, scene.size, scene.window, span, MAX_SEEDS)
    if not windows:
        assert base_box == scene.fallback[0]
        return result
    assert fit_region(scene, windows[0])["box"] == base_box
    seed_indices = [np.searchsorted(ids, region.associated) for region in windows]
    mask = np.zeros((len(windows), len(ids)), dtype=bool)
    for i, idx in enumerate(seed_indices):
        mask[i, idx] = True
    result["windows"] = [pack(m) for m in mask]
    result["memberships"] = dict.fromkeys(ARMS, result["windows"][0])

    start = perf_counter()
    raw = np.asarray(reply["3d"]["value"], dtype=float)
    rays = scene.rays[ids]
    nominal, refined, by_seed, trials, valid = select_templates(rays, seed_indices, raw[3:6],
                                                                cook_rotation(raw), scene)
    result.update(trials=trials, valid=valid, search_seconds=perf_counter()-start)
    result["cropped"] = [pack(proposal.selection) for proposal in by_seed if proposal is not None]
    fitted = {result["windows"][0]: base_box}
    g = scene.evidence.g
    # D4 consumes each chosen region in increasing optical depth.
    order = np.argsort(rays[:, 2], kind="stable")
    for arm, proposal in zip(ARMS[1:], (nominal, nominal, refined), strict=True):
        if proposal is None:
            continue
        crop = proposal.selection
        selection = mask[proposal.seed] if arm == "rank_windows" else crop
        name = pack(selection)
        result["memberships"][arm] = name
        if name not in fitted:
            associated = ids[order[selection[order]]]
            points = g.rigid_xyz(scene.rays[associated], scene.evidence.raw["transform"])
            fitted[name] = fit_region(scene, Region(points, associated, float(len(associated))))["box"]
        boxes[arm] = fitted[name]
        result["proposals"][arm] = dict(
            seed=proposal.seed, move=proposal.move, fraction=proposal.support,
            ray=proposal.ray_agreement, image=proposal.image_iou, utility=proposal.utility,
            center=g.rigid_xyz(proposal.center, np.linalg.inv(scene.transform)).tolist(),
            added=int((selection & ~mask[proposal.seed]).sum()),
            removed=int((mask[proposal.seed] & ~selection).sum()),
        )
    return result


def scored_row(task):
    from evaluate import truth_membership

    p, item, reply, row, gt = task
    values = one_iou((p, row, gt))
    output = dict(uid=row["uid"], support={}, proposals=row["proposals"], roi=row["roi"], gt_roi=0,
                  k=len(row["windows"]), trials=row["trials"], valid=row["valid"],
                  search_seconds=row.get("search_seconds"), oracle={}, **values)
    vectors = {}
    for arm, box in row["boxes"].items():
        vectors[arm] = None if box is None else (np.asarray(box[:3])-gt[:3]).tolist()
    output["errors"] = vectors
    if row["memberships"]:
        scene, _, ids = bbox_scene(item, reply)
        assert len(ids) == row["roi"]
        target = truth_membership(scene, gt, ids)
        output["gt_roi"] = int(target.sum())

        def summarize_mask(value):
            chosen = unpack(value, len(ids))
            return int(chosen.sum()), int((chosen & target).sum())

        output["support"] = {a: summarize_mask(m) for a, m in row["memberships"].items()}
        first = unpack(row["windows"][0], len(ids))
        for a, m in row["memberships"].items():
            selection = unpack(m, len(ids))
            output["support"][a] += (int((target & selection & ~first).sum()),
                                     int((target & first & ~selection).sum()))
        output["oracle"] = {
            "window_best": max(summarize_mask(m)[1] for m in row["windows"]),
            "template_best": max((summarize_mask(m)[1] for m in row["cropped"]), default=0),
            "window_union": int((np.any([unpack(m, len(ids)) for m in row["windows"]], axis=0) & target).sum()),
            "template_union": (int((np.any([unpack(m, len(ids)) for m in row["cropped"]], axis=0) & target).sum())
                               if row["cropped"] else 0),
        }
    return output


def mean(items):
    v = list(items)
    return float(np.mean(v)) if v else None


def summarize(rows):
    active = [r for r in rows if r["support"]]
    visible = [r for r in active if r["gt_roi"]]
    missing = [r for r in visible if not r["support"]["D4"][1]]
    results = {}
    for a in ARMS:
        proposed = [r["proposals"][a] for r in active if a in r["proposals"]]
        errors = [r["errors"][a] for r in rows]
        matched = [(r["support"][a], r["support"]["D4"]) for r in visible]
        results[a] = dict(
            center=center(errors), precision=mean(r["support"][a][1] / r["support"][a][0] for r in active),
            recall=mean(r["support"][a][1] / r["gt_roi"] for r in visible),
            average_returns=mean(r["support"][a][0] for r in active),
            proposals=len(proposed), different_seed=sum(x["seed"] != 0 for x in proposed),
            translated=sum(x["move"] != 0 for x in proposed),
            mean_added=mean(x["added"] for x in proposed), mean_removed=mean(x["removed"] for x in proposed),
            better_gt_support=sum(x[1] > y[1] for x, y in matched),
            worse_gt_support=sum(x[1] < y[1] for x, y in matched),
            gt_added=sum(r["support"][a][2] for r in visible), gt_removed=sum(r["support"][a][3] for r in visible),
            recovered_d4_miss=sum(r["support"][a][1] > 0 for r in missing),
            rescue_acc50=sum(r["official"][a] > .5 >= r["official"]["D4"] for r in rows),
            harm_acc50=sum(r["official"]["D4"] > .5 >= r["official"][a] for r in rows),
        )
    pool = {k: mean(r["oracle"][k] / r["gt_roi"] for r in visible)
            for k in ("window_best", "template_best", "window_union", "template_union")}
    elapsed = [r["search_seconds"] * 1000. for r in active]
    return dict(n=len(rows), fitted=len(active), visible=len(visible), d4_miss=len(missing),
                support=results, pool=pool, k3=sum(r["k"] >= 3 for r in active),
                trials_mean=mean(r["trials"] for r in active), valid_mean=mean(r["valid"] for r in active),
                max_trials=max(r["trials"] for r in rows),
                search_ms_median=float(np.median(elapsed)) if elapsed else None)


def run(phase, workers):
    search_path = HERE.parent / "3eed_d4_language_selection_20261130"
    sys.path.insert(0, str(search_path))
    # The geometry modules need to resolve before workers import the earlier study.
    from evaluate import truth_membership
    assert Path(sys.modules[truth_membership.__module__].__file__).resolve().parent == search_path
    if phase == "predict":
        sys.addaudithook(base.blind)
    from qwen_cache import input_key

    roster, inventory, replies, frozen = data()
    if phase == "predict":
        payloads = {}
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            for p, group in roster.items():
                jobs = ((r, None if r["missing"] else replies[input_key(r["frame"])], f)
                        for r, f in zip(group, frozen[p], strict=True))
                rows = list(pool.map(predict_row, jobs, chunksize=12))
                assert all(r["uid"] == f["uid"] and r["boxes"]["D4"] == f["boxes"]["D4"]
                           for r, f in zip(rows, frozen[p], strict=True))
                dest = RUN / f"{p}.predictions.json"
                base.write(dest, rows)
                payloads[p] = base.digest(dest)
                print(p, "sealed", len(rows), flush=True)
        base.write(RUN / "predictions.seal.json", dict(
            payloads=payloads, protocol=base.digest(RUN / "protocol.json"), labels_read=False))
        return

    seal_path = RUN / "predictions.seal.json"
    seal = base.read(seal_path)
    assert seal["protocol"] == base.digest(RUN / "protocol.json") and seal["labels_read"] is False
    predictions = {}
    for p, group in roster.items():
        f = RUN / f"{p}.predictions.json"
        assert seal["payloads"][p] == base.digest(f)
        predictions[p] = base.read(f)
        assert [r["uid"] for r in predictions[p]] == [r["uid"] for r in group]
    raw = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, group in roster.items():
            gt = targets(p, inventory, predictions[p])
            jobs = ((p, r, None if r["missing"] else replies[input_key(r["frame"])], f, gt[r["uid"]])
                    for r, f in zip(group, predictions[p], strict=True))
            output = list(pool.map(scored_row, jobs, chunksize=12))
            official = stored_scores(p, predictions[p])
            assert all(x["uid"] == y["uid"] and all(x[k]["D4"] == y[k]["D4"] for k in ("official","oriented"))
                       for x, y in zip(output, official, strict=True))
            raw[p] = output
            base.write(RUN / f"{p}.scores.json", output)
            print(p, "scored", len(output), flush=True)
    results = dict(
        protocol=base.read(RUN / "protocol.json"), seal=base.digest(seal_path),
        model_calls=0, training_steps=0, recordings={p: len({r["recording"] for r in v}) for p,v in roster.items()},
        scores=metrics(raw, roster, ARMS, (("crop_templates","rank_windows"), ("translate_templates","crop_templates"))),
        resources_and_support={p: summarize(rows) for p, rows in subsets(raw).items()},
    )
    base.write(RUN / "results.json", results)
    base.write(HERE / "results.json", results)
    print(results["scores"]["official"]["scores"]["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.phase, args.workers)
