"""Test isolated horizontal shifts of frozen D4 boxes without changing support."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_template_binding_20261130"))
import run_templates as parent
from run_templates import bbox_scene, base, center, init_worker, metrics, one_iou
from run_templates import stored_scores, subsets, targets, unpack

RUN = base.WORK / "runs/3eed-d4-horizontal-alignment-20261130"
BASE_ARMS = ("D4", "T4", "T5")
STEP_FRACTION = parent.STEP_FRACTION
EPS = 1e-8


def inputs():
    roster, inventory, replies, frozen = parent.data()
    previous_seal = parent.RUN / "predictions.seal.json"
    evidence = base.read(previous_seal)
    assert evidence["labels_read"] is False
    assert evidence["protocol"] == base.digest(parent.RUN / "protocol.json")
    prior = {}
    for p in roster:
        path = parent.RUN / f"{p}.predictions.json"
        assert evidence["payloads"][p] == base.digest(path)
        rows = base.read(path)
        assert [x["uid"] for x in rows] == [x["uid"] for x in roster[p]]
        assert all(a["boxes"]["D4"] == b["boxes"]["D4"] for a, b in zip(rows, frozen[p], strict=True))
        prior[p] = rows
    plan = dict(
        code=base.digest(HERE / "run_horizontal.py"), parent_seal=base.digest(previous_seal),
        registration=base.digest(parent.D4_REGISTRATION),
        cached_d4=base.digest(parent.CORE / "core-seal.json"),
        evidence="sealed D4 return membership and calibrated full Qwen ROI for template scoring",
        stride=STEP_FRACTION, search_centers=5,
        score="template fraction * hit-conditioned positive ray agreement * image IoU",
        t5="original final D4 center and one positive/negative quarter-axis extent on each horizontal yaw axis",
        t6_trigger="Both pooled official mIoU and the horizontal center-error median improve for T5 vs D4",
        t6="Apply identical T5 offset to original selected reference, rebuild ray constraints, project",
    )
    RUN.mkdir(parents=True, exist_ok=True)
    lock = RUN / "protocol.json"
    if not lock.exists():
        base.write(lock, plan)
    assert base.read(lock) == plan
    return roster, inventory, replies, frozen, prior


def horizontal_centers(box):
    from trace_pairs import box_axes

    axes = box_axes(box[6])
    half_steps = (axes[:, :2] * (box[3:5] * STEP_FRACTION)).T
    return box[:3] + np.vstack((np.zeros((1, 3)), half_steps, -half_steps))


def score_centers(box, centers, scene, rays):
    from geometry import SIGNS
    from search import image_overlap, slab_entries
    from trace_pairs import box_axes

    axes = box_axes(box[6])
    dims = box[3:6]
    transform = scene.transform
    camera_axes = transform[:3, :3] @ axes
    camera_centers = scene.evidence.g.rigid_xyz(centers, transform)
    overlap = image_overlap(camera_centers, (SIGNS*dims) @ camera_axes.T, scene.window,
                            scene.spec, np.eye(4), scene.size)
    points = rays @ camera_axes
    origins = camera_centers @ camera_axes
    inside = (abs(points[None] - origins[:, None]) <= dims/2 + EPS).all(axis=2)
    counts = inside.sum(axis=1)
    candidate = np.flatnonzero((counts >= parent.MIN_SUPPORT) & (overlap > 0))
    scores = np.zeros(len(centers))
    if len(candidate):
        directions = rays / rays[:, 2:3]
        entry = slab_entries(camera_centers[candidate], dims, camera_axes, np.zeros(3), directions)
        hit = entry > 0
        cap = max(.1, .5*min(scene.prior[:2]))
        agreement = np.where(hit, np.maximum(0., 1 - abs(entry-rays[:, 2])/cap), 0.)
        denom = hit.sum(axis=1)
        condition = np.divide(agreement.sum(axis=1), denom, out=np.zeros(len(candidate)), where=denom > 0)
        scores[candidate] = (counts[candidate] / len(rays)) * condition * overlap[candidate]
    return scores


def ray_audit(original, updated, support, box):
    from trace_pairs import box_axes

    old_hit, new_hit = original > 0, updated > 0
    equal = (old_hit == new_hit) & (~old_hit | (abs(updated - original) <= EPS))
    inside = (abs((support-box[:3]) @ box_axes(box[6])) <= box[3:6]/2 + EPS).all(axis=1)
    return dict(rays=len(original), active=int(old_hit.sum()), changed=int((~equal).sum()),
                hit_status_change=int((old_hit != new_hit).sum()), inside_fraction=float(inside.mean()))


def original_support(scene, ids, row):
    mask = unpack(row["windows"][0], len(ids))
    associated = ids[mask]
    assert len(associated) >= parent.MIN_SUPPORT
    rays = scene.rays[associated]
    return rays, scene.evidence.g.rigid_xyz(rays, np.linalg.inv(scene.transform))


def predict_row(job):
    from live_2d import live

    item, reply, frozen, prior = job
    base_box = frozen["boxes"]["D4"]
    boxes = dict.fromkeys(BASE_ARMS, base_box)
    row = dict(uid=item["uid"], suffix=frozen["suffix"], boxes=boxes, diagnostics={},
               offset=None, candidates=0, winner=None, delta_score=None)
    if not prior["windows"]:
        return row
    scene, _, ids = bbox_scene(item, reply)
    assert len(ids) == prior["roi"]
    old = np.asarray(base_box, dtype=float)
    t4 = old.copy()
    template = prior["proposals"].get("translate_templates")
    if template is not None:
        t4[:2] = template["center"][:2]
    candidates = horizontal_centers(old)
    values = score_centers(old, candidates, scene, scene.rays[ids])
    choice = int(values.argmax())
    t5 = old.copy()
    t5[:2] = candidates[choice, :2]
    row.update(offset=(t5[:2]-old[:2]).tolist(), candidates=len(candidates), winner=choice,
               delta_score=float(values[choice]-values[0]))
    boxes.update(T4=t4.tolist(), T5=t5.tolist())
    assert all(b[2:] == base_box[2:] for b in boxes.values())
    assigned, support = original_support(scene, ids, prior)
    initial_depth = live.first_depth(old, assigned, scene.transform)
    for a, b in (("D4", old), ("T4", t4), ("T5", t5)):
        depth = initial_depth if a == "D4" else live.first_depth(b, assigned, scene.transform)
        row["diagnostics"][a] = ray_audit(initial_depth, depth, support, b)
    return row


def rebuild_row(job):
    from extent_attention_entry import first_hits_match
    from live_2d import live
    from unified import project

    item, reply, frozen, prior, first = job
    assert frozen["uid"] == first["uid"]
    new = dict(first, diagnostics=dict(first["diagnostics"]), boxes=dict(first["boxes"]),
               rebuilt=None)
    new["boxes"]["T6"] = first["boxes"]["D4"]
    if first["offset"] is None or not np.any(first["offset"]):
        return new
    scene, _, ids = bbox_scene(item, reply)
    assigned, support = original_support(scene, ids, prior)
    reference = np.asarray(frozen["boxes"]["reference_size"], dtype=float).copy()
    assert reference[6] == first["boxes"]["D4"][6]
    reference[:2] += first["offset"]
    proof = project(reference, support, assigned, scene.transform, dict(ray_casts=0))
    final, rollback = reference, False
    if proof.interval is not None:
        candidate = proof.project(scene.prior)
        if abs(candidate-reference).max() > EPS and np.all(candidate[3:6] > 1e-6):
            if first_hits_match(proof.depth, live.first_depth(candidate, assigned, scene.transform)):
                final = candidate
            else:
                rollback = True
    depth = live.first_depth(final, assigned, scene.transform)
    audit = ray_audit(proof.depth, depth, support, final)
    assert audit["changed"] == 0
    original = live.first_depth(np.asarray(first["boxes"]["D4"]), assigned, scene.transform)
    new["boxes"]["T6"] = final.tolist()
    new["diagnostics"]["T6"] = ray_audit(original, depth, support, final)
    new["rebuilt"] = dict(projectable=proof.interval is not None, contracted=final is not reference,
                          ray_rollback=rollback, **audit)
    return new


def score_row(job):
    p, row, gt = job
    data = one_iou((p, row, gt))
    error = {a: None if b is None else (np.asarray(b[:3])-gt[:3]).tolist()
             for a,b in row["boxes"].items()}
    return dict(uid=row["uid"], errors=error, diagnostics=row["diagnostics"],
                translations={a: b is not None and b[:2] != row["boxes"]["D4"][:2]
                              for a, b in row["boxes"].items()},
                candidates=row["candidates"], rebuilt=row.get("rebuilt"), **data)


def statistics(rows, arms):
    metrics_by_arm = {}
    for a in arms:
        # Unchanged boxes in T6 inherit the exact same original observations.
        samples = [r["diagnostics"].get(a, r["diagnostics"]["D4"])
                   for r in rows if r["diagnostics"]]
        rays = sum(r["rays"] for r in samples)
        metrics_by_arm[a] = dict(
            center=center([r["errors"][a] for r in rows]),
            translated=sum(r["translations"][a] for r in rows),
            acc50_gained=sum(r["official"][a] > .5 >= r["official"]["D4"] for r in rows),
            acc50_lost=sum(r["official"]["D4"] > .5 >= r["official"][a] for r in rows),
            mean_assigned_returns_in_box=float(np.mean([r["inside_fraction"] for r in samples])),
            original_rays=rays, changed_original_rays=sum(r["changed"] for r in samples),
            changed_hit_status=sum(r["hit_status_change"] for r in samples),
            queries_with_changed_rays=sum(r["changed"] != 0 for r in samples),
        )
    rebuilds = [r["rebuilt"] for r in rows if r["rebuilt"] is not None]
    return dict(n=len(rows), eligible=sum(r["candidates"] > 0 for r in rows),
                by_arm=metrics_by_arm, rebuilt=dict(
                    n=len(rebuilds), rays=sum(x["rays"] for x in rebuilds),
                    changed=sum(x["changed"] for x in rebuilds),
                    contract=sum(x["contracted"] for x in rebuilds),
                    rollback=sum(x["ray_rollback"] for x in rebuilds)))


def gate():
    results_path = RUN / "diagnostic.json"
    value = base.read(results_path)
    assert value["seal"] == base.digest(RUN / "diagnostic.seal.json")
    stats = value["statistics"]["pooled"]["by_arm"]
    metric = value["metrics"]["official"]["scores"]["pooled"]
    xy = stats["D4"]["center"]["horizontal_median_m"] - stats["T5"]["center"]["horizontal_median_m"]
    miou = metric["T5"]["miou"] - metric["D4"]["miou"]
    return dict(enabled=xy > 0 and miou > 0, horizontal_improvement_m=xy, official_gain_pp=miou)


def verified(prefix, roster):
    seal = RUN / f"{prefix}.seal.json"
    receipt = base.read(seal)
    assert receipt["protocol"] == base.digest(RUN / "protocol.json") and receipt["labels_read"] is False
    staged = {}
    for p, group in roster.items():
        path = RUN / f"{p}.{prefix}.json"
        assert receipt["payloads"][p] == base.digest(path)
        staged[p] = base.read(path)
        assert [r["uid"] for r in staged[p]] == [r["uid"] for r in group]
    return staged, base.digest(seal)


def run(stage, workers):
    from qwen_cache import input_key

    predict = stage.startswith("predict")
    extension = stage.endswith("6")
    prefix = "refit" if extension else "diagnostic"
    if predict:
        sys.addaudithook(base.blind)
    roster, inventory, replies, frozen, prior = inputs()
    if extension:
        decision = gate()
        if not decision["enabled"]:
            print("T6 not triggered", decision, flush=True)
            return
    if predict:
        previous = verified("diagnostic", roster)[0] if extension else {}
        payloads = {}
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            for p, group in roster.items():
                aligned = ((item, None if item["missing"] else replies[input_key(item["frame"])], box, old)
                           for item, box, old in zip(group, frozen[p], prior[p], strict=True))
                work = (job + (row,) for job, row in zip(aligned, previous[p], strict=True)) if extension else aligned
                rows = list(pool.map(rebuild_row if extension else predict_row, work, chunksize=16))
                assert all(r["uid"] == f["uid"] and r["boxes"]["D4"] == f["boxes"]["D4"]
                           for r, f in zip(rows, frozen[p], strict=True))
                path = RUN / f"{p}.{prefix}.json"
                base.write(path, rows)
                payloads[p] = base.digest(path)
                print(p, prefix, "predictions sealed", len(rows), flush=True)
        base.write(RUN / f"{prefix}.seal.json", dict(
            protocol=base.digest(RUN / "protocol.json"), payloads=payloads, labels_read=False))
        return

    staged, seal = verified(prefix, roster)
    arms = (*BASE_ARMS, "T6") if extension else BASE_ARMS
    raw = {}
    with ProcessPoolExecutor(workers, initializer=parent.d3.previous.init_eval) as pool:
        for p, rows in staged.items():
            truth = targets(p, inventory, rows)
            jobs = ((p, row, truth[row["uid"]]) for row in rows)
            output = list(pool.map(score_row, jobs, chunksize=24))
            baseline = stored_scores(p, rows)
            assert all(a["uid"] == b["uid"] and all(a[k]["D4"] == b[k]["D4"] for k in ("official", "oriented"))
                       for a,b in zip(output, baseline, strict=True))
            raw[p] = output
            base.write(RUN / f"{p}.{prefix}.scores.json", output)
            print(p, prefix, "scores complete", len(rows), flush=True)
    comparisons = (("T6", "T5"),) if extension else (("T5", "T4"),)
    value = dict(seal=seal, protocols=base.read(RUN / "protocol.json"), model_calls=0, training_steps=0,
                 recordings={p: len({r["recording"] for r in group}) for p,group in roster.items()},
                 metrics=metrics(raw, roster, arms, comparisons),
                 statistics={p: statistics(rows, arms) for p,rows in subsets(raw).items()})
    base.write(RUN / f"{prefix}.json", value)
    decision = gate()
    result = dict(diagnostic=base.read(RUN / "diagnostic.json"), t6_decision=decision,
                  t6=value if extension else None)
    base.write(HERE / "results.json", result)
    print(value["metrics"]["official"]["scores"]["pooled"], decision, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "score", "predict6", "score6"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    run(args.stage, args.workers)
