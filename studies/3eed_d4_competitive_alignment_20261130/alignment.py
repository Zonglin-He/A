"""Search for physical support using target and competitor image regions."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_physical_evidence_20261130"))
from physical_entry import complete
from run_templates import (MIN_SUPPORT, Region, STEP_FRACTION, bbox_scene,
                           depth_regions, fit_region, pack)

WIDTH = .8
CELL_FRACTION = .5
CENTER_BATCH = 24
ARMS = ("D4", "depth_competitive", "space_single", "space_competitive")


def labels(scene, ids, boxes):
    """Use exclusive image boxes as votes. All overlapping returns are neutral."""
    within_target = np.zeros(len(scene.rays), dtype=bool)
    within_target[ids] = True
    competitor = np.zeros_like(within_target)
    scale = np.tile(scene.size, 2) / 1000
    for rectangle in boxes:
        competitor |= scene.evidence.g.inside(scene.uv, np.asarray(rectangle) * scale)
    return ~competitor[ids], scene.rays[competitor & ~within_target]


def depth_competition(rays, positive, negative, width):
    order = np.argsort(rays[:, 2], kind="stable")
    depth = rays[order, 2]
    end = np.searchsorted(depth, depth + width, "right")
    start = np.arange(len(order))
    support = end - start
    prefix = np.r_[0, np.cumsum(positive[order])]
    positive_hits = prefix[end] - prefix[start]
    rival_depth = np.sort(negative[:, 2])
    negative_hits = np.searchsorted(rival_depth, depth + width, "right")
    negative_hits -= np.searchsorted(rival_depth, depth, "left")
    utility = positive_hits / positive.sum() - negative_hits / len(rival_depth)
    eligible = np.flatnonzero((support >= MIN_SUPPORT) & (positive_hits > 0))
    if len(eligible):
        best = eligible[np.lexsort((eligible, -support[eligible], -utility[eligible]))[0]]
        return order[best:end[best]], float(utility[best]), len(eligible)
    return None, None, 0


def physical_centers(points, dimensions):
    keys = np.floor(points / (dimensions * CELL_FRACTION)).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.flatnonzero(np.diff(inverse[order])) + 1
    centers = np.array([np.median(points[ix], axis=0) for ix in np.split(order, boundaries)])
    steps = np.diag(dimensions * STEP_FRACTION)
    offsets = np.vstack((np.zeros((1, 3)), steps, -steps))
    return (centers[:, None, :] + offsets[None]).reshape(-1, 3)


def exterior_distance(points, centers, dimensions):
    return np.maximum(abs(points[None] - centers[:, None]) * (2 / dimensions) - 1, 0)


def search_3d(rays, rotation, dimensions, positive=None, negative=None):
    """Generate full-3D centers from LiDAR, then maximize the agreed soft objective."""
    local = rays @ rotation
    seed_points = local if positive is None else local[positive]
    centers = physical_centers(seed_points, dimensions)
    centers = centers[(centers @ rotation.T)[:, 2] > .1]
    rival = None if negative is None else negative @ rotation
    winner, best = None, -np.inf
    supported, candidates = 0, len(centers)
    for start in range(0, candidates, CENTER_BATCH):
        group = centers[start:start+CENTER_BATCH]
        dist = exterior_distance(local, group, dimensions)
        contains = (dist <= 1e-8).all(axis=2)
        eligible = contains.sum(axis=1) >= MIN_SUPPORT
        if positive is not None:
            eligible &= contains[:, positive].any(axis=1)
        supported += int(eligible.sum())
        if not eligible.any():
            continue
        dist = dist[eligible]
        weights = np.exp(-.5 * np.einsum("ijk,ijk->ij", dist, dist))
        if positive is None:
            score = weights.mean(axis=1)
        else:
            score = weights[:, positive].mean(axis=1)
            confound = exterior_distance(rival, group[eligible], dimensions)
            score -= np.exp(-.5 * np.einsum("ijk,ijk->ij", confound, confound)).mean(axis=1)
        k = int(np.argmax(score))
        if score[k] > best:
            best = float(score[k])
            j = np.flatnonzero(eligible)[k]
            winner = group[j] @ rotation.T, np.flatnonzero(contains[j]), best
    return winner, candidates, supported


def fit_at_center(scene, region, center_cam):
    """Use the D4 reference dimensions/poses and completion at the searched center."""
    from extent_core import box_key, pca_heading
    from trace_pairs import clipped_residual
    from unified import project

    g = scene.evidence.g
    points = region.points
    support = g.rigid_xyz(points, scene.raw_from_model)
    rays = scene.rays[region.associated]
    frame = scene.evidence.frame
    center = g.rigid_xyz(np.asarray(center_cam), np.linalg.inv(scene.transform))
    heading = pca_heading(points, np.full(3, np.nan), scene.upright[3:6])
    cap = max(.1, .5 * min(scene.prior[:2]))
    proofs, seen, losses = [], set(), []
    for yaw in (scene.yaw, heading):
        native = np.r_[np.zeros(3), scene.upright[3:6], yaw]
        reference = g.sensor_frame_box(native, frame["target"], frame["suffix"])
        reference[:3] = center
        token = box_key(reference)
        if token in seen:
            continue
        seen.add(token)
        proof = project(reference, support, rays, scene.transform, dict(ray_casts=0))
        proofs.append(proof)
        losses.append(float(clipped_residual(proof.depth, rays[:, 2], cap).mean()))
    proof = proofs[int(np.argmin(losses))]
    box, checks = complete(proof, scene, rays)
    return box.tolist(), proof.reference.tolist(), checks


def make_region(scene, ids, score):
    ids = ids[np.argsort(scene.rays[ids, 2], kind="stable")]
    points = scene.evidence.g.rigid_xyz(scene.rays[ids], scene.evidence.raw["transform"])
    return Region(points, ids, score)


def align(task):
    from geometry import cook_rotation

    item, reply, baseline, rivals = task
    scene, span, ids = bbox_scene(item, reply)
    frozen = baseline["boxes"]["D4"]
    boxes = dict.fromkeys(ARMS, frozen)
    out = dict(uid=item["uid"], suffix=baseline["suffix"], boxes=boxes, roi=len(ids),
               semantic_ready=False, supports={}, details={}, counts={}, evidence=None,
               boxes_2d=len(rivals))
    if scene is None or scene.window is None or len(ids) == 0:
        return out
    rays = scene.rays[ids]
    positive, negative = labels(scene, ids, rivals)
    ready = len(negative) > 0 and int(positive.sum()) >= MIN_SUPPORT
    out.update(semantic_ready=ready, evidence=dict(positive=int(positive.sum()),
               neutral=int((~positive).sum()), negative=len(negative), mask=pack(positive)))
    scene.evidence.ground_scene(scene.spec, scene.size)
    windows = depth_regions(scene.evidence, scene.spec, scene.size, scene.window, span, 1)
    if windows:
        r = windows[0]
        assert fit_region(scene, r)["box"] == frozen
        d4_selection = np.isin(ids, r.associated)
    else:
        assert scene.fallback[0] == frozen
        d4_selection = np.zeros(len(ids), dtype=bool)
    out["supports"] = dict.fromkeys(ARMS, pack(d4_selection))

    if ready:
        selected, utility, total = depth_competition(rays, positive, negative, WIDTH * span)
        out["counts"]["depth_competitive"] = total
        if selected is not None:
            selected_ids = ids[selected]
            out["supports"]["depth_competitive"] = pack(np.isin(ids, selected_ids))
            fit = fit_region(scene, make_region(scene, selected_ids, utility))
            boxes["depth_competitive"] = fit["box"]
            out["details"]["depth_competitive"] = dict(utility=utility, reference=fit["reference"],
                                                       rays=fit["rays"], contracted=fit["box"]!=fit["reference"])

    if len(ids) >= MIN_SUPPORT:
        raw = np.asarray(reply["3d"]["value"], dtype=float)
        R_Q, D_Q = cook_rotation(raw), raw[3:6]
        for arm in ("space_single","space_competitive"):
            competitive = arm == "space_competitive"
            if competitive and not ready:
                continue
            result, attempts, legal = search_3d(rays, R_Q, D_Q, positive if competitive else None,
                                                negative if competitive else None)
            out["counts"][arm] = [attempts, legal]
            if result is None:
                continue
            center, selected, utility = result
            selected_ids = ids[selected]
            out["supports"][arm] = pack(np.isin(ids, selected_ids))
            boxes[arm], reference, audit = fit_at_center(scene, make_region(scene, selected_ids, utility), center)
            out["details"][arm] = dict(utility=utility, reference=reference, rays=len(selected), **audit)
    return out
