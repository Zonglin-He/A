"""Cross-check geometric interventions on disjoint cells of LiDAR-derived proxy rays."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_reliability_fusion_20261130"))
from fusion import face_reliability, fit, ground_reliability, image_reliability, luminance, six

CELL_PX = 4
MIN_FOLD_CELLS = 3
EPS = 1e-8
ARMS = ("Fixed", "P", "IP", "Fit-rank", "Cross-mean", "Cross-both")
PROPOSALS = ("P", "IP")


def cell_groups(uv):
    cells = np.floor(uv / CELL_PX).astype(np.int64)
    unique, records = np.unique(cells, axis=0, return_inverse=True)
    fold = (unique[:, 0] * 73856093 ^ unique[:, 1] * 19349663) % 2
    return records, fold[records], len(unique)


def mean_per_cell(values, cells):
    counts = np.bincount(cells)
    active = counts > 0
    return float((np.bincount(cells, weights=values)[active] / counts[active]).mean())


def ray_evidence(base, proposal, rays, cells, transform):
    from trace_pairs import first_depth, clipped_residual

    original = first_depth(np.asarray(base), rays, transform)
    candidate = first_depth(np.asarray(proposal), rays, transform)
    loss_delta = clipped_residual(original, rays[:, 2], .5) - clipped_residual(candidate, rays[:, 2], .5)
    same = ((original > 0) == (candidate > 0)) & (np.abs(original - candidate) <= EPS)
    near = ((original > 0) == (candidate > 0)) & (np.abs(original - candidate) <= .02)
    effect = dict(gain=mean_per_cell(loss_delta, cells), exact=bool(same.all()),
                  near_agreement=mean_per_cell(near.astype(float), cells))
    return effect


def pick(reports, mode):
    """Replicated and pooled cross-checks share the final refit guard."""
    accepted = []
    for name, evidence in reports.items():
        full, folded = evidence["full"], evidence["folded"]
        if full["exact"] or full["gain"] <= EPS:
            continue
        if mode == "Fit-rank":
            score = full["gain"]
        else:
            if folded is None:
                continue
            score = float(np.mean(folded)) if mode == "Cross-mean" else min(folded)
        if score > EPS:
            accepted.append((score, name))
    return max(accepted, key=lambda item: item[0])[1] if accepted else "Fixed"


def per_pose(scene, support, rays, uv, yaw, ground, ground_weight, gray):
    problem = six.make_problem(support, rays, yaw, scene, ground)
    face = face_reliability(problem, support, ground, ground_weight)
    active = np.r_[scene.window[:2], scene.size - scene.window[2:]] > six.TRUNCATION * np.tile(scene.size, 2)
    image = image_reliability(gray, scene.window, uv)[active] if len(problem[8]) else np.empty(0)
    return problem, face, image


def infer_group(scene, prior, geometry, rays, use_base):
    p, face, image = geometry
    q = np.ones(3)
    result = {}
    if use_base:
        base, _, _, _ = six.fit(p, prior, rays, scene.transform, .5)
        if base is not None:
            result["Fixed"] = base["box"]
    for key, w_i in (("P", np.ones_like(image)), ("IP", image)):
        solution = fit(p, prior, (face, w_i, q), rays, scene.transform)
        if solution is not None:
            result[key] = solution["box"]
    return result


def infer(frame, replies, archived, factors=six.FACTORS):
    """Fix baseline pose per perturbation and validate only changes to the six faces."""
    anchors = {str(f): archived["boxes"][str(f)] for f in factors}
    predictions = {key: dict.fromkeys(ARMS, reference) for key, reference in anchors.items()}
    decisions = {key: dict.fromkeys(ARMS[3:], "Fixed") for key in anchors}
    output = dict(boxes=predictions, decisions=decisions, audit={}, cells=0, fold_cells=[], support=0)
    if not archived["support"]:
        return output
    six.base.tf.configure()
    scene, _ = six.lite.prepare(frame, replies, None)
    g = scene.evidence.g
    world = g.rigid_xyz(scene.rays, np.linalg.inv(scene.transform))
    indices, plane = six.bind(scene.uv, scene.rays, world, scene.window, g.regions.terrain)
    assert len(indices) == archived["support"]
    assert sha256(np.sort(indices).astype("<i8").tobytes()).hexdigest() == archived["support_digest"]
    support, rays, uv = world[indices], scene.rays[indices], scene.uv[indices]
    cells, folds, count = cell_groups(uv)
    subsets = [folds == i for i in range(2)]
    fold_cells = [len(np.unique(cells[mask])) for mask in subsets]
    has_folds = all(mask.sum() >= six.MIN_POINTS and n >= MIN_FOLD_CELLS
                    for mask, n in zip(subsets, fold_cells, strict=True))
    output.update(cells=count, fold_cells=fold_cells, support=len(indices))
    # Shared binding and ground plane are conditioned on. All proposal-fitting rows
    # and RGB-to-return coverage statistics below use the corresponding fit rays.
    xy = np.median(support[:, :2], axis=0)
    ground = None if plane is None else float(xy @ plane[:2] + plane[2])
    ground_weight = ground_reliability(world, xy, plane)
    gray = luminance(frame["rgb"])
    designs = {}
    for f in factors:
        key = str(f)
        anchor = anchors[key]
        if anchor is None or key not in archived["ray_loss"]:
            continue
        yaw = anchor[6]
        if yaw not in designs:
            full = per_pose(scene, support, rays, uv, yaw, ground, ground_weight, gray)
            held = [per_pose(scene, support[m], rays[m], uv[m], yaw, ground, ground_weight, gray)
                    for m in subsets] if has_folds else []
            designs[yaw] = full, held
        full, held = designs[yaw]
        prior = scene.prior * f
        proposals = infer_group(scene, prior, full, rays, False)
        folds_out = [infer_group(scene, prior, p, rays[m], True)
                     for m, p in zip(subsets, held)] if has_folds else []
        audit = {}
        for name, box in proposals.items():
            predictions[key][name] = box
            observed = ray_evidence(anchor, box, rays, cells, scene.transform)
            reports = [ray_evidence(b["Fixed"], b[name], rays[~m], cells[~m], scene.transform)
                       for b, m in zip(folds_out, subsets) if "Fixed" in b and name in b]
            gains = [p["gain"] for p in reports] if len(reports) == 2 else None
            audit[name] = dict(full=observed, folded=gains)
        output["audit"][key] = audit
        for mode in ARMS[3:]:
            chosen = pick(audit, mode)
            decisions[key][mode] = chosen
            predictions[key][mode] = predictions[key][chosen]
    return output
