"""Generate, complete, and score reference boxes with one frozen Qwen readout pair."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

STUDIES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIES / "3eed_d4_horizontal_alignment_20261130"))
from run_horizontal import horizontal_centers, score_centers
from run_templates import UngroundedEvidence, base, depth_regions, prepare

ARMS = ("D4", "no_completion", "physical")
FIRST_HIT_TOLERANCE = 1e-8


def select_reference(scene, region, support, rays):
    """Choose the same unprojected yaw and reference as D4."""
    from cray_simple import pose_box
    from extent_core import box_key, pca_heading
    from trace_pairs import clipped_residual
    from unified import project

    heading = pca_heading(region.points, np.full(3, np.nan), scene.upright[3:6])
    frame = scene.evidence.frame
    seen, hypotheses, costs = set(), [], []
    cap = max(.1, .5*min(scene.prior[:2]))
    for yaw in (scene.yaw, heading):
        native = pose_box(region.points, None, scene.upright[3:6], yaw, scene.eye)
        reference = scene.evidence.g.sensor_frame_box(native, frame["target"], frame["suffix"])
        key = box_key(reference)
        if key in seen:
            continue
        seen.add(key)
        proof = project(reference, support, rays, scene.transform, dict(ray_casts=0))
        hypotheses.append(proof)
        costs.append(float(clipped_residual(proof.depth, rays[:, 2], cap).mean()))
    return hypotheses[int(np.argmin(costs))]


def complete(proof, scene, rays):
    from extent_attention_entry import first_hits_match
    from live_2d import live

    box, accepted, rollback = proof.reference, False, False
    depth = proof.depth
    if proof.interval is not None:
        proposal = proof.project(scene.prior)
        if abs(proposal-box).max() > FIRST_HIT_TOLERANCE and np.all(proposal[3:6] > 1e-6):
            observed = live.first_depth(proposal, rays, scene.transform)
            if first_hits_match(proof.depth, observed):
                box, depth, accepted = proposal, observed, True
            else:
                rollback = True
    assert first_hits_match(proof.depth, depth)
    observed_hits = proof.depth > 0
    maximum = float(np.max(abs(proof.depth[observed_hits] - depth[observed_hits]), initial=0.))
    return box, dict(projectable=proof.interval is not None, contracted=accepted,
                     rollback=rollback, hits=int(observed_hits.sum()),
                     max_depth_change=maximum)


def predict(frame, replies):
    """Return the unified physical prediction and its two exact module controls."""
    base.tf.configure()
    from unified import project

    scene, span = prepare(frame, replies, None)
    native = None if scene is None else scene.fallback[0]
    boxes = dict.fromkeys(ARMS, native)
    out = dict(box=native, boxes=boxes, candidates=[], selected=None, raw_selected=None, rays=0)
    if scene is None or scene.window is None:
        return out
    evidence = UngroundedEvidence(frame, None)
    evidence.raw = scene.evidence.raw
    scene = replace(scene, evidence=evidence)
    regions = depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
    if not regions:
        return out
    region = regions[0]
    g = evidence.g
    inside = g.inside(scene.uv[region.associated], scene.window)
    rays = scene.rays[region.associated[inside]]
    assert len(rays) > 0
    support = g.rigid_xyz(region.points, scene.raw_from_model)
    roi = scene.rays[g.inside(scene.uv, scene.window)]
    first = select_reference(scene, region, support, rays)
    centers = horizontal_centers(first.reference)
    scores_raw = score_centers(first.reference, centers, scene, roi)
    proofs = [first]
    for xyz in centers[1:]:
        reference = first.reference.copy()
        reference[:3] = xyz
        proofs.append(project(reference, support, rays, scene.transform, dict(ray_casts=0)))

    completed, diagnostics = [], []
    for proof in proofs:
        result, audit = complete(proof, scene, rays)
        completed.append(result)
        diagnostics.append(audit)
    # Complete each hypothesis before applying the existing tuple-independent score.
    scores = [float(score_centers(b, b[None, :3], scene, roi)[0]) for b in completed]
    selected, raw_selected = int(np.argmax(scores)), int(scores_raw.argmax())
    for a, result in (("D4", completed[0]), ("no_completion", proofs[raw_selected].reference),
                      ("physical", completed[selected])):
        boxes[a] = result.tolist()
    for i, (proof, projected, diag) in enumerate(zip(proofs, completed, diagnostics, strict=True)):
        diag.update(reference=proof.reference.tolist(), completed=projected.tolist(),
                    score=scores[i], reference_score=float(scores_raw[i]))
    out.update(box=boxes["physical"], candidates=diagnostics, selected=selected,
               raw_selected=raw_selected, rays=len(rays))
    return out
