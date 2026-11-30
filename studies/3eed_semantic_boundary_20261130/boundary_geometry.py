"""Frozen P inputs and explicit boundary-validity gates for the existing six-face solver."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p_geometry_diagnosis_20261130"))
from p_reconstruction import design, fit, prepare, six
from run_p_diagnosis import RUN as DIAGNOSIS, PREVIOUS, QP, BASE

RUN = BASE.WORK / "runs/3eed-semantic-boundary-20261130"
TOP = 5
ASSESS_CM = (.05, .10, .20)


def context(item, qp):
    scene, _, world, ids, plane = prepare(item["frame"], item["answers"])
    fingerprint = sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() if len(ids) else None
    assert len(ids) == qp["support"] and fingerprint == qp["support_digest"]
    return scene, world, ids, plane


def answers_to_gates(replies):
    """Part code and extremity decision are distinct, with a conservative top fallback."""
    return {int(face): (float(part == 1 and vote == 2) if int(face) == TOP else
                         float(vote == 2) if vote != 0 else .5)
            for face, (part, vote) in replies.items()}


def policy(scene, problem, source_weights, rays, factor, gates, default):
    faces = problem[6].argmax(axis=1)
    weights = (source_weights[0] * np.asarray([gates.get(int(j), 1.) for j in faces]),
               *source_weights[1:])
    alt = fit(problem, scene.prior * factor, weights, rays, scene.transform)
    return default if alt is None else alt["box"]


def compare_top(task):
    item, qp, frozen_p, original_diag = task
    assert item["uid"] == qp["uid"] == frozen_p["uid"] == original_diag["uid"]
    boxes = {k: {"P": group["P"], "no top": group["P"]} for k, group in frozen_p["boxes"].items()}
    result = dict(uid=item["uid"], suffix=item["frame"]["suffix"], boxes=boxes,
                  active={k: False for k in boxes})
    if not qp["support"]:
        return result
    scene, xyz, ids, plane = context(item, qp)
    problems = {}
    for f in six.FACTORS:
        key = str(f)
        p = boxes[key]["P"]
        yaw = p[6]
        if yaw not in problems:
            problems[yaw] = design(scene, xyz, ids, plane, yaw)
        problem, weights, rays, _ = problems[yaw]
        assert fit(problem, scene.prior * f, weights, rays, scene.transform)["box"] == p
        active = (problem[6][:, TOP] > 0).any()
        if active:
            boxes[key]["no top"] = policy(scene, problem, weights, rays, f, {TOP: 0.}, p)
        result["active"][key] = bool(active)
    assert boxes["1.0"]["no top"] == original_diag["boxes"]["no top anchor"]
    return result
