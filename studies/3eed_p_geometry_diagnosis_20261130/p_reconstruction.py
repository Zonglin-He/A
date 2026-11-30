"""Replay P without cross-checks and isolate one term of its fixed-pose reconstruction."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_reliability_fusion_20261130"))
from fusion import face_reliability, fit, ground_reliability, six

BACKEND_ARMS = ("same-support Lite-B", "old-support Lite-B", "old-support P")
TERM_ARMS = ("no RGB", "no LiDAR face", "no ground row", "no Qwen size", "no enclosure")
EPS = 1e-8


def prepare(frame, replies):
    six.base.tf.configure()
    scene, span = six.lite.prepare(frame, replies, None)
    if scene is None or scene.window is None or not len(scene.rays):
        return scene, span, None, np.empty(0, int), None
    g = scene.evidence.g
    world = g.rigid_xyz(scene.rays, np.linalg.inv(scene.transform))
    ids, plane = six.bind(scene.uv, scene.rays, world, scene.window, g.regions.terrain)
    return scene, span, world, ids, plane


def design(scene, world, ids, plane, yaw):
    support, rays = world[ids], scene.rays[ids]
    xy = np.median(support[:, :2], axis=0)
    ground = None if plane is None else float(xy @ plane[:2] + plane[2])
    problem = six.make_problem(support, rays, yaw, scene, ground)
    faces = face_reliability(problem, support, ground, ground_reliability(world, xy, plane))
    return problem, (faces, np.ones(len(problem[8])), np.ones(3)), rays, ground


def predict_p(frame, replies):
    """Run the measured P candidate with fixed-weight pose selection and a LiDAR-weighted refit."""
    scene, _, world, ids, plane = prepare(frame, replies)
    fallback = None if scene is None else scene.fallback[0]
    if not len(ids):
        return dict(box=fallback)
    fixed, candidates, _ = six.solve_support(scene, world, ids, plane, (1.,))
    if fixed[1.] is None:
        return dict(box=fallback)
    reference = candidates[1.][fixed[1.]]["box"]
    problem, weights, rays, _ = design(scene, world, ids, plane, reference[6])
    p = fit(problem, scene.prior, weights, rays, scene.transform)
    return dict(box=reference if p is None else p["box"])


def lite_at_yaw(scene, world, ids, yaw, frame):
    """Run the original Lite-B completion/alignment at an externally fixed support and yaw."""
    from cray_simple import pose_box
    from trace_pairs import box_axes
    from unified import project

    support = world[ids]
    rays = scene.rays[ids]
    model_from_raw = np.linalg.inv(scene.raw_from_model)
    points_model = scene.evidence.g.rigid_xyz(support, model_from_raw)
    axis = model_from_raw[:3, :3] @ box_axes(yaw)[:, 0]
    native = pose_box(points_model, None, scene.upright[3:6], float(np.arctan2(axis[1], axis[0])), scene.eye)
    reference = scene.evidence.g.sensor_frame_box(native, frame["target"], frame["suffix"])
    # Use the common signed-axis chart even if the model adapter wraps an equivalent yaw.
    assert abs(np.sin(reference[6] - yaw)) < EPS
    reference[6] = yaw
    original = project(reference, support, rays, scene.transform, dict(ray_casts=0))
    box, _ = six.lite.complete(original, scene, rays)
    k, _, dist, _ = scene.spec.validated()
    if np.any(dist) or not np.allclose(k[2], [0., 0., 1.]):
        return box.tolist()
    axes = box_axes(yaw)
    camera = six.lite.edges.projection(box, axes, scene.transform)
    rectangle = six.lite.edges.envelope(camera, k)
    roi = scene.window
    keep = np.r_[roi[:2], scene.size - roi[2:]] > six.lite.legacy.EDGE_MARGIN
    if rectangle is None or not keep.any():
        return box.tolist()
    scale = np.tile(roi[2:] - roi[:2], 2)
    r = ((rectangle - roi) / scale)[keep]
    j = six.lite.edges.edge_jacobian(camera, scene.transform[:3, :3] @ axes[:, :2], k)
    j = (j / scale[:, None])[keep]
    direction = -(j.T @ r)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm <= six.lite.legacy.VALUE_EPS:
        return box.tolist()
    direction /= norm
    alpha = six.lite.visual_step(j, r, direction)
    if alpha <= 0:
        return box.tolist()
    shifted = reference.copy()
    shifted[:2] += alpha * (axes[:, :2] @ direction)[:2]
    candidate, _ = six.lite.complete(project(shifted, support, rays, scene.transform, dict(ray_casts=0)), scene, rays)
    cost = six.lite.legacy.image_cost(candidate, axes, scene.transform, k, roi, keep)
    if cost is not None and cost < float(np.square(r).mean()) - six.lite.legacy.VALUE_EPS:
        box = candidate
    return box.tolist()


def no_enclosure(problem, prior, weights):
    """Solve the same objective with positive widths in linear center/extent coordinates."""
    axes, yaw, origin, bounds, _, _, a_p, b_p, a_i, b_i, rotation, translation = problem[:12]
    face_from_center_width = np.column_stack((2 * six.CENTER.T, six.WIDTH.T / 2))
    wp, wi, wq = (np.sqrt(w) for w in weights)
    scale = wq / np.maximum(six.PRIOR_REL * prior, 1e-8)
    fixed = np.vstack((wp[:, None] * a_p, scale[:, None] * six.WIDTH, six.GAUGE * six.CENTER))
    fixed_b = np.r_[wp * b_p, scale * prior, six.GAUGE * bounds.mean(axis=0)]
    opt_bounds = (np.r_[np.full(3, -np.inf), np.full(3, 1e-5)], np.full(6, np.inf))
    signs = np.ones(len(a_i))
    best, solution = np.inf, None
    for _ in range(six.REWEIGHTS + 1):
        v = wi * signs
        res = six.lsq_linear(np.vstack((fixed, v[:, None] * a_i)) @ face_from_center_width,
                             np.r_[fixed_b, v * b_i], bounds=opt_bounds, method="bvls", tol=1e-10)
        if not res.success or not np.isfinite(res.x).all():
            break
        f = face_from_center_width @ res.x
        residual = a_i @ f - b_i
        adjusted = np.where(residual > 0, 1., np.sqrt(six.INSIDE_WEIGHT))
        objective = float(np.sum((fixed @ f - fixed_b) ** 2) + np.sum((adjusted * wi * residual) ** 2))
        if objective < best:
            best, solution = objective, res.x
        if np.array_equal(adjusted, signs):
            break
        signs = adjusted
    if solution is None:
        return None
    face = face_from_center_width @ solution
    if translation[2] - (six.support_rows(-rotation[2:3]) @ face)[0] <= six.NEAR_DEPTH:
        return None
    return np.r_[origin + axes @ solution[:3], solution[3:], yaw].tolist()


def ablate(problem, prior, weights, rays, scene, ground, p):
    p_rows, _, i_rows = problem[6:9]
    masks = {
        "no RGB": (np.ones(len(p_rows)), np.zeros(len(i_rows)), np.ones(3)),
        "no LiDAR face": (np.zeros(len(p_rows)), np.ones(len(i_rows)), np.ones(3)),
    }
    ground_row = (p_rows[:, 4] > 0) if ground is not None and ground < problem[2][2] + problem[3][0, 2] - EPS else np.zeros(len(p_rows), bool)
    masks["no ground row"] = (~ground_row, np.ones(len(i_rows)), np.ones(3))
    if np.linalg.matrix_rank(np.vstack((p_rows, i_rows, six.GAUGE * six.CENTER))) == 6:
        masks["no Qwen size"] = (np.ones(len(p_rows)), np.ones(len(i_rows)), np.zeros(3))
    result = dict.fromkeys(TERM_ARMS, p)
    eligible = []
    for name, scale in masks.items():
        if name == "no ground row" and not ground_row.any():
            continue
        alt = fit(problem, prior, tuple(w * m for w, m in zip(weights, scale, strict=True)), rays, scene.transform)
        if alt is not None:
            result[name] = alt["box"]
            eligible.append(name)
    box = no_enclosure(problem, prior, weights)
    if box is not None:
        result["no enclosure"] = box
        eligible.append("no enclosure")
    return result, eligible


def examine(inputs):
    item, qp, previous, old_lite = inputs
    assert item["uid"] == previous["uid"] == qp["uid"] == old_lite["uid"]
    nominal_p = previous["boxes"]["1.0"]["P"]
    boxes = {"Lite-B": old_lite["boxes"]["Lite-B@1"], "P": nominal_p, "QP": qp["boxes"]["1.0"]}
    boxes.update(dict.fromkeys(BACKEND_ARMS + TERM_ARMS, nominal_p))
    result = dict(uid=item["uid"], suffix=item["frame"]["suffix"], boxes=boxes, supported=False,
                  old_support=False, eligible=[], point_span=None, rows=None)
    if not qp["support"] or nominal_p is None:
        return result
    frame, replies = item["frame"], item["answers"]
    scene, span, world, ids, plane = prepare(frame, replies)
    assert len(ids) == qp["support"] and sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest() == qp["support_digest"]
    yaw = nominal_p[6]
    problem, weights, rays, ground = design(scene, world, ids, plane, yaw)
    replay = fit(problem, scene.prior, weights, rays, scene.transform)
    assert replay is not None and replay["box"] == nominal_p
    boxes["same-support Lite-B"] = lite_at_yaw(scene, world, ids, yaw, frame)
    terms, eligible = ablate(problem, scene.prior, weights, rays, scene, ground, nominal_p)
    boxes.update(terms)
    evidence = six.lite.UngroundedEvidence(frame, None)
    evidence.raw = scene.evidence.raw
    old_regions = six.lite.legacy.depth_regions(evidence, scene.spec, scene.size, scene.window, span, 1)
    if old_regions:
        old_ids = old_regions[0].associated
        boxes["old-support Lite-B"] = lite_at_yaw(scene, world, old_ids, yaw, frame)
        older, old_weights, old_rays, _ = design(scene, world, old_ids, plane, yaw)
        old_fit = fit(older, scene.prior, old_weights, old_rays, scene.transform)
        if old_fit is not None:
            boxes["old-support P"] = old_fit["box"]
            result["old_support"] = True
    axes, _, origin, bounds = problem[:4]
    result.update(supported=True, eligible=eligible,
                  point_span=(np.asarray(bounds) + origin @ axes).T.tolist(),
                  rows=np.flatnonzero(np.asarray(problem[6]).sum(axis=0)).tolist())
    return result
