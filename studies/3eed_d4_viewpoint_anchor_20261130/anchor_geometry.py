"""Isolate viewpoint-aware reference and projection anchors from frozen D4."""

import numpy as np

ARMS = {
    "D4": (False, False),
    "reference_view": (True, False),
    "projection_view": (False, True),
    "both_view": (True, True),
}
NAME = {flags: name for name, flags in ARMS.items()}
EPS = 1e-8


def viewpoint_mode(observer, lower, upper):
    """Fix the lower face, upper face, or center as the observer crosses an axis."""
    return (observer < lower).astype(float) - (observer > upper)


def vertical_reference(native, lower, upper, observer):
    updated = native.copy()
    mode = viewpoint_mode(observer, lower, upper)
    updated[2] = (lower + upper) / 2 + mode * (native[5] - (upper - lower)) / 2
    return updated


def fit_regions(scene, region):
    """Score two original yaw hypotheses under the four anchor combinations."""
    from cray_simple import pose_box
    from extent_attention_entry import first_hits_match
    from extent_core import box_key, pca_heading
    from live_2d import live
    from physical_readout import AnchorInterval
    from trace_pairs import clipped_residual

    g = scene.evidence.g
    support = g.rigid_xyz(region.points, scene.raw_from_model)
    inside = g.inside(scene.uv[region.associated], scene.window)
    rays = scene.rays[region.associated[inside]]
    assert len(rays) and not len(scene.evidence.ground.points)
    angles = (scene.yaw, pca_heading(region.points, np.full(3, np.nan), scene.upright[3:6]))
    frame = scene.evidence.frame
    cap = max(.1, .5 * min(scene.prior[:2]))
    lower, upper = region.points[:, 2].min(), region.points[:, 2].max()
    support_mode = int(viewpoint_mode(scene.eye[2], lower, upper))
    candidates = {a: [] for a in ARMS}
    seen = {False: set(), True: set()}
    for index, angle in enumerate(angles):
        native = pose_box(region.points, None, scene.upright[3:6], angle, scene.eye)
        new_native = vertical_reference(native, lower, upper, scene.eye[2])
        for ref_view in (False, True):
            reference = g.sensor_frame_box(new_native if ref_view else native, frame["target"], frame["suffix"])
            key = box_key(reference)
            if key in seen[ref_view]:
                continue
            seen[ref_view].add(key)
            depth = live.first_depth(reference, rays, scene.transform)
            cost = float(clipped_residual(depth, rays[:, 2], cap).mean())
            has_hits = bool(np.any(depth > 0))
            view_mode = required_terms = None
            if has_hits:
                eye, fit, entries = live.protected_points(reference, support, rays, depth, scene.transform)
                half = reference[3:6] / 2
                view_mode = viewpoint_mode(eye, -half, half)
                if not (np.abs(eye) <= half + EPS).all():
                    witnesses = np.r_[fit, entries]
                    low, high = witnesses.min(0), witnesses.max(0)
                    required_terms = half + high + EPS, half - low + EPS, 2 * (np.maximum(-low, high) + EPS)
            for proj_view in (False, True):
                projection_mode = None if view_mode is None else int(view_mode[2] if proj_view else 1)
                fitted = reference
                rollback = False
                if required_terms is not None:
                    mode = view_mode.copy()
                    mode[2] = projection_mode
                    positive, negative, middle = required_terms
                    required = np.where(mode > 0, positive, np.where(mode < 0, negative, middle))
                    candidate = AnchorInterval(reference, mode, required).project(
                        np.r_[reference[:3], scene.prior, reference[6]]
                    )
                    if abs(candidate - reference).max() > EPS and np.all(candidate[3:6] > 1e-6):
                        measured = live.first_depth(candidate, rays, scene.transform)
                        if first_hits_match(depth, measured):
                            fitted = candidate
                        else:
                            rollback = True
                name = NAME[ref_view, proj_view]
                item = dict(reference=reference.tolist(), box=fitted.tolist(), cost=cost, yaw=index,
                            projectable=required_terms is not None, rollback=rollback,
                            contracted=fitted is not reference, projection_mode=projection_mode)
                candidates[name].append(item)
    results = {a: min(values, key=lambda x: x["cost"]) for a, values in candidates.items()}
    assert results["projection_view"]["reference"] == results["D4"]["reference"]
    assert results["both_view"]["reference"] == results["reference_view"]["reference"]
    return support_mode, results
