"""Generate physical hypotheses in one pass, with an optional protected reference."""
from dataclasses import dataclass
from math import pi

import numpy as np

from cray_simple import FOUR_SCALES, MIN_RETURNS, a_box, complete_h, geometry as g, pose_box
from extent_attention_entry import first_hits_match, sample_rows
from extent_core import box_key, pca_heading, ranked_regions
from live_2d import live, projection_overlap, visible_rectangle
from physical_readout import AnchorInterval, anchored, axes

from hierarchy import ranked_tree

EPS = 1.e-8


@dataclass
class RayProjection:
    reference: np.ndarray
    depth: np.ndarray
    interval: AnchorInterval | None

    def project(self, dimensions):
        if self.interval is None:
            return self.reference
        target = self.reference.copy()
        target[3:6] = dimensions
        return self.interval.project(target)

    def anchor_box(self, dimensions):
        # Keep the old arithmetic and no-op identity for the reference selection.
        if self.interval is None:
            return self.reference
        size = self.reference[3:6]
        span = np.minimum(size, np.maximum(dimensions, self.interval.required))
        move = self.interval.mode * (span - size) / 2
        box = self.reference.copy()
        box[:2] += axes(box[6])[:2, :2] @ move[:2]
        box[2] += move[2]
        box[3:6] = span
        return box if np.max(np.abs(box - self.reference)) > EPS else self.reference


def project(reference, measured, rays, transform, counts):
    counts["ray_casts"] += 1
    depth = live.first_depth(reference, rays, transform)
    if not np.any(depth > 0):
        return RayProjection(reference, depth, None)
    eye, fit, entries = live.protected_points(reference, measured, rays, depth, transform)
    half = reference[3:6] / 2
    mode = np.r_[(eye[:2] < -half[:2]).astype(float) - (eye[:2] > half[:2]), 1.]
    if (np.abs(eye) <= half + EPS).all():
        return RayProjection(reference, depth, None)
    points = np.r_[fit, entries]
    low, high = points.min(0), points.max(0)
    required = np.where(mode > 0, half + high + EPS, np.where(
        mode < 0, half - low + EPS, 2 * (np.maximum(-low, high) + EPS)))
    return RayProjection(reference, depth, AnchorInterval(reference, mode, required))


def pick_anchor(hypotheses, dimensions, window, spec, transform, size, rays, span, counts):
    pca, qwen = hypotheses
    candidates = [r.anchor_box(dimensions) for r in hypotheses]
    counts["pose_rank"] += 1
    scores = [None, None] if window is None else [
        projection_overlap(b, window, spec, transform, size) for b in candidates]
    a, b = (0. if s is None else s for s in scores)
    if a != b:
        index = int(b > a)
    else:
        cap = max(.1, .5 * min(span[:2]))
        costs = [float(np.where(r.depth > 0, np.minimum(abs(r.depth - rays[:, 2]), cap), cap).sum())
                 for r in (pca, qwen)]
        index = int(costs[1] < costs[0] - 1.e-12 * len(rays) * cap)
    return candidates[index], ("pca", "qwen")[index], candidates[index] is not hypotheses[index].reference


def pool(frame, replies, *, tree=False, protected=True):
    counts = dict(ray_casts=0, pose_builds=0, pose_rank=0, raw_reads=0, region_graphs=0, rollbacks=0)
    base = dict(box=None, route="H", applicable=False, readout="missing_3d",
                selection_rays=0, heading=None, extent_corrected=False)
    raw, pixels = (replies[k]["value"] for k in ("3d", "2d"))
    if raw is None:
        return [None], None, base, counts
    raw = np.asarray(raw, float)
    spec, size, transform = g.camera(frame)
    upright, rotation = g.to_sensor(raw, transform)
    if pixels is None:
        return [upright.tolist()], None, dict(base, box=upright.tolist(), readout="A"), counts
    target, suffix = frame["target"], frame["suffix"]
    counts["raw_reads"] += 1
    uv, returns = g.raw_returns(frame, spec, size)
    window = np.asarray(pixels, float) * np.tile(size, 2) / 1000.
    rectangle = visible_rectangle(window, size)
    central, cells = g.z_buffer(uv, returns, np.flatnonzero(g.inside(uv, window, .5)))
    central = central[g.reserve(cells) == 0]
    camera = g.model_to_camera_matrix(spec)
    inverse, inverse_camera = np.linalg.inv(transform), np.linalg.inv(camera)
    eye = inverse_camera[:3, 3]
    span = upright[3:6]
    vertical = int(np.argmax(np.abs(rotation[2])))
    dimensions = np.r_[np.sort(np.delete(raw[3:6], vertical))[::-1], raw[3+vertical]]
    regions, captured = [], None
    selected = extra = np.empty((0, 3))
    cr = False
    if len(central) >= MIN_RETURNS:
        ids, cells = g.z_buffer(uv, returns, np.arange(len(uv)))
        partition = g.reserve(cells)
        fit = partition == 0
        in_window = g.inside(uv[ids], window)
        xyz = g.rigid_xyz(returns, inverse_camera)
        fit_returns = xyz[np.r_[ids[fit], central]]
        rank = ranked_tree if tree else ranked_regions

        def bind(sample, hold=None):
            counts["region_graphs"] += 1
            ground = g.regions.terrain(sample) if len(sample) else np.full(3, np.nan)
            return rank(sample, ground, FOUR_SCALES, fit_returns, in_window[fit], hold)

        if live.vehicle_reply(replies["2d"]):
            sample, _ = g.fit_sample(frame, spec, size)
            if len(sample) >= 9:
                pick = ids[(partition == 1) & in_window]
                held = ids[(partition == 2) & in_window]
                options = bind(sample, xyz[np.r_[pick, held]])
                if options:
                    captured = options[0].points
                    mask = options[0].selection
                    selected = returns[pick[mask[:len(pick)]]]
                    base["selection_rays"] = len(selected)
                    if len(selected) >= MIN_RETURNS:
                        regions, cr = options, True
                        extra = returns[held[mask[len(pick):]]]
        if not cr:
            regions = bind(g.model_sample(frame))
            if regions:
                captured = regions[0].points
    initial = None
    if not cr:
        if regions:
            p = regions[0]
            initial = g.sensor_frame_box(complete_h(p.points, p.ground, span), target, suffix).tolist()
            base.update(box=initial, readout="H")
        else:
            initial = a_box(raw, window, central, returns, spec, transform).tolist()
            base.update(box=initial, readout="A")
        if rectangle is None:
            return [initial], None, base, counts

    measured = np.empty((0, 3)) if captured is None else g.rigid_xyz(captured, inverse @ camera)
    if not cr:
        picks, cells = g.z_buffer(uv, returns, np.flatnonzero(g.inside(uv, rectangle)))
        split = g.reserve(cells)
        if len(measured):
            depths = g.rigid_xyz(measured, transform)[:, 2]
        else:
            middle = returns[picks[g.inside(uv[picks], rectangle, .55) & (split == 0)], 2]
            depths = middle if len(middle) else returns[picks, 2]
        if len(depths):
            close = abs(returns[picks, 2] - np.median(depths)) <= max(.4, float(dimensions.max()) * .75)
            if not len(measured):
                measured = g.rigid_xyz(returns[picks[close & (split == 0)]], inverse)
            selected = sample_rows(returns[picks[close & (split == 1)]], 128)
            extra = sample_rows(returns[picks[close & (split == 2)]], 128)

    support = sample_rows(measured, 320)
    primary = regions[0] if regions else None
    if primary is None:
        if len(support) < 3:
            return [initial], None, base, counts
        span = dimensions
        qwen = upright[6]
        centered = support[:, :2] - support[:, :2].mean(0)
        _, vectors = np.linalg.eigh(centered.T @ centered)
        pca = np.arctan2(vectors[1, -1], vectors[0, -1])
    else:
        pca = pca_heading(primary.points, primary.ground, span)
        qwen = upright[6]
        if target == "waymo":
            qwen += np.deg2rad(g.WAYMO_ANGLES[suffix])

    def construct(region, yaw):
        counts["pose_builds"] += 1
        if region is None:
            return anchored(support, inverse[:3, 3], np.asarray(initial[:3]), span, yaw, 0.)
        return g.sensor_frame_box(pose_box(region.points, region.ground, span, yaw, eye), target, suffix)

    cloud = measured if cr else support
    natural = [project(construct(primary, yaw), cloud, selected, transform, counts) for yaw in (pca, qwen)]
    if cr:
        base.update(route="C_ray", applicable=True, readout="C_ray")
        if protected:
            box, heading, corrected = pick_anchor(natural, dimensions, rectangle, spec, transform,
                                                  size, selected, span, counts)
            initial = box.tolist()
            base.update(box=initial, heading=heading, extent_corrected=corrected)
            if rectangle is None:
                return [initial], None, base, counts

    seen = {} if initial is None else {box_key(initial): [initial, True]}

    def add(box, keep=True):
        value = seen.setdefault(box_key(box), [box.tolist(), False])
        value[1] |= keep

    for pose, yaw in zip(natural, (pca, qwen), strict=True):
        rotated = project(construct(primary, yaw + pi/2), cloud, selected, transform, counts)
        for item in (pose, rotated):
            add(item.reference, False)
            fitted = item.project(dimensions)
            if np.any(item.depth > 0):
                counts["ray_casts"] += 1
                if not first_hits_match(item.depth, live.first_depth(fitted, selected, transform)):
                    if not tree:
                        raise ValueError("A projected pose changed the Selection first intersection")
                    fitted = item.reference
                    counts["rollbacks"] += 1
            add(fitted)
    for region in regions[1:]:
        for yaw in (pca_heading(region.points, region.ground, span), qwen):
            add(construct(region, yaw))
    safeguarded = np.r_[selected, extra]
    for pose in natural:
        endpoint = project(pose.reference, cloud, safeguarded, transform, counts)
        if np.any(endpoint.depth > 0):
            lower = endpoint.project(np.zeros(3))
            if (lower[3:6] > 1.e-6).all():
                counts["ray_casts"] += 1
                if first_hits_match(endpoint.depth, live.first_depth(lower, safeguarded, transform)):
                    add(lower)
            add(pose.reference)
    if regions:
        union = np.unique(np.concatenate([r.points for r in regions]), axis=0)
        support = g.rigid_xyz(union, inverse @ camera)
    K, _, distortion, _ = spec.validated()
    case = None if rectangle is None else dict(transform=transform, measured=support, selection=selected,
             prior=dimensions, yaw=float(upright[6]), window=rectangle, first_window=True,
             K=K, dist=distortion, size=size)
    boxes = [box for box, keep in seen.values() if keep]
    if case is None:
        # An invalid image rectangle cannot provide the verifier's image features.
        return [natural[0].anchor_box(dimensions).tolist()], None, base, counts
    return boxes, case, base, counts
