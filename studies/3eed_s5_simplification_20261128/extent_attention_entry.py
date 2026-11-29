"""Registered ExtentAttention1 inference from two frozen Qwen replies."""
from functools import lru_cache
from math import pi
from pathlib import Path
import sys
from threading import Lock
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

import live_2d

STUDIES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIES / name) for name in (
    "3eed_minimal_pipeline_20261128", "3eed_relative_critic_v2_20261128", "3eed_four_paradigms_20261128",
)]
from cray_simple import anchor, horizontal_axes
from extent_core import AnchorRanker, ExtentRanker, box_key, describe_pool, pca_heading, ranked_regions
import minimal
from physical_readout import anchored, interval


BIND_LOCK = Lock()
RAY_TOLERANCE = 1.e-8


def first_hits_match(reference, candidate):
    hits = reference > 0
    return np.array_equal(hits, candidate > 0) and bool(
        np.all(np.abs(reference[hits] - candidate[hits]) <= RAY_TOLERANCE)
    )


def project_extent(reference, observed, selection, dimensions):
    transform = np.asarray(observed["transform"])
    depth = live_2d.live.first_depth(reference, selection, transform)
    if not np.any(depth > 0):
        return reference, None
    bounds = interval(reference, dict(observed, selection=selection))
    target = reference.copy()
    target[3:6] = dimensions
    candidate = bounds.project(target)
    return candidate, depth


def sample_rows(points, cap):
    return points if len(points) <= cap else points[np.linspace(0, len(points) - 1, cap, dtype=int)]


def region_evidence(frame, spec, size, transform, window, prior, context, captured):
    g = minimal.geometry
    if context is not None:
        evidence = context[0]
        return evidence.support_sensor, evidence.selection, evidence.audit

    inverse = np.linalg.inv(transform)
    uv, returns = g.raw_returns(frame, spec, size)
    picks, cells = g.z_buffer(uv, returns, np.flatnonzero(g.inside(uv, window)))
    partition = g.reserve(cells)
    empty = np.empty((0, 3))
    support = empty
    if captured:
        support = g.rigid_xyz(captured[-1], inverse @ g.model_to_camera_matrix(spec))
        depths = g.rigid_xyz(support, transform)[:, 2]
    else:
        central = returns[picks[g.inside(uv[picks], window, .55) & (partition == 0)], 2]
        depths = central if len(central) else returns[picks, 2]
    if not len(depths):
        return support, empty, empty
    close = np.abs(returns[picks, 2] - np.median(depths)) <= max(.4, float(prior.max()) * .75)
    if not len(support):
        support = g.rigid_xyz(returns[picks[close & (partition == 0)]], inverse)
    selection = sample_rows(returns[picks[close & (partition == 1)]], 128)
    extra = sample_rows(returns[picks[close & (partition == 2)]], 128)
    return support, selection, extra


def extent_pool(frame, replies, baseline=None):
    """Generate the exact frozen extent arm without evaluating the other pools."""
    g = minimal.geometry
    stages, captured = {}, []

    def choose(sample, ground, scales, returns, window, selection=None):
        regions = ranked_regions(sample, ground, scales, returns, window, selection)
        stages["H" if selection is None else "C_ray"] = regions
        if not regions:
            return None, None
        captured.append(regions[0].points)
        return regions[0].points, regions[0].selection

    with BIND_LOCK, patch.object(minimal, "choose_region", choose):
        base, context = minimal.predict(frame, replies, audit=True)
    if baseline is not None and base != baseline:
        raise ValueError("ExtentAttention1 and Minimal-D disagree on the reference box")
    initial = base["box"]
    pixels = replies["2d"]["value"]
    if initial is None or pixels is None:
        return [initial], None, base

    spec, size, transform = g.camera(frame)
    window = live_2d.visible_rectangle(np.asarray(pixels, float) * np.tile(size, 2) / 1000., size)
    if window is None:
        return [initial], None, base
    camera = g.model_to_camera_matrix(spec)
    eye = np.linalg.inv(camera)[:3, 3]
    inverse = np.linalg.inv(transform)
    raw = np.asarray(replies["3d"]["value"], float)
    upright, rotation = g.to_sensor(raw, transform)
    vertical = int(np.argmax(np.abs(rotation[2])))
    prior = np.r_[np.sort(np.delete(raw[3:6], vertical))[::-1], raw[3+vertical]]
    measured, selection, extra = region_evidence(frame, spec, size, transform, window, prior, context, captured)
    support = sample_rows(measured, 320)
    regions = stages.get(base["readout"], [])
    primary = regions[0] if regions else None
    if primary is None and len(support) < 3:
        return [initial], None, base
    if primary is None:
        span = prior
        qwen = upright[6]
        centered = support[:, :2] - support[:, :2].mean(0)
        _, vectors = np.linalg.eigh(centered.T @ centered)
        pca = np.arctan2(vectors[1, -1], vectors[0, -1])
    else:
        span = upright[3:6]
        pca = pca_heading(primary.points, primary.ground, span)
        qwen = upright[6]
        if frame["target"] == "waymo":
            qwen += np.deg2rad(g.WAYMO_ANGLES[frame["suffix"]])

    def reference(region, yaw):
        if region is None:
            return anchored(support, inverse[:3, 3], np.asarray(initial[:3]), span, yaw, 0.)
        local = np.c_[region.points[:, :2] @ horizontal_axes(yaw).T, region.points[:, 2]]
        box = anchor(local.min(0), local.max(0), span, yaw, eye, region.ground)
        return g.sensor_frame_box(box, frame["target"], frame["suffix"])

    # Remember each reference's first representation for deterministic deduplication.
    seen = {box_key(initial): [initial, True]}

    def add(box, keep=True):
        stored = seen.setdefault(box_key(box), [box.tolist(), False])
        stored[1] |= keep

    observed = dict(transform=transform, measured=measured if context is not None else support)
    natural_references = []
    for index, yaw in enumerate((pca, pca + pi/2, qwen, qwen + pi/2)):
        ref = reference(primary, yaw)
        add(ref, False)
        projected, depth = project_extent(ref, observed, selection, prior)
        if depth is not None and not first_hits_match(
            depth, live_2d.live.first_depth(projected, selection, transform)
        ):
            raise ValueError("A projected pose changed the Selection first intersection")
        add(projected)
        if index % 2 == 0:
            natural_references.append(ref)
    for region in regions[1:]:
        for yaw in (pca_heading(region.points, region.ground, span), qwen):
            add(reference(region, yaw))
    safeguarded_rays = np.r_[selection, extra]
    for ref in natural_references:
        lower, depth = project_extent(ref, observed, safeguarded_rays, np.zeros(3))
        if depth is not None:
            if (lower[3:6] > 1.e-6).all() and first_hits_match(
                depth, live_2d.live.first_depth(lower, safeguarded_rays, transform)
            ):
                add(lower)
            add(ref)

    if regions:
        union = np.unique(np.concatenate([region.points for region in regions]), axis=0)
        support = g.rigid_xyz(union, inverse @ camera)
    K, _, distortion, _ = spec.validated()
    case = dict(transform=transform, measured=support, selection=selection, prior=prior,
                yaw=float(upright[6]), window=window, first_window=True, K=K, dist=distortion, size=size)
    return [box for box, keep in seen.values() if keep], case, base


@lru_cache(maxsize=2)
def load_ranker(checkpoint, light):
    model = AnchorRanker() if light else ExtentRanker()
    model.load_state_dict(load_file(checkpoint))
    return model.cuda().eval()


@torch.inference_mode()
def evaluate_batch(views, checkpoint, cap, threshold, light):
    packed = [extent_pool(frame, replies, baseline) for frame, replies, baseline in views]
    counts = [len(pool) for pool, _, _ in packed]
    if not all(1 <= count <= cap for count in counts):
        raise ValueError(f"Locked candidate cap exceeded: {max(counts)} > {cap}")
    if not packed or max(counts) == 1:
        return [dict(base, verifier_replaced=False, verifier_candidates=1, verifier_utility=None)
                for _, _, base in packed]
    nodes = np.zeros((len(packed), cap, 14), np.float32)
    edge_shape = (cap, 8) if light else (cap, cap, 8)
    edges = np.zeros((len(packed), *edge_shape), np.float32)
    for i, ((pool, case, _), count) in enumerate(zip(packed, counts, strict=True)):
        if count == 1:
            continue
        x, e = describe_pool(case, pool, light)
        nodes[i, :count] = x
        if light:
            edges[i, :count] = e
        else:
            edges[i, :count, :count] = e
    mask = np.arange(cap)[None] < np.asarray(counts)[:, None]
    x, e, valid = (torch.as_tensor(value, device="cuda") for value in (nodes, edges, mask))
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        scores = load_ranker(checkpoint, light)(x, e, valid)
        relative = (scores[:, 1:] - scores[:, :1]).masked_fill(~valid[:, 1:], -torch.inf)
        value, index = relative.max(1)
        scores_and_indices = torch.stack((value, index + 1), 1).cpu().tolist()
    finally:
        torch.set_float32_matmul_precision(precision)
    result = []
    for (pool, _, base), (score, index) in zip(packed, scores_and_indices, strict=True):
        replaced = score > threshold
        result.append(dict(base, box=pool[int(index)] if replaced else pool[0],
                           verifier_replaced=replaced, verifier_candidates=len(pool),
                           verifier_utility=score if len(pool) > 1 else None))
    return result


def predict(frame, replies, *, checkpoint, cap, threshold, baseline=None):
    return predict_batch([(frame, replies, baseline)], checkpoint=checkpoint, cap=cap, threshold=threshold)[0]


def predict_light(frame, replies, *, checkpoint, cap, threshold, baseline=None):
    return predict_light_batch([(frame, replies, baseline)], checkpoint=checkpoint, cap=cap, threshold=threshold)[0]


def predict_batch(views, *, checkpoint, cap, threshold):
    return evaluate_batch(views, checkpoint, cap, threshold, light=False)


def predict_light_batch(views, *, checkpoint, cap, threshold):
    return evaluate_batch(views, checkpoint, cap, threshold, light=True)
