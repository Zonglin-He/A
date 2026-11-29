"""Replay frozen S5 candidates and extract a disjoint ray observation."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_s5_simplification_20261128"))
from pool_ablation import CAP, cache_geometry
from provenance import ROOT, RUN as VERIFIER_RUN, V2_SOURCE, digest, read, retain, runtime, write
from prepare_blind import prepare
from lean_geometry import describe

RUN = ROOT / "runs/verifier-tta-20261129"


def spatial_hash(cells):
    return (cells[:, 0] * 73856093) ^ (cells[:, 1] * 19349663)


def partition(old, cells):
    part = old(cells)
    return np.where((part == 2) & (((spatial_hash(cells) >> 2) & 1) == 1), 3, part)


def adaptation_rays(frame, replies, rank_call, regions, reserve):
    from cray_simple import geometry as g, region_catalog

    sample, ground, scales, _, _, _ = rank_call
    radii, assignment, births = region_catalog(sample, ground, scales)
    primary = regions[0].points
    region_id = next(i for i, level in enumerate(births) if np.array_equal(sample[assignment[level] == i], primary))
    spec, size, transform = g.camera(frame)
    uv, returns = g.raw_returns(frame, spec, size)
    ids, cells = g.z_buffer(uv, returns, np.arange(len(returns)))
    old = reserve(cells)
    parts = partition(reserve, cells)
    assert np.array_equal(old == 0, parts == 0) and np.array_equal(old == 1, parts == 1)
    assert np.all(old[parts == 3] == 2)
    window = np.asarray(replies["2d"]["value"]) * np.tile(size, 2) / 1000.
    take = (parts == 3) & g.inside(uv[ids], window)
    indices, cells = ids[take], cells[take]
    cam_to_model = np.linalg.inv(g.model_to_camera_matrix(spec))
    mapped = g.transfer(sample, g.rigid_xyz(returns[indices], cam_to_model), radii, assignment, births)
    bound = mapped[births[region_id]] == region_id
    return returns[indices[bound]], (spatial_hash(cells[bound]) >> 3) & 1, transform


def pack_features(case, boxes, eligible, uid):
    x, e = np.zeros((CAP, 14), np.float32), np.zeros((CAP, CAP, 8), np.float32)
    count = len(boxes)
    x[:count], e[:count, :count] = describe(case, boxes)
    noisy = x.copy()
    if eligible:
        seed = int(sha256(f"{uid}|consistency-v1".encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        points = np.asarray(case["measured"]).reshape(-1, 3)
        rays = np.asarray(case["selection"]).reshape(-1, 3)
        perturbed_points = points + rng.normal(0., .02, points.shape)
        scale = np.maximum(.10, rays[:, 2] + rng.normal(0., .02, len(rays)))/rays[:, 2]
        perturbation = dict(case, measured=perturbed_points, selection=rays*scale[:, None])
        noisy[:count], _ = describe(perturbation, boxes)
    return x, e, np.arange(CAP) < count, noisy


def s5_case(frame, replies, baseline=None, ground_shift=0.):
    import compact_pool
    import minimal

    g = minimal.geometry
    terrain, reserve = g.regions.terrain, g.reserve
    original_rank = compact_pool.ranked_regions
    binding = {}

    def trace(*args):
        regions = original_rank(*args)
        binding["H" if args[-1] is None else "C_ray"] = args, regions
        return regions

    with ExitStack() as stage:
        if ground_shift:
            def shifted(*args):
                fit = np.asarray(terrain(*args)).copy()
                fit[2] += ground_shift
                return fit
            stage.enter_context(patch.object(g.regions, "terrain", shifted))
        cache_geometry(stage, g)
        stage.enter_context(patch.object(g, "reserve", lambda c: partition(reserve, c)))
        stage.enter_context(patch.object(compact_pool, "ranked_regions", trace))
        base = minimal.predict(frame, replies)
        assert baseline is None or baseline == base
        job = (frame["uid"], dict(frame=frame, raw=replies, target=frame["target"]), dict(outputs=dict(axis_2d=base)))
        case = prepare(job)
        tagged = compact_pool.make(case, frame, replies)["pool"]
        idx = np.flatnonzero(retain(tagged)[:, 1])
        kept = [tagged[i] for i in idx]
        boxes = [p["box"] for p in kept]
        route = base["readout"]
        regions = binding.get(route, (None, []))[1]
        if regions:
            spec, _, transform = g.camera(frame)
            union = np.unique(np.concatenate([r.points for r in regions]), axis=0)
            case = dict(case, measured=g.rigid_xyz(union, np.linalg.inv(transform) @ g.model_to_camera_matrix(spec)))
        eligible = route == "C_ray" and len(boxes) > 1
        depth, measure, folds = np.empty((len(boxes), 0)), np.empty(0), np.empty(0, int)
        if eligible:
            from live_2d import live

            returns, folds, transform = adaptation_rays(frame, replies, *binding[route], reserve)
            measure = returns[:, 2]
            depth = np.stack([live.first_depth(b, returns, transform) for b in np.asarray(boxes)])
        primary = [any(t == "anchor" or t.startswith(("pose/", "size/")) for t in p["sources"]) for p in kept]
        feature = pack_features(case, boxes, eligible, frame["uid"])
    cap = max(.10, .50*min(case["prior"][:2]))
    return dict(boxes=boxes, route=route, primary=primary, ids=idx.tolist(),
                ray_depth=depth.tolist(), ray_measure=measure.tolist(), folds=folds.tolist(), cap=cap), feature
