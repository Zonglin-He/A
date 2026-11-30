"""Measure amodal ambiguity by changing one face with ray signatures held fixed."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np

from cross_check import EPS, HERE, cell_groups, six
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets
from run_reliability import QP, archive
from mechanism_inputs import init_worker

BASE = six.base
CACHE = BASE.WORK / "runs/3eed-ray-checked-reconstruction-20261130" / "ambiguity-probe"
CORNER_SIGNS = np.asarray(list(product((-.5, .5), repeat=3)))
EXPANSION = .25
MIN_HIT_CELLS = 3
MAX_IMAGE_EDGE_CHANGE_PX = 2.


def image_edges(box, axes, camera, size):
    local = CORNER_SIGNS * np.asarray(box[3:6])
    corners = local @ axes.T + np.asarray(box[:3])
    pixels = corners @ camera[:, :3].T + camera[:, 3]
    if (pixels[:, 2] <= six.NEAR_DEPTH).any():
        return None
    xy = pixels[:, :2] / pixels[:, 2:3]
    return np.clip(np.r_[xy.min(axis=0), xy.max(axis=0)], 0., np.tile(size, 2))


def probe(args):
    from trace_pairs import box_axes, first_depth

    item, previous = args
    assert item["uid"] == previous["uid"]
    reference = previous["boxes"]["1.0"]
    row = dict(uid=item["uid"], measured=False, reference=reference, edits=[], rank=None)
    if not previous["support"] or reference is None:
        return row
    six.base.tf.configure()
    frame, replies = item["frame"], item["answers"]
    scene, _ = six.lite.prepare(frame, replies, None)
    g = scene.evidence.g
    world = g.rigid_xyz(scene.rays, np.linalg.inv(scene.transform))
    selected, _ = six.bind(scene.uv, scene.rays, world, scene.window, g.regions.terrain)
    assert sha256(np.sort(selected).astype("<i8").tobytes()).hexdigest() == previous["support_digest"]
    rays = scene.rays[selected]
    membership, _, _ = cell_groups(scene.uv[selected])
    depth = first_depth(np.asarray(reference), rays, scene.transform)
    if len(np.unique(membership[depth > 0])) < MIN_HIT_CELLS:
        return row
    row["measured"] = True
    row["rank"] = previous["spectral"]["rank"]
    axes = box_axes(reference[6])
    k, _, distortion, _ = scene.spec.validated()
    candidate_camera = k @ scene.transform[:3]
    envelope = None if np.any(distortion) else image_edges(reference, axes, candidate_camera, scene.size)
    observed_edge = np.r_[scene.window[:2], scene.size - scene.window[2:]] > six.TRUNCATION * np.tile(scene.size, 2)
    for axis, side in product(range(3), (-1, 1)):
        edit = np.asarray(reference).copy()
        d = EXPANSION * edit[3 + axis]
        edit[3 + axis] += d
        edit[:3] += side * d / 2 * axes[:, axis]
        other = first_depth(edit, rays, scene.transform)
        if not np.array_equal(depth > 0, other > 0) or np.max(abs(depth - other), initial=0.) > EPS:
            continue
        other_envelope = image_edges(edit, axes, candidate_camera, scene.size) if envelope is not None else None
        same_projection = bool(other_envelope is not None and observed_edge.any() and
                               np.max(abs(envelope[observed_edge] - other_envelope[observed_edge]))
                               <= MAX_IMAGE_EDGE_CHANGE_PX)
        row["edits"].append(dict(box=edit.tolist(), axis=axis, side=side, similar_image=same_projection))
    return row


def score_probe(args):
    from metrics import box_geometry, oriented_iou

    row, gt, panel = args
    t = box_geometry(gt["box"][:7])
    ref = oriented_iou(t, box_geometry(row["reference"])) if row["reference"] is not None else 0.
    results = [(oriented_iou(t, box_geometry(e["box"])) - ref, e["similar_image"]) for e in row["edits"]]
    return dict(measured=row["measured"], candidates=len(results), rank=row["rank"],
                platform=panel, changes=results)


def describe(rows):
    easy = [r for r in rows if r["measured"]]
    ambiguous = [r for r in easy if r["changes"]]
    joint = [r for r in ambiguous if any(d[1] for d in r["changes"])]
    spread = [max(abs(d[0]) for d in r["changes"]) for r in ambiguous]
    joint_spread = [max(abs(d[0]) for d in r["changes"] if d[1]) for r in joint]
    return dict(queries=len(rows), with_hit_cells=len(easy), exact_ray= len(ambiguous),
                same_ray_and_image_2px=len(joint), full_rank_among_exact_ray=sum(r["rank"] == 6 for r in ambiguous),
                exact_ray_difference_5pp=sum(d >= .05 for d in spread),
                same_ray_and_image_difference_5pp=sum(d >= .05 for d in joint_spread),
                exact_ray_median_largest_iou_delta_pp=100 * float(np.median(spread)) if spread else None,
                same_ray_and_image_median_delta_pp=100 * float(np.median(joint_spread)) if joint_spread else None)


def manifest():
    return dict(code=BASE.digest(Path(__file__)), qp=BASE.digest(QP / "predictions.seal.json"),
                expanded_by=EXPANSION, tolerance_m=EPS, min_reference_hit_cells=MIN_HIT_CELLS,
                max_image_edge_change_px=MAX_IMAGE_EDGE_CHANGE_PX, training_steps=0, new_model_calls=0)


def build():
    sys.addaudithook(BASE.blind)
    archive()
    groups, _ = read_inputs()
    CACHE.mkdir(parents=True, exist_ok=True)
    receipts = {}
    with ProcessPoolExecutor(8, initializer=init_worker) as pool:
        for p, items in groups.items():
            previous = BASE.read(QP / f"{p}.predictions.json")
            rows = list(pool.map(probe, zip(items, previous, strict=True), chunksize=14))
            out = CACHE / f"{p}.predictions.json"
            BASE.write(out, rows)
            receipts[p] = BASE.digest(out)
            print(p, len(rows), "one-face probes sealed", flush=True)
    BASE.write(CACHE / "seal.json", dict(protocol=manifest(), panels=receipts, labels_read=False))


def score():
    archive()
    receipt = BASE.read(CACHE / "seal.json")
    assert receipt["protocol"] == manifest() and not receipt["labels_read"]
    groups, _ = read_inputs()
    records = {}
    for p in groups:
        file = CACHE / f"{p}.predictions.json"
        assert receipt["panels"][p] == BASE.digest(file)
        records[p] = BASE.read(file)
    install_scoring_geometry()
    data = {}
    with ProcessPoolExecutor(8, initializer=init_worker) as pool:
        for p, rows in records.items():
            gt = targets(p, groups[p])
            arguments = ((r, gt[r["uid"]], p) for r in rows)
            data[p] = list(pool.map(score_probe, arguments, chunksize=24))
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"] + data["mono-train"]
    BASE.write(HERE / "ambiguity-results.json", dict(protocol=manifest(), seal=BASE.digest(CACHE / "seal.json"),
                                                   panels={p: describe(rows) for p, rows in data.items()}))


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
