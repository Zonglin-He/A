"""Blind Qwen part localization and calibrated association to observed top returns."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from boundary_geometry import BASE, DIAGNOSIS, HERE, QP, RUN, TOP, context, design, six
from mechanism_inputs import init_worker
from panels import REVISION, read_inputs
from read_semantic_boundary import OUT as MARKED_PANEL


OUT = RUN / "top-structure-localization"
ROLES = ("extremal", "interior")
PROMPT = (
    "The first image is the original scene. The second image is a crop around the object named below. "
    "Use the first image for context. In the SECOND image localize two kinds of structures on that same object. "
    "extremal: points on a visible exterior structure that reaches the complete object's upper boundary along "
    "the physical vertical axis. Use physical height, not just the highest pixel in the image. "
    "interior: points on a visible structure of the same object that is below that outer extremum. "
    "For each, give the actual structural part name and 1 to 3 points that visibly fall on that part. "
    "If the part cannot be located or its relation to the boundary is uncertain, use null for that entry. "
    "Coordinates are normalized integers from 0 to 1000 relative to the SECOND image only, x right, y down. "
    'Return only one JSON object in this format: '
    '{"extremal":{"part":"part name","points":[[x,y]]},"interior":{"part":"part name","points":[[x,y]]}}. '
    "Target: "
)


def mismatch_rank(row):
    return sha256(("top-part-donor-v1|" + row["uid"]).encode()).hexdigest()


def crop_bounds(roi, size):
    roi = np.asarray(roi)
    center = (roi[:2] + roi[2:]) / 2
    half = np.maximum(.80 * (roi[2:] - roi[:2]), 36)
    lo = np.maximum(0., np.floor(center - half)).astype(int)
    hi = np.minimum(size, np.ceil(center + half)).astype(int)
    return lo, hi


def prepare_case(args):
    panel, item, p, qp = args
    assert item["uid"] == p["uid"] == qp["uid"]
    scene, xyz, ids, plane = context(item, qp)
    yaw = p["boxes"]["P"][6]
    problem, weights, _, _ = design(scene, xyz, ids, plane, yaw)
    axes, _, origin, bounds = problem[:4]
    positions = (xyz[ids] - origin) @ axes
    near = np.abs(positions[:, 2] - bounds[1, 2]) <= 2 * six.FACE_SIGMA
    top_row = np.flatnonzero(problem[6][:, TOP] > 0)
    assert len(top_row) == 1 and near.sum() >= 2
    rgb = Path(item["frame"]["rgb"])
    with Image.open(rgb) as image:
        lo, hi = crop_bounds(scene.window, image.size)
    uv = (scene.uv[ids[near]] - lo) / (hi - lo)
    uv = uv[((uv >= 0.) & (uv <= 1.)).all(1)]
    if len(uv) < 2:
        return None
    return dict(uid=item["uid"], panel=panel, rgb=str(rgb), rgb_sha=BASE.digest(rgb), crop=[*map(int, lo), *map(int, hi)],
                text=item["frame"]["text"], anchor=float(bounds[1, 2] + (origin @ axes)[2]),
                geometry=float(weights[0][top_row[0]]), returns=uv.tolist())


def bank(root, name, p):
    file = root / f"{p}.predictions.json"
    assert BASE.digest(file) == BASE.read(root / name)["panels"][p]["payload"]
    return {x["uid"]: x for x in BASE.read(file)}


def prepare():
    sys.addaudithook(BASE.blind)
    OUT.mkdir(parents=True, exist_ok=True)
    source = MARKED_PANEL / "inputs.json"
    assert BASE.digest(source) == BASE.read(MARKED_PANEL / "input-seal.json")["inputs"]
    allowed = defaultdict(set)
    for row in BASE.read(source):
        allowed[row["panel"]].add(row["uid"])
    items, _ = read_inputs()
    jobs = []
    for p, qs in items.items():
        frozen_p, frozen_qp = bank(DIAGNOSIS, "seal.json", p), bank(QP, "predictions.seal.json", p)
        jobs.extend((p, q, frozen_p[q["uid"]], frozen_qp[q["uid"]]) for q in qs if q["uid"] in allowed[p])
    with ProcessPoolExecutor(7, initializer=init_worker) as pool:
        rows = [r for r in pool.map(prepare_case, jobs, chunksize=5) if r is not None]
    BASE.write(OUT / "inputs.json", rows)
    BASE.write(OUT / "input-seal.json", dict(
        code=BASE.digest(Path(__file__)), source=BASE.digest(source), inputs=BASE.digest(OUT / "inputs.json"),
        distribution=dict(Counter(r["panel"] for r in rows)), n=len(rows), labels_read=False))
    print(f"Sealed {len(rows)} top-structure queries", flush=True)


def decode(reply):
    start, end = reply.find("{"), reply.rfind("}")
    try:
        parsed = json.loads(reply[start:end + 1])
    except ValueError:
        return None
    if not isinstance(parsed, dict) or parsed.keys() != set(ROLES):
        return None
    roles = {}
    for role in ROLES:
        entry = parsed[role]
        if entry is None:
            roles[role] = None
            continue
        if not isinstance(entry, dict):
            return None
        name, points = entry.get("part"), entry.get("points")
        if not isinstance(name, str) or not name.strip() or not isinstance(points, list):
            return None
        good = []
        for xy in points[:3]:
            if (isinstance(xy, list) and len(xy) == 2
                    and all(type(x) in (int, float) and 0 <= x <= 1000 for x in xy)):
                if xy not in good:
                    good.append(xy)
        if not good:
            return None
        roles[role] = dict(part=name.strip(), points=good)
    return roles


def infer():
    import torch

    sys.addaudithook(BASE.blind)
    six.base.tf.configure()
    sys.path.insert(0, str(HERE.parent / "3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION as actual
    from run_full_qwen import load_model

    assert actual == REVISION
    pin = BASE.read(OUT / "input-seal.json")
    assert not pin["labels_read"] and pin["inputs"] == BASE.digest(OUT / "inputs.json")
    assert pin["code"] == BASE.digest(Path(__file__))
    processor, model, _ = load_model(MODEL)
    jobs = BASE.read(OUT / "inputs.json")
    answers = []
    for start in range(0, len(jobs), 8):
        images, prompts = [], []
        batch = jobs[start:start + 8]
        for r in batch:
            assert BASE.digest(Path(r["rgb"])) == r["rgb_sha"]
            with Image.open(r["rgb"]) as rgb:
                full = rgb.convert("RGB")
                crop = full.crop(r["crop"])
                full.thumbnail((896, 672), Image.Resampling.LANCZOS)
                images += [full, crop]
            msg = [{"role": "user", "content": [
                {"type": "image"}, {"type": "image"}, {"type": "text", "text": PROMPT + r["text"]}]}]
            prompts.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        encoded = processor(text=prompts, images=images, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(**encoded, do_sample=False, max_new_tokens=150)
        text = processor.batch_decode(generated[:, encoded.input_ids.shape[1]:], skip_special_tokens=True)
        for row, raw in zip(batch, text, strict=True):
            answers.append(dict(uid=row["uid"], panel=row["panel"], structures=decode(raw), raw=raw))
        print(f"Structured localizations {len(answers)}/{len(jobs)}", flush=True)
    BASE.write(OUT / "answers.json", answers)
    BASE.write(OUT / "answer-seal.json", dict(
        revision=REVISION, code=BASE.digest(Path(__file__)), inputs=BASE.digest(OUT / "input-seal.json"),
        payload=BASE.digest(OUT / "answers.json"), queries=len(answers), labels_read=False))


def association(returns, structure):
    """Relative nearest-part distance, bounded by [-1, 1]."""
    if structure is None or any(structure[role] is None for role in ROLES):
        return None
    uv = np.asarray(returns)
    distances = []
    for role in ROLES:
        points = np.asarray(structure[role]["points"]) / 1000.
        distance = np.linalg.norm(uv[:, None, :] - points, axis=-1).min(axis=1)
        distances.append(np.median(distance))
    top, interior = distances
    return float((interior - top) / (top + interior)) if top + interior > 0 else 0.


def align():
    sys.addaudithook(BASE.blind)
    manifest = BASE.read(OUT / "answer-seal.json")
    assert not manifest["labels_read"] and manifest["revision"] == REVISION
    assert manifest["code"] == BASE.digest(Path(__file__))
    assert manifest["inputs"] == BASE.digest(OUT / "input-seal.json")
    assert manifest["payload"] == BASE.digest(OUT / "answers.json")
    assert BASE.read(OUT / "input-seal.json")["inputs"] == BASE.digest(OUT / "inputs.json")
    groups = defaultdict(list)
    for row, reply in zip(BASE.read(OUT / "inputs.json"), BASE.read(OUT / "answers.json"), strict=True):
        assert (row["panel"], row["uid"]) == (reply["panel"], reply["uid"])
        groups[row["panel"]].append(row | {"structures": reply["structures"]})
    rows = []
    for p, group in groups.items():
        group.sort(key=mismatch_rank)
        valid = [r for r in group if association(r["returns"], r["structures"]) is not None]
        donors = {}
        if len({r["rgb"] for r in valid}) > 1:
            # Keep the valid-response support fixed across real and mismatched knowledge.
            n = len(valid)
            shift = max(range(1, n), key=lambda s: sum(
                r["rgb"] != valid[(i + s) % n]["rgb"] for i, r in enumerate(valid)))
            donors = {r["uid"]: valid[(i + shift) % n] for i, r in enumerate(valid)
                      if r["rgb"] != valid[(i + shift) % n]["rgb"]}
        scored = []
        for row in group:
            donor = donors.get(row["uid"])
            q = association(row["returns"], row["structures"])
            mismatch = association(row["returns"], donor["structures"]) if donor else None
            geometry = row["geometry"]
            scored.append(dict(uid=row["uid"], panel=p, anchor=row["anchor"], geometry=geometry,
                               semantic=q, mismatch=mismatch, donor=None if donor is None else donor["uid"],
                               parsed=row["structures"] is not None, n_returns=len(row["returns"])))
        matched = sorted((r for r in scored if r["mismatch"] is not None),
                         key=lambda r: (-r["geometry"], r["uid"]))
        kept = sum(r["semantic"] > 0 for r in matched)
        best = {r["uid"] for r in matched[:kept]}
        for r in scored:
            r["geometry_keep"] = None if r["mismatch"] is None else r["uid"] in best
        rows.extend(scored)
    BASE.write(OUT / "aligned.json", rows)
    BASE.write(OUT / "alignment-seal.json", dict(
        code=BASE.digest(Path(__file__)), answer=BASE.digest(OUT / "answer-seal.json"),
        payload=BASE.digest(OUT / "aligned.json"), labels_read=False))
    print("Sealed association and mismatch scores", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "infer", "align"))
    {"prepare": prepare, "infer": infer, "align": align}[cli.parse_args().stage]()
