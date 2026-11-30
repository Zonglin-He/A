"""Ask the same frozen Qwen to identify the structures at marked real returns."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from boundary_geometry import BASE, DIAGNOSIS, HERE, QP, RUN, TOP, context, design, six
from panels import PLATFORMS, REVISION, read_inputs
from mechanism_inputs import init_worker

OUT = RUN / "structure-panel"
LIMIT = 64
MAX_MARKS = 10
COLORS = ("#1adbd1", "#ff7c41", "#e6e828", "#ee6bec", "#8aa3ff")
INTRO = (
    "The left panel is the original scene. The right panel is an enlarged crop of the referred target region. "
    "Colored rings in the crop mark projections of real LiDAR returns. Read the region around each ring group, "
    "not the color itself. An arrow, when present, points outward along the tested 3D axis. "
    "For each group classify the structure at the marks, then separately decide if those returns reach the "
    "complete object's tested outer edge or extremum along that axis. A hood is above the ground yet below a car roof. "
    "A person's shoulder may be visible below their head. Do not assume a visible patch is the complete extremum. "
    "Use unknown when the mark appears occluded, crosses objects, or the 3D extremum is uncertain. "
    "PART digit: 0 unknown; 1 highest roof/head/top structure; 2 hood/trunk/shoulder or lower sloped surface; "
    "3 side/front/rear body; 4 window/wheel/inner detail; 5 background/ground; 6 other target structure. "
    "BOUNDARY digit: 0 uncertain or no reliable match; 1 visible structure inside the tested extremum; "
    "2 return location supported by clearly visible complete extremal evidence. "
    "Give exactly two digits per group in order (part, boundary), no spaces or explanation. "
    "For example, part 2 and boundary 1 is 21. "
)


def rank(key):
    return sha256(("semantic-boundary-fixed-panel|"+str(key)).encode()).hexdigest()


def sample(p, items, diag, qp):
    assert all(a["uid"] == b["uid"] == c["uid"] for a, b, c in zip(items, diag, qp, strict=True))
    eligible = [(a, b, c, p) for a, b, c in zip(items, diag, qp, strict=True)
                if b["supported"] and TOP in b["rows"]]
    if p not in PLATFORMS:
        return sorted(eligible, key=lambda e: rank(e[0]["uid"]))
    groups = defaultdict(list)
    for e in eligible:
        recording = Path(e[0]["frame"]["rgb"]).parents[1].name
        groups[recording].append(e)
    by_recording = [sorted(v, key=lambda x: rank(x[0]["uid"]))
                    for k, v in sorted(groups.items(), key=lambda r: rank(r[0]))]
    return [group[i] for i in range(max(map(len, by_recording), default=0))
            for group in by_recording if i < len(group)][:LIMIT]


def axis_description(side):
    return ("vertical top" if side == TOP else "horizontal lower face" if side % 2 == 0 else "horizontal upper face")


def visual_board(rgb, roi, groups, file):
    width, height = rgb.size
    extent = np.asarray(roi[2:]) - roi[:2]
    center = (np.asarray(roi[2:]) + roi[:2]) / 2
    half = np.maximum(.80 * extent, 36)
    lo = np.maximum(0., np.floor(center - half)).astype(int)
    hi = np.minimum([width, height], np.ceil(center + half)).astype(int)
    full, zoom = rgb.copy(), rgb.crop((*lo, *hi))
    full.thumbnail((560, 485), Image.Resampling.LANCZOS)
    zoom_factor = min(510 / zoom.width, 485 / zoom.height)
    zoom = zoom.resize(tuple(np.maximum(1, np.rint(np.asarray(zoom.size) * zoom_factor)).astype(int)),
                       Image.Resampling.LANCZOS)
    sx = np.asarray(zoom.size) / (hi - lo)
    board = Image.new("RGB", (1100, 525), "#171c23")
    board.paste(full, (12, 32))
    board.paste(zoom, (582, 32))
    pen = ImageDraw.Draw(board)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    pen.text((12, 8), "SCENE", font=font, fill="white")
    pen.text((582, 8), "MARKED RETURNS", font=font, fill="white")

    def pixel(p):
        return np.clip((np.asarray(p) - lo) * sx, 0, np.asarray(zoom.size) - 1) + [582, 32]

    for j, g in enumerate(groups):
        color = COLORS[j]
        marks = np.asarray([pixel(p) for p in g["uv"]])
        radius = 3 + j
        for x, y in marks:
            pen.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
        start, end = pixel(g["arrow"][0]), pixel(g["arrow"][1])
        length = np.linalg.norm(end - start)
        if length > 5:
            direction = (end - start) / length
            middle = start + min(26., length) * direction
            offset = np.array([-direction[1], direction[0]]) * 3.5
            pen.line((tuple(start), tuple(middle)), fill=color, width=2)
            pen.polygon(tuple(map(tuple, (middle, middle - 7 * direction + offset, middle - 7 * direction - offset))),
                        fill=color)
        x, y = marks.mean(axis=0)
        pen.text((x + 6 + 3 * (j % 2), y - 16 + 8 * j), chr(65 + j), font=font, fill=color, stroke_width=2,
                 stroke_fill="black")
        pen.text((760 + j * 61, 8), chr(65 + j), font=font, fill=color)
    board.save(file, format="PNG")


def prepare_case(task):
    item, diag, qp, panel = task
    from boundary_geometry import context

    frm = item["frame"]
    scene, xyz, selected, plane = context(item, qp)
    box = diag["boxes"]["P"]
    problem, _, _, ground = design(scene, xyz, selected, plane, box[6])
    axes, _, origin, bounds = problem[:4]
    points = xyz[selected]
    q = (points - origin) @ axes
    k, _, dist, _ = scene.spec.validated()
    uv = scene.uv[selected]
    evidence = []
    row_ids = sorted(problem[6].argmax(axis=1), key=lambda side: (side != TOP, side))
    for j in row_ids:
        axis = j // 2
        if j == 4 and ground is not None and ground < origin[2] + bounds[0, 2] - 1e-8:
            # The fitted terrain anchor is a different evidence source, not a marked object face.
            continue
        d = np.abs(q[:, axis] - bounds[j % 2, axis])
        near = np.flatnonzero(d <= 2 * six.FACE_SIGMA)
        if len(near) < 2:
            continue
        _, unique = np.unique(np.floor(uv[near] / 3), axis=0, return_index=True)
        seen = near[unique]
        chosen = seen[np.linspace(0, len(seen) - 1, min(MAX_MARKS, len(seen)), dtype=int)]
        anchor = np.median(points[chosen], axis=0)
        step = .45 * axes[:, axis] * (1 if j % 2 else -1)
        cam = np.stack((anchor, anchor + step)) @ scene.transform[:3, :3].T + scene.transform[:3, 3]
        screen = cam @ k.T
        arrow = ((screen[:, :2] / screen[:, 2:3]).tolist() if not np.any(dist) and
                 (screen[:, 2] > six.NEAR_DEPTH).all() else [uv[chosen[0]].tolist()] * 2)
        evidence.append(dict(face=int(j), uv=uv[chosen].tolist(), arrow=arrow,
                             physical_anchor=float(bounds[j % 2, axis] + (origin @ axes)[axis])))
    if not evidence or evidence[0]["face"] != TOP:
        return None
    file = OUT / "cards" / f"{panel}-{item['uid']}.png"
    with Image.open(frm["rgb"]) as rgb:
        visual_board(rgb.convert("RGB"), scene.window, evidence, file)
    hint = " ".join(f"{chr(65 + i)} = {axis_description(g['face'])}." for i, g in enumerate(evidence))
    return dict(uid=item["uid"], panel=panel, board=str(file), sha=BASE.digest(file),
                prompt=INTRO + " Target description: " + frm["text"] + " Groups: " + hint + " Digits: ",
                geometry=[(g["face"], g["physical_anchor"]) for g in evidence], yaw=box[6])


def prepare():
    sys.addaudithook(BASE.blind)
    (OUT / "cards").mkdir(parents=True, exist_ok=True)
    inputs, _ = read_inputs()
    diag = BASE.read(DIAGNOSIS / "seal.json")
    qp = BASE.read(QP / "predictions.seal.json")
    selected = []
    for p, cases in inputs.items():
        filename = f"{p}.predictions.json"
        assert BASE.digest(DIAGNOSIS / filename) == diag["panels"][p]["payload"]
        assert BASE.digest(QP / filename) == qp["panels"][p]["payload"]
        selected += sample(p, cases, BASE.read(DIAGNOSIS / filename), BASE.read(QP / filename))
    with ProcessPoolExecutor(7, initializer=init_worker) as pool:
        candidates = list(pool.map(prepare_case, selected, chunksize=5))
    rows = [r for r in candidates if r is not None]
    BASE.write(OUT / "inputs.json", rows)
    BASE.write(OUT / "input-seal.json", dict(code=BASE.digest(Path(__file__)), inputs=BASE.digest(OUT / "inputs.json"),
        candidates=len(selected), visualized=len(rows), labels_read=False,
        distribution=dict(Counter(r["panel"] for r in rows))))
    print("Frozen structure panel", len(rows), "of", len(selected), flush=True)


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
    jobs = defaultdict(list)
    for x in BASE.read(OUT / "inputs.json"):
        jobs[len(x["geometry"])].append(x)
    tokens = [processor.tokenizer.encode(str(x), add_special_tokens=False) for x in range(7)]
    assert all(len(t) == 1 for t in tokens)
    allowed = [t[0] for t in tokens]
    answers = []
    for n, records in sorted(jobs.items()):
        for start in range(0, len(records), 8):
            images, text = [], []
            batch = records[start:start + 8]
            for r in batch:
                assert BASE.digest(Path(r["board"])) == r["sha"]
                with Image.open(r["board"]) as im:
                    images.append(im.convert("RGB"))
                msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt"]}]}]
                text.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            x = processor(text=text, images=images, padding=True, return_tensors="pt").to("cuda")
            prefix_len = x.input_ids.shape[1]

            def valid_digits(_, ids):
                return allowed if (len(ids) - prefix_len) % 2 == 0 else allowed[:3]

            with torch.inference_mode():
                y = model.generate(**x, do_sample=False, max_new_tokens=2 * n, prefix_allowed_tokens_fn=valid_digits)
            for row, seq in zip(batch, y[:, prefix_len:].tolist(), strict=True):
                assert len(seq) == 2 * n
                values = [allowed.index(x) for x in seq]
                pairs = [values[i:i + 2] for i in range(0, len(values), 2)]
                answers.append(dict(uid=row["uid"], panel=row["panel"], answers={str(k): answer
                               for (k, _), answer in zip(row["geometry"], pairs, strict=True)}))
            print("Structure answers", len(answers), flush=True)
    BASE.write(OUT / "answers.json", answers)
    BASE.write(OUT / "answer-seal.json", dict(code=BASE.digest(Path(__file__)), revision=REVISION,
        inputs=BASE.digest(OUT / "input-seal.json"), answers=BASE.digest(OUT / "answers.json"),
        queries=len(answers), labels_read=False))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=("prepare", "infer"))
    {"prepare": prepare, "infer": infer}[args.parse_args().stage]()
