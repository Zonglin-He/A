"""Read one image-level ground-polygon answer from frozen Qwen per RGB."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

PROMPT = (
    "Trace the visible ground in this RGB image using up to three simple polygons. "
    "Include only confidently visible road, pavement, sidewalk, gravel, soil or grass at ground level. "
    "Do not draw through or include any vehicle, pedestrian, roof, wall, raised object, "
    "sky or occluded ground. Leave uncertain pixels out. Each polygon must have 3 to 8 "
    "boundary vertices in order around the perimeter. Use integer image coordinates "
    "normalized from 0 to 1000, origin at the top left. Return only JSON, for example "
    '{"ground_polygons":[[[0,820],[290,730],[320,970],[0,999]]]}. '
    'If no ground is confidently visible, return {"ground_polygons":[]}.'
)
BATCH = 24
MAX_TOKENS = 192
MAX_POLYGONS = 3
MAX_VERTICES = 8


def parse(raw):
    doc = raw.strip()
    if doc.startswith("```") and doc.endswith("```"):
        doc = doc.split("\n", 1)[-1][:-3].strip()
    try:
        value = json.loads(doc)
    except ValueError:
        return [], "invalid_json"
    polygons = value.get("ground_polygons") if isinstance(value, dict) else None
    if not isinstance(polygons, list) or len(polygons) > MAX_POLYGONS:
        return [], "invalid_polygons"
    if not polygons:
        return [], "empty"
    valid = []
    for polygon in polygons:
        if not isinstance(polygon, list):
            continue
        if len(polygon) >= 2 and polygon[0] == polygon[-1]:
            polygon = polygon[:-1]
        if not 3 <= len(polygon) <= MAX_VERTICES:
            continue
        if not all(isinstance(pt, list) and len(pt) == 2
                   and all(type(x) is int and 0 <= x <= 1000 for x in pt) for pt in polygon):
            continue
        if len(set(map(tuple, polygon))) < 3:
            continue
        p = np.asarray(polygon)
        x, y = p.T
        if x @ np.roll(y, -1) == y @ np.roll(x, -1):
            continue
        valid.append(polygon)
    return valid, ("ok" if len(valid) == len(polygons) else "partial" if valid else "invalid_polygons")


def rasterize(polygons, shape):
    """Index the native pre-merge grid by testing each patch centre in RGB space."""
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    x, y = (xx + .5) * 1000 / w, (yy + .5) * 1000 / h
    mask = np.zeros(shape, dtype=bool)
    for vertices in polygons:
        inside = np.zeros(shape, dtype=bool)
        on_edge = np.zeros(shape, dtype=bool)
        for (a, b), (c, d) in zip(vertices, vertices[1:] + vertices[:1]):
            cross = (x - a) * (d - b) - (y - b) * (c - a)
            on_edge |= ((abs(cross) < 1e-8) & (x >= min(a, c)) & (x <= max(a, c))
                        & (y >= min(b, d)) & (y <= max(b, d)))
            if d != b:
                inside ^= ((b > y) != (d > y)) & (x < a + (y - b) * (c - a) / (d - b))
        mask |= inside | on_edge
    return mask.ravel()


def decode_batch(processor, model, items, prompt):
    from PIL import Image
    import torch
    from full_val import digest

    photos = []
    for key, name, size, _ in items:
        assert digest(Path(name)) == key, name
        with Image.open(name) as image:
            assert image.size == tuple(size)
            photos.append(image.convert("RGB"))
    data = processor(text=[prompt] * len(photos), images=photos, padding=True, return_tensors="pt").to("cuda")
    try:
        answer = model.generate(**data, max_new_tokens=MAX_TOKENS, do_sample=False)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
    else:
        replies = processor.batch_decode(answer[:, data.input_ids.shape[1]:], skip_special_tokens=True)
        output = {}
        for item, raw, (t, h, w) in zip(items, replies, data.image_grid_thw.tolist(), strict=True):
            key, _, size, shape = item
            assert t == 1 and [h, w] == shape
            polygons, status = parse(raw)
            output[key] = dict(size=size, grid=shape, polygons=polygons, status=status, raw=raw)
        return output
    del data
    torch.cuda.empty_cache()
    half = len(items) // 2
    return decode_batch(processor, model, items[:half], prompt) | decode_batch(processor, model, items[half:], prompt)


def consume(run, plan, digest, read, *, complete):
    folder = run / "vision"
    members, stamps = {}, {}
    for offset in range(0, len(plan["images"]), BATCH):
        path = folder / f"{offset:05d}.json"
        if not path.is_file() and not complete:
            continue
        rec = read(path)
        items = plan["images"][offset:offset+BATCH]
        assert rec["plan"] == digest(run / "plan.json")
        assert list(rec["members"]) == [item[0] for item in items]
        for (key, _, size, grid), val in zip(items, rec["members"].values(), strict=True):
            assert val["size"] == size and val["grid"] == grid
        members.update(rec["members"])
        stamps[path.name] = digest(path)
    return members, stamps


def generate(run, plan):
    import torch
    from full_val import WORK, blind, digest, read, source_paths, write

    source_paths(WORK / "assets/upstream-3eed")
    from common import MODEL
    from run_full_qwen import load_model

    sys.addaudithook(blind)
    pins = plan["pins"]["model"]
    assert pins["config"] == digest(MODEL / "config.json")
    assert pins["processor"] == digest(MODEL / "preprocessor_config.json")
    folder = run / "vision"
    folder.mkdir(exist_ok=True)
    pin = digest(run / "plan.json")
    known, _ = consume(run, plan, digest, read, complete=False)
    processor = model = None
    stats = Counter(v["status"] for v in known.values())
    with torch.inference_mode():
        for offset in range(0, len(plan["images"]), BATCH):
            path = folder / f"{offset:05d}.json"
            if path.is_file():
                continue
            if model is None:
                processor, model, _ = load_model(MODEL)
                prompt = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
                    tokenize=False, add_generation_prompt=True)
            start = perf_counter()
            records = decode_batch(processor, model, plan["images"][offset:offset+BATCH], prompt)
            write(path, dict(plan=pin, members=records, seconds=perf_counter()-start))
            stats.update(v["status"] for v in records.values())
            if offset % (5*BATCH) == 0 or offset+BATCH >= len(plan["images"]):
                print("Ground polygons", sum(stats.values()), len(plan["images"]), dict(stats), flush=True)
    _, stamps = consume(run, plan, digest, read, complete=True)
    write(folder / "seal.json", dict(plan=pin, stamps=stamps, images=len(plan["images"]),
                                    status=stats, labels_read=False))
