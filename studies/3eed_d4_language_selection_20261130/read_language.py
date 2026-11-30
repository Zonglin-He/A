"""Read restricted letter logits and native 2D prefill attention from frozen Qwen."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from evaluate import RUN, base, candidate_inputs, stable

COLORS = dict(A=(242, 68, 82), B=(32, 211, 247), C=(239, 208, 55))
BATCH = 8


def marked_image(image, record):
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    radius = max(2, round(min(image.size) / 275))
    badge = max(16, round(min(image.size) * .022))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", badge)
    except OSError:
        font = ImageFont.load_default(size=badge)
    letters = record["letters"]
    for option, letter in zip(record["candidates"], letters, strict=True):
        color = COLORS[letter]
        for x, y in option["marks"]:
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(*color, 190),
                         outline=(0, 0, 0, 210))
    used = []
    for option, letter in zip(record["candidates"], letters, strict=True):
        x, y = option["median"]
        offsets = ((badge, -badge), (-badge, -badge), (badge, badge), (-badge, badge))
        positions = [np.clip([x+dx, y+dy], [badge, badge], [width-badge-1, height-badge-1])
                     for dx, dy in offsets]
        position = max(positions, key=lambda v: min((np.linalg.norm(v-u) for u in used), default=0.))
        used.append(position)
        tx, ty = map(float, position)
        color = COLORS[letter]
        draw.line((x, y, tx, ty), fill=(*color, 245), width=max(1, radius // 2))
        r = badge * .55
        draw.ellipse((tx-r, ty-r, tx+r, ty+r), fill=(23, 24, 29, 255), outline=(*color, 255), width=2)
        draw.text((tx, ty), letter, font=font, fill=(255, 255, 255, 255), anchor="mm")
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def chat(processor, text):
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
        tokenize=False, add_generation_prompt=True,
    )


def choice_prompt(letters, description):
    colors = {"A": "red", "B": "cyan", "C": "yellow"}
    legend = ", ".join(f"{letter} = {colors[letter]} points" for letter in sorted(letters))
    choices = ", ".join(sorted(letters))
    return (
        "The colored points are real LiDAR returns projected onto the RGB image. "
        "Each letter marks a different depth group and may include background. "
        "Based on the image and the description, which group's points are on the referenced object? "
        f"{legend}. Answer with one letter from {choices} only.\nDescription: {description}"
    )


def classify(processor, model, batch):
    prompts = [chat(processor, choice_prompt(letters, text)) for _, letters, text in batch]
    pack = processor(text=prompts, images=[b[0] for b in batch], padding=True, return_tensors="pt").to("cuda")
    logits = model(**pack, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    output = []
    for row, (_, letters, _) in zip(logits, batch, strict=True):
        token_ids = [processor.tokenizer.encode(t, add_special_tokens=False) for t in letters]
        assert all(len(t) == 1 for t in token_ids)
        output.append(row[[t[0] for t in token_ids]].cpu().tolist())
    return output


def attention_grid(processor, model, image, description):
    from run_full_qwen import PROMPTS

    prefix = PROMPTS["2d"]
    prompt = chat(processor, prefix + description)
    plain = processor.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    pack = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
    visual = torch.where(pack.input_ids[0] == model.config.image_token_id)[0]
    start = prompt.index(prefix) + len(prefix)
    ends = start + len(description)
    text = [i for i, (a, b) in enumerate(plain.offset_mapping) if a < ends and b > start]
    assert text and min(text) > plain.input_ids.index(model.config.image_token_id)
    selected = torch.tensor(text, device=visual.device) + len(visual) - 1
    assert selected.min() > visual[-1] and pack.input_ids[0, selected].tolist() == [plain.input_ids[i] for i in text]
    t, h, w = pack.image_grid_thw[0].tolist()
    merge = model.config.vision_config.spatial_merge_size
    assert t == 1 and h % merge == w % merge == 0 and len(visual) == h * w // (merge * merge)
    assert torch.all(visual[1:] == visual[:-1] + 1)
    layers = model.model.language_model.layers
    cfg = layers[0].self_attn.config
    original = cfg._attn_implementation
    capture = []

    def collect(_module, _inputs, output):
        weights = output[1]
        assert weights is not None
        capture.append(weights[0].index_select(1, selected).index_select(2, visual).float().mean((0, 1)))

    cfg._attn_implementation = "eager"
    handles = [layer.self_attn.register_forward_hook(collect) for layer in layers]
    try:
        model.model(**pack, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
        cfg._attn_implementation = original
    assert len(capture) == len(layers)
    heat = torch.stack(capture).mean(0).reshape(h // merge, w // merge).cpu().numpy()
    assert np.isfinite(heat).all() and heat.max() > 0
    return heat.tolist()


def mismatches(rows):
    ordered = sorted(rows, key=lambda r: stable("shuffle|" + r["uid"]))
    table = {}
    for i, item in enumerate(ordered):
        text = item["frame"]["text"]
        other = next(ordered[(i+j) % len(ordered)]["frame"]["text"] for j in range(1, len(ordered))
                     if ordered[(i+j) % len(ordered)]["frame"]["text"] != text)
        table[item["uid"]] = other
    return table


@torch.inference_mode()
def run(smoke):
    sys.addaudithook(base.blind)
    chosen, _, _, _, bank = candidate_inputs()
    base.tf.configure()
    from common import MODEL
    from run_full_qwen import load_model
    processor, model, _ = load_model(MODEL)
    execution = Counter()
    start = perf_counter()
    receipts = {}
    for p, group in chosen.items():
        wrong = mismatches(group)
        jobs = list(zip(group, bank[p], strict=True))
        if smoke:
            jobs = [next(job for job in jobs if len(job[1]["candidates"]) >= 2)]
        rows = []
        for offset in range(0, len(jobs), BATCH):
            selection = []
            outputs = []
            for item, candidate in jobs[offset:offset+BATCH]:
                uid = item["uid"]
                text = item["frame"]["text"]
                row = dict(uid=uid, logits=None, shuffled_logits=None, field=None, shuffled_field=None)
                outputs.append(row)
                if not candidate["candidates"]:
                    continue
                with Image.open(item["frame"]["rgb"]) as f:
                    image = f.convert("RGB")
                row["field"] = attention_grid(processor, model, image, text)
                row["shuffled_field"] = attention_grid(processor, model, image, wrong[uid])
                execution["native_attention_prefills"] += 1
                execution["mismatched_attention_prefills"] += 1
                if len(candidate["candidates"]) > 1:
                    overlay = marked_image(image, candidate)
                    selection.append((row, overlay, candidate["letters"], text, wrong[uid]))
            if selection:
                for key, col in (("logits", 3), ("shuffled_logits", 4)):
                    values = classify(processor, model, [(data[1], data[2], data[col]) for data in selection])
                    for data, value in zip(selection, values, strict=True):
                        data[0][key] = value
                    execution["marked_image_prefills" if key == "logits" else "mismatched_marked_prefills"] += len(values)
            rows.extend(outputs)
            if offset % 32 == 0 or offset+BATCH >= len(jobs):
                print(p, len(rows), len(jobs), "queries", round(perf_counter()-start, 1), flush=True)
        if not smoke:
            path = RUN / f"{p}.language.json"
            base.write(path, rows)
            receipts[p] = base.digest(path)
    if not smoke:
        base.write(RUN / "language.seal.json", dict(
            candidates=base.digest(RUN / "candidates.seal.json"), payloads=receipts, labels_read=False,
            model=str(MODEL.name), code=base.digest(Path(__file__)),
            execution=dict(execution, seconds=perf_counter()-start, training_steps=0),
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
