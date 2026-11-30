"""Read fixed Qwen layer bands and explicit target points before loading labels."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "3eed_d4_language_selection_20261130"
sys.path.insert(0, str(SOURCE))
from evaluate import RUN as OLD, base, candidate_inputs
from read_language import chat, mismatches
from run_qwen_3eed import D4_REGISTRATION

RUN = base.WORK / "runs/3eed-d4-point-grounding-20261130"
BANDS = ("E6-early", "E6-middle", "E6-late")
BATCH = 12
LIMIT = 192
PROMPT = (
    "Locate five distinct visible points on the object referred to by the description. "
    "Every point must be on that object's visible surface. Spread the points across the object. "
    "If fewer than five points can be identified, return only the identifiable points. "
    "Return a JSON array of objects with the key \"point_2d\" and value [x,y]. "
    "Use integer coordinates normalized to 0 through 1000, with the origin at the top left. "
    "Return [] if the referenced object cannot be located.\nDescription: "
)


def parse_points(reply):
    left, right = reply.find("["), reply.rfind("]")
    if left < 0 or right < left:
        return []
    try:
        payload = json.loads(reply[left:right+1])
    except ValueError:
        return []
    points = []
    for entry in payload:
        xy = entry.get("point_2d") if isinstance(entry, dict) else None
        if (isinstance(xy, list) and len(xy) == 2
                and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1000 for v in xy)
                and xy not in points):
            points.append(xy)
    return points[:5]


def point_batch(processor, model, jobs, text_index):
    images = [job[1] for job in jobs]
    prompts = [chat(processor, PROMPT + job[text_index]) for job in jobs]
    pack = processor(text=prompts, images=images, padding=True, return_tensors="pt").to("cuda")
    y = model.generate(**pack, do_sample=False, max_new_tokens=LIMIT)
    new = y[:, pack.input_ids.shape[1]:]
    replies = processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return replies


def layer_grids(processor, model, image, description):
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
    values = torch.stack(capture)
    shape = (h // merge, w // merge)
    full = values.mean(0).reshape(shape).cpu().numpy()
    bands = [v.mean(0).reshape(shape).cpu().numpy() for v in torch.tensor_split(values, 3)]
    assert all(np.isfinite(x).all() and x.max() > 0 for x in [full, *bands])
    return full, dict(zip(BANDS, (x.tolist() for x in bands), strict=True)), len(layers)


def plan():
    return dict(
        d4_registration=base.digest(D4_REGISTRATION),
        source_candidates=base.digest(OLD / "candidates.seal.json"),
        source_attention=base.digest(OLD / "language.seal.json"),
        code={name: base.digest(HERE / name) for name in ("read_points.py", "score_points.py")},
        bands=BANDS, point_prompt=PROMPT, max_new_tokens=LIMIT, batch=BATCH,
        model_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        point_model="Qwen/Qwen3-VL-4B-Instruct", labels_read=False,
        e6_domain="all legal windows", point_domain="sealed greedy top 3",
        e6_tie="count then stable start", point_tie="original candidate order",
        no_point_fallback="D4", weights_updated=0,
    )


@torch.inference_mode()
def run(smoke):
    sys.addaudithook(base.blind)
    RUN.mkdir(parents=True, exist_ok=True)
    frozen_plan = json.loads(json.dumps(plan()))
    plan_file = RUN / "plan.json"
    if plan_file.exists():
        assert frozen_plan == base.read(plan_file)
    else:
        base.write(plan_file, frozen_plan)

    chosen, _, _, _, banks = candidate_inputs()
    parent = base.read(OLD / "language.seal.json")
    assert parent["labels_read"] is False and parent["candidates"] == frozen_plan["source_candidates"]
    assert parent["code"] == base.digest(SOURCE / "read_language.py")
    base.tf.configure()
    from common import MODEL
    from run_full_qwen import load_model
    processor, model, _ = load_model(MODEL)
    execution, payloads = Counter(), {}
    maximum_difference = 0.
    n_layers = model.config.text_config.num_hidden_layers
    start = perf_counter()
    for platform, group in chosen.items():
        wrong = mismatches(group)
        prior_file = OLD / f"{platform}.language.json"
        assert parent["payloads"][platform] == base.digest(prior_file)
        prior = base.read(prior_file)
        jobs = list(zip(group, banks[platform], prior, strict=True))
        assert all(item["uid"] == bank["uid"] == old["uid"] for item, bank, old in jobs)
        if smoke:
            jobs = [next(job for job in jobs if len(job[1]["candidates"]) >= 2)]
        rows = []
        for offset in range(0, len(jobs), BATCH):
            generation = []
            for item, bank, old in jobs[offset:offset+BATCH]:
                row = dict(uid=item["uid"], bands=None, shuffled_bands=None, points=[], shuffled_points=[])
                rows.append(row)
                if not bank["candidates"]:
                    continue
                text = item["frame"]["text"]
                control = wrong[item["uid"]]
                with Image.open(item["frame"]["rgb"]) as image_file:
                    image = image_file.convert("RGB")
                for key, field, desc in (("bands", "field", text), ("shuffled_bands", "shuffled_field", control)):
                    full, row[key], layers = layer_grids(processor, model, image, desc)
                    assert layers == n_layers
                    maximum_difference = max(maximum_difference, float(np.max(abs(full - old[field]))))
                    assert np.allclose(full, old[field], rtol=1e-5, atol=1e-8)
                    execution[key] += 1
                if len(bank["candidates"]) >= 2:
                    generation.append((row, image, text, control))
            for key, index in (("points", 2), ("shuffled_points", 3)):
                if not generation:
                    continue
                replies = point_batch(processor, model, generation, index)
                for job, reply in zip(generation, replies, strict=True):
                    job[0][key] = parse_points(reply)
                    job[0][key + "_raw"] = reply
                    execution[key] += 1
                    execution[key + "_valid"] += bool(job[0][key])
            print(platform, len(rows), len(jobs), dict(execution),
                  round(perf_counter()-start, 1), flush=True)
        if not smoke:
            path = RUN / f"{platform}.signals.json"
            base.write(path, rows)
            payloads[platform] = base.digest(path)
    if not smoke:
        base.write(RUN / "signals.seal.json", dict(
            plan=base.digest(plan_file), payloads=payloads, labels_read=False,
            execution=dict(execution, seconds=perf_counter()-start, training_steps=0),
            layer_sizes=[len(band) for band in np.array_split(range(n_layers),3)],
            max_attention_replay_error=maximum_difference,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
