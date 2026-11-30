"""Read language-conditioned visual-token relevance from one frozen Qwen prefill."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from semantic_panel import BASE, HERE, OUT, panels

NEUTRAL = "the referred object"


def relevance(processor, model, image, description, prefix):
    import torch

    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prefix + description}]}]
    prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    tokens = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
    image_tokens = torch.where(tokens.input_ids[0] == model.config.image_token_id)[0]
    count, h, w = tokens.image_grid_thw[0].tolist()
    merge = model.config.vision_config.spatial_merge_size
    assert count == 1 and h % merge == w % merge == 0
    gh, gw = h // merge, w // merge
    assert len(image_tokens) == gh * gw and image_tokens[-1] < tokens.input_ids.shape[1] - 1
    assert torch.all(image_tokens[1:] == image_tokens[:-1] + 1)
    layers = model.model.language_model.layers
    tail = layers[len(layers) * 3 // 4:]
    config = layers[0].self_attn.config
    backend = config._attn_implementation
    grids = []

    def capture(_module, _args, value):
        attention = value[1]
        a = attention[0, :, -1, :].index_select(1, image_tokens).float().mean(0)
        grids.append(a / a.sum().clamp_min(1e-12))

    config._attn_implementation = "eager"
    hooks = [layer.self_attn.register_forward_hook(capture) for layer in tail]
    try:
        with torch.inference_mode():
            model.model(**tokens, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
        config._attn_implementation = backend
    assert len(grids) == len(tail)
    grid = torch.stack(grids).mean(0).reshape(gh, gw).cpu().numpy()
    assert np.isfinite(grid).all() and np.isclose(float(grid.sum()), 1.)
    return grid.tolist()


def infer():
    from p2_predict import six

    sys.addaudithook(BASE.blind)
    seal, data = panels()
    six.base.tf.configure()
    sys.path.insert(0, str(HERE.parent / "3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION
    from run_full_qwen import PROMPTS, load_model

    assert REVISION == seal["plan"]["model_revision"]
    processor, model, _ = load_model(MODEL)
    manifest = {}
    for p, pairs in data.items():
        readings = []
        for pair in pairs:
            assert BASE.digest(Path(pair["rgb"])) == pair["rgb_sha"]
            with Image.open(pair["rgb"]) as raw:
                image = raw.convert("RGB")
            descriptors = [*pair["texts"], NEUTRAL]
            grids = [relevance(processor, model, image, text, PROMPTS["2d"]) for text in descriptors]
            readings.append({"rgb_sha": pair["rgb_sha"], "grids": grids})
            if len(readings) % 8 == 0:
                print(p, len(readings), "/", len(pairs), "same-image triples", flush=True)
        file = OUT / f"{p}.visual.json"
        BASE.write(file, readings)
        manifest[p] = BASE.digest(file)
        print(p, len(readings), "visual traces sealed", flush=True)
    BASE.write(OUT / "visual-seal.json", dict(panel_sha256=BASE.digest(OUT / "panel-seal.json"),
                model_revision=REVISION, neutral=NEUTRAL, conditioned_query="last prefill token", layers="final quarter",
                training_steps=0, gradients=False, generation=False, payloads=manifest, labels_read=False,
                additional_prefills=3 * sum(map(len, data.values()))))


if __name__ == "__main__":
    infer()
