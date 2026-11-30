"""Get category scale priors once from the same frozen Qwen used by Lite-B."""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_c3_lite_20261130"))
from c3_lite import base

NAMES = ("sedan", "suv", "passenger car", "pickup truck", "van", "bus",
         "commercial truck", "adult pedestrian", "cyclist with bicycle", "motorcycle with rider")
PATTERNS = {
    "sedan": r"\b(?:sedans?|saloon|coupe|hatchback)\b",
    "suv": r"\b(?:suvs?|sport utility vehicle|crossover|jeep)\b",
    "pickup truck": r"\b(?:pick[ -]?ups?(?: trucks?)?)\b",
    "van": r"\b(?:vans?|minivans?|mpv)\b",
    "bus": r"\b(?:bus(?:es)?|coach)\b",
    "commercial truck": r"\b(?:truck|lorry|semi|tractor[- ]trailer)\b",
    "adult pedestrian": r"\b(?:pedestrians?|person|people|man|woman|adult|human|walker)\b",
    "cyclist with bicycle": r"\b(?:cyclists?|bicycles?|bikes?|bicyclists?)\b",
    "motorcycle with rider": r"\b(?:motorcyclists?|motorcycles?|motorbikes?|scooter)\b",
    "passenger car": r"\b(?:cars?|vehicles?|automobiles?)\b",
}
PROMPT = ("What are typical overall amodal dimensions in meters of a single ordinary "
          "{category} in an outdoor street scene? Give exactly one JSON array "
          "[horizontal_length, horizontal_width, vertical_height], in meters. "
          "Use the longer horizontal axis first. Output three positive numerical values only.")


def category(reply):
    if reply is None:
        return None
    labels = re.findall(r'"label"\s*:\s*("(?:[^"\\]|\\.)*")', reply["3d"].get("raw", ""))
    if len(labels) != 1:
        return None
    label = json.loads(labels[0]).lower()
    label = re.sub(r"\b(?:pick[ -]?ups?) trucks?\b", "pickup", label)
    label = re.sub(r"\b(?:riding|rider on a|on the) (?:a )?bicycle\b", "cyclist", label)
    matches = [name for name, pattern in PATTERNS.items() if re.search(pattern, label)]
    if len(matches)>1 and "passenger car" in matches:
        matches.remove("passenger car")
    if len(matches)>1 and "adult pedestrian" in matches and any(
            x in matches for x in ("cyclist with bicycle", "motorcycle with rider")):
        matches.remove("adult pedestrian")
    return matches[0] if len(matches)==1 else None


def generate():
    import math
    import torch

    base.tf.configure()
    sys.path.insert(0, str(HERE.parent / "3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION
    from run_full_qwen import load_model

    processor, model, _ = load_model(MODEL)
    prompts = [processor.apply_chat_template(
        [{"role":"user", "content":PROMPT.format(category=c)}],
        tokenize=False, add_generation_prompt=True) for c in NAMES]
    tokens = processor(text=prompts, padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        response = model.generate(**tokens, max_new_tokens=64, do_sample=False)
    strings = processor.batch_decode(response[:,tokens.input_ids.shape[1]:], skip_special_tokens=True)
    data = {}
    for name, raw in zip(NAMES, strings, strict=True):
        arrays = re.findall(r"\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\]",raw)
        if not arrays:
            raise ValueError(f"Missing metric dimensions for {name}: {raw!r}")
        length,width,height = json.loads(arrays[0])
        assert length>=width>0 and height>0 and all(map(math.isfinite,(length,width,height))), (name,raw)
        data[name] = dict(dimensions=[length,width,height], raw=raw)
    base.write(HERE/"category-priors.json",dict(
        revision=REVISION, prompt=PROMPT, extra_text_queries=len(NAMES), extra_image_queries=0,
        label_source="exactly one label field in the original Qwen 3D response",
        priors=data, training_steps=0))
    print({k:v["dimensions"] for k,v in data.items()},flush=True)


if __name__ == "__main__":
    generate()
