"""Read explicit image-left/right relations and referenced landmark boxes from frozen Qwen."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_p3_semantic_binding_20261130"))
from semantic_panel import BASE, OUT as PREVIOUS, panels
from p2_predict import six

OUT = BASE.WORK / "runs/3eed-p3-landmark-relations-20261130"
BATCH = 6
PROMPT = (
    "Read two referring expressions about this one image. For each expression independently find one explicit "
    "horizontal image relation between its target and a named, visible, non-target landmark object. "
    "Only use left or right as seen in this image. Ignore overall image-side descriptions, direction of travel, "
    "front/behind and object-relative left/right when the camera direction cannot be determined. "
    "The landmark must be an actual separate visible object named in the expression. "
    "Provide side for the TARGET relative to the LANDMARK: if the expression says the landmark is on the "
    "target's right, then the target side is left. Copy the landmark phrase and supporting clause verbatim "
    "from the expression. Draw a tight landmark box with normalized integer coordinates [x1,y1,x2,y2] from 0 to 1000. "
    "Return a JSON array with exactly two entries, for expressions A and B. Use null when there is no such relation, "
    "the landmark is ambiguous or not visible, or the coordinate frame is uncertain. "
    'Each non-null object has keys "landmark", "clause", "target_side" (left or right), and "box_2d".\n'
)


def normalized(s):
    return " ".join(s.casefold().split())


def validate(entry, text):
    if entry is None:
        return None, "null"
    if not isinstance(entry, dict):
        return None, "invalid"
    landmark, clause = (entry.get(k) for k in ("landmark", "clause"))
    side, box = (entry.get(k) for k in ("target_side", "box_2d"))
    if (not isinstance(landmark, str) or not isinstance(clause, str) or not landmark.strip()
            or not clause.strip() or normalized(landmark) not in normalized(clause)
            or normalized(clause) not in normalized(text)):
        return None, "unverified text span"
    words = re.findall(r"\b(?:left|right)\b", normalized(clause))
    if len(set(words)) != 1 or side not in ("left", "right"):
        return None, "ambiguous direction"
    if (not isinstance(box, list) or len(box) != 4 or
            not all(type(v) in (int, float) and 0 <= v <= 1000 for v in box) or
            box[2] <= box[0] or box[3] <= box[1]):
        return None, "invalid box"
    return dict(landmark=landmark, clause=clause, side=side, box=box), "valid"


def parse(text, expressions):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", text):
        try:
            entries, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(entries, list) and len(entries) == 2 and all(e is None or isinstance(e, dict) for e in entries):
            return [validate(e, t) for e, t in zip(entries, expressions, strict=True)]
    return [(None, "invalid format")] * 2


def protocol():
    seal, data = panels()
    return dict(source=BASE.digest(PREVIOUS / "panel-seal.json"), revision=seal["plan"]["model_revision"],
                code=BASE.digest(Path(__file__)), qwen_training_steps=0, additional_reads=sum(map(len, data.values())),
                labels_read=False)


def infer():
    import torch

    sys.addaudithook(BASE.blind)
    _, data = panels()
    spec = protocol()
    six.base.tf.configure()
    sys.path.insert(0, str(HERE.parent / "3eed_qwen_full_ordinary_validation_20261121"))
    from common import MODEL, REVISION
    from run_full_qwen import load_model

    assert REVISION == spec["revision"]
    processor, model, _ = load_model(MODEL)
    OUT.mkdir(exist_ok=True, parents=True)
    receipts = {}
    for p, block in data.items():
        rows = []
        for start in range(0, len(block), BATCH):
            batch = block[start:start + BATCH]
            images, texts = [], []
            for info in batch:
                assert BASE.digest(Path(info["rgb"])) == info["rgb_sha"]
                with Image.open(info["rgb"]) as image:
                    images.append(image.convert("RGB"))
                a, b = info["texts"]
                instruction = PROMPT + f"Expression A: {a}\nExpression B: {b}"
                msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
                texts.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            tokens = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**tokens, do_sample=False, max_new_tokens=350)
            replies = processor.batch_decode(generated[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
            for item, raw in zip(batch, replies, strict=True):
                result = parse(raw, item["texts"])
                rows.append(dict(rgb_sha=item["rgb_sha"], natural=[v[0] for v in result],
                                 status=[v[1] for v in result], raw=raw))
            if len(rows) % 24 == 0:
                print(p, len(rows), "structured outputs", flush=True)
        file = OUT / f"{p}.landmarks.json"
        BASE.write(file, rows)
        receipts[p] = BASE.digest(file)
        print(p, Counter(s for r in rows for s in r["status"]), flush=True)
    BASE.write(OUT / "read-seal.json", dict(protocol=spec, payloads=receipts, labels_read=False))


if __name__ == "__main__":
    infer()
