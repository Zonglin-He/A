"""Read other same-category instances with the original frozen Qwen checkpoint."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_native_likelihood_20261130"))
from native_cohort import OLD, REG, base, quantize

RUN = base.WORK / "runs/3eed-d4-competitive-alignment-20261130"
BATCH = 16
LIMIT = 192
CAP = 3
PROMPT = (
    "Find the object named by the description and consider its object category. "
    "Locate up to three other visible objects of the same category, excluding the referenced object. "
    "The supplied approximate target rectangle is a hint to which instance to exclude. "
    "Choose the closest alternatives to that rectangle in the image. "
    "Return only a JSON list in the format "
    '[{"bbox_2d":[x_min,y_min,x_max,y_max]}]. '
    "Use integer coordinates from 0 to 1000, with origin at the upper left. "
    "If no other same-category object is visible, return [].\nDescription: "
)


def panel():
    roster, inventory = base.roster()
    plan_path = OLD / "plan.json"
    receipt = base.read(OLD / "candidates.seal.json")
    assert not receipt["labels_read"] and receipt["plan"] == base.digest(plan_path)
    source = base.read(plan_path)["queries"]
    from qwen_cache import input_key
    replies, cache = base.replies(roster)
    assert cache == base.locked()["qwen"] and not any(cache["absent"].values())
    chosen = {}
    for name, rows in roster.items():
        lookup = {item["uid"]: item for item in rows}
        group = [lookup[uid] for uid in source[name]]
        assert len(group) == 128
        chosen[name] = [
            (item, None if item["missing"] else replies[input_key(item["frame"])])
            for item in group
        ]
    plan = dict(panel=base.digest(plan_path), d4=base.digest(REG), qwen=cache["plan"],
                inputs={p:inventory["inputs"][f"{p}-val"] for p in chosen})
    return chosen, inventory, plan


def parse(raw, target):
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end < start:
        return [], "invalid"
    try:
        values = json.loads(raw[start:end+1])
    except ValueError:
        return [], "invalid"
    boxes = []
    for row in values:
        b = row.get("bbox_2d") if isinstance(row, dict) else None
        if (isinstance(b, list) and len(b) == 4
                and all(type(x) in (int,float) and isfinite(x) and 0 <= x <= 1000 for x in b)):
            b = quantize(b)
            if b is not None and b != target and b not in boxes:
                boxes.append(b)
    return boxes[:CAP], "ok" if boxes or not values else "no_valid_box"


def batch_read(processor, model, jobs):
    from PIL import Image
    import torch

    images, prompts = [], []
    for item, target in jobs:
        frame = item["frame"]
        with Image.open(frame["rgb"]) as image:
            images.append(image.convert("RGB"))
        description = PROMPT + frame["text"] + "\nApproximate target rectangle: " + json.dumps(target)
        msg = [{"role":"user","content":[{"type":"image"},{"type":"text","text":description}]}]
        prompts.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    try:
        values = processor(text=prompts, images=images, padding=True, return_tensors="pt").to("cuda")
        response = model.generate(**values, do_sample=False, max_new_tokens=LIMIT)
        tail = response[:, values.input_ids.shape[1]:]
        return processor.batch_decode(tail, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    except torch.cuda.OutOfMemoryError:
        if len(jobs) <= 1:
            raise
    torch.cuda.empty_cache()
    split = len(jobs)//2
    return batch_read(processor, model, jobs[:split]) + batch_read(processor, model, jobs[split:])


def run(smoke):
    import torch

    sys.addaudithook(base.blind)
    rows, _, plan = panel()
    base.tf.configure()
    from common import MODEL, REVISION
    from run_full_qwen import load_model
    plan.update(reader=base.digest(Path(__file__)), checkpoint=REVISION,
                prompt=PROMPT, max_boxes=CAP, max_new_tokens=LIMIT, batch=BATCH)
    manifest = RUN / "competitor-plan.json"
    if manifest.is_file():
        assert base.read(manifest) == plan
    elif not smoke:
        base.write(manifest, plan)

    processor, model, _ = load_model(MODEL)
    receipts, totals = {}, {}
    with torch.inference_mode():
        for p, items in rows.items():
            destination = RUN / f"{p}.competitors.json"
            stamp = destination.with_suffix(".seal.json")
            if not smoke and stamp.is_file():
                receipt = base.read(stamp)
                assert receipt["plan"] == base.digest(manifest)
                assert receipt["sha"] == base.digest(destination)
                receipts[p], totals[p] = receipt["sha"], receipt["totals"]
                continue
            start = perf_counter()
            answer = {}
            jobs = []
            for item, reply in items:
                target = None if reply is None else quantize(reply["2d"]["value"])
                if target is None or reply["3d"]["value"] is None:
                    answer[item["uid"]] = dict(boxes=[], status="no_prior")
                else:
                    jobs.append((item,target))
            if smoke:
                jobs = jobs[:2]
            for offset in range(0, len(jobs), BATCH):
                mini = jobs[offset:offset+BATCH]
                for (item,target), raw in zip(mini,batch_read(processor,model,mini),strict=True):
                    boxes, status = parse(raw, target)
                    answer[item["uid"]] = dict(boxes=boxes, status=status, raw=raw)
            counts = Counter(row["status"] for row in answer.values())
            counts.update(prompts=len(jobs), nonempty=sum(bool(x["boxes"]) for x in answer.values()))
            print(p, dict(counts), round(perf_counter()-start,1), flush=True)
            if smoke:
                assert counts["ok"] > 0
                return
            assert set(answer) == {item["uid"] for item,_ in items}
            base.write(destination, answer)
            receipts[p], totals[p] = base.digest(destination), dict(counts)
            base.write(stamp,dict(sha=receipts[p],totals=totals[p],plan=base.digest(manifest)))
        base.write(RUN/"competitors.seal.json",
                   dict(plan=base.digest(manifest), payloads=receipts, counts=totals, labels_read=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args().smoke)
