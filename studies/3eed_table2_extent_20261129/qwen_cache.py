"""Reuse verified RGB/text replies, with resumable frozen inference on misses."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

from common import MODEL, PLATFORMS, REPO, REVISION, RUN, WORK, configure, digest, key, pieces, read, write

HISTORICAL = WORK/"runs"
SOURCE_CACHE = HISTORICAL/"relative-critic-v2-20261128/source"
PINNED = REPO/"studies/3eed_frozen_qwen_metric_grounding_20261120"
NAMES = tuple(f"{p}-{part}" for part in ("train", "val") for p in PLATFORMS)
LIMIT = 32


def input_key(frame):
    return key(REVISION, frame["rgb_sha"], frame["text"])


def checked_input_sha(frame):
    rgb = Path(frame["rgb"])
    actual = digest(rgb)
    assert actual == frame["rgb_sha"], rgb
    return input_key(frame)


def reusable(inventory):
    from infer import PROMPTS, parse

    wanted = {input_key(r["frame"]) for name in NAMES for r in read(RUN/"inputs"/f"{name}.json")
              if not r["missing"]}
    result, sources = {}, {}

    def add(name, frame, answer):
        token = input_key(frame)
        if token not in wanted or token in result:
            return
        assert all(parse(answer[k]["raw"], k) == (answer[k]["value"], answer[k]["status"]) for k in PROMPTS)
        result[token] = dict(reply=answer, source=name)

    decode_path, roster_path = (SOURCE_CACHE/n for n in ("qwen-seal.json","roster-seal.json"))
    decode, roster = read(decode_path), read(roster_path)
    assert decode["source_only"] and decode["qwen_updates"] == 0 and decode["roster"] == digest(roster_path)
    for part in ("train", "val"):
        rows_file = SOURCE_CACHE/f"{part}-rows-private.json"
        assert digest(rows_file) == roster["population"][part]["bank"]
        rows = read(rows_file)
        count = 0
        for start, block in pieces(rows, LIMIT):
            name = f"{part}-{start:04d}.json"
            data_file = SOURCE_CACHE/"qwen"/name
            assert digest(data_file) == decode["checksums"][name]
            data = read(data_file)
            assert data["pins"]["roster"] == digest(roster_path)
            assert [r["uid"] for r in block] == data["pins"]["ids"]
            for row, replies in zip(block, data["replies"], strict=True):
                frame = dict(row["frame"], rgb_sha=row["rgb_sha"])
                if input_key(frame) in wanted:
                    checked_input_sha(frame)
                    before = len(result)
                    add(f"relative-critic-v2/{part}", frame, replies)
                    count += len(result)-before
        sources[f"relative-critic-v2/{part}"] = dict(n=count, receipt=digest(decode_path))

    manifests = {}
    for path in HISTORICAL.glob("**/manifest*.json"):
        if RUN not in path.parents:
            manifests[digest(path)] = path
    for path in sorted(HISTORICAL.glob("**/seal.json")):
        if RUN in path.parents:
            continue
        seal = read(path)
        manifest = manifests.get(seal.get("manifest_sha256"))
        if not manifest or seal.get("model_revision") != REVISION or seal.get("target_labels_read") is not False:
            continue
        f = path.with_name("predictions.json")
        if not f.is_file() or digest(f) != seal.get("predictions_sha256"):
            continue
        # Recovery receipts include image content hashes and original paired frontend.
        if "input_file_sha256" not in seal:
            continue
        rows = read(manifest)
        reference = {r["uid"]: r for r in read(f)}
        if not rows or "rgb" not in rows[0] or not all("replies" in r for r in reference.values()):
            continue
        name = str(path.parent.relative_to(HISTORICAL))
        before = len(result)
        for row in rows:
            rgb = (manifest.parent/row["rgb"]).resolve()
            sha = seal["input_file_sha256"].get(str(rgb))
            if sha is None or not rgb.is_file():
                continue
            frame = dict(row, rgb_sha=sha, rgb=str(rgb))
            if input_key(frame) in wanted:
                checked_input_sha(frame)
                add(name, frame, reference[row["uid"]]["replies"])
        if len(result) != before:
            sources[name] = dict(n=len(result)-before, receipt=digest(path))
    return result, sources


def plan():
    configure()
    run = read(RUN/"inventory.json")
    for name in NAMES:
        assert run["inputs"][name]==digest(RUN/"inputs"/f"{name}.json")
    old, sources = reusable(run)
    parts, seen = {}, set(old)
    (RUN/"qwen").mkdir(exist_ok=True)
    collate = RUN/"qwen/reused.json"
    write(collate, old)
    for name in NAMES:
        rows = read(RUN/"inputs"/f"{name}.json")
        queued, totals = [], Counter()
        for row in rows:
            if row["missing"]:
                totals["missing_inputs"] += 1
                continue
            frame = row["frame"]
            token = input_key(frame)
            if token in old:
                totals["historical"] += 1
            elif token in seen:
                totals["same_release_duplicate"] += 1
            else:
                totals["fresh"] += 1
                queued.append(dict(key=token, frame=frame))
            seen.add(token)
        (RUN/"qwen"/name).mkdir(exist_ok=True)
        p = RUN/"qwen"/name/"queue.json"
        write(p, queued)
        parts[name] = dict(counts=dict(totals), queue=digest(p), n=len(queued))
        print("Qwen schedule", name, parts[name], flush=True)
    write(RUN/"qwen/plan.json", dict(reused=digest(collate), sources=sources, parts=parts,
          revision=REVISION, prompt_code=digest(PINNED/"infer.py"), inventory=digest(RUN/"inventory.json")))


def block_path(name, i):
    return RUN/"qwen"/name/f"{i:05d}.json"


def queue(name, receipt):
    path = RUN/"qwen"/name/"queue.json"
    assert digest(path) == receipt["parts"][name]["queue"]
    return read(path)


def decode(names):
    import torch
    import transformers

    configure()
    from run_full_qwen import load_model, batch_read

    plan = RUN/"qwen/plan.json"
    receipt = read(plan)
    assert receipt["revision"] == REVISION
    assert receipt["prompt_code"] == digest(PINNED/"infer.py")
    pending = [(name, i, block) for name in names for i,block in pieces(queue(name, receipt), LIMIT)]
    if all(block_path(name, i).is_file() for name,i,block in pending):
        return
    processor, model, limit = load_model(MODEL)
    hardware = dict(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    with torch.inference_mode():
        for name, i, block in pending:
            path = block_path(name, i)
            keys = [r["key"] for r in block]
            if path.is_file():
                old = read(path)
                assert old["plan"] == digest(plan) and old["keys"] == keys
                continue
            frames = [r["frame"] for r in block]
            assert [checked_input_sha(frame) for frame in frames] == keys
            started = perf_counter()
            batches = Counter()
            obs = {task:batch_read(processor, model, limit, frames, task, batches) for task in ("3d","2d")}
            replies = [dict(zip(obs, values, strict=True)) for values in zip(*obs.values(), strict=True)]
            write(path, dict(plan=digest(plan), keys=keys, replies=replies, batches=batches,
                             seconds=perf_counter()-started, engine="transformers-sdpa", software=hardware))
            print("Frozen Qwen", name, i+len(block), "/", receipt["parts"][name]["n"],
                  round(perf_counter()-started,2), flush=True)


def get_replies(parts):
    path = RUN/"qwen/plan.json"
    pins = read(path)
    collision = RUN/"qwen/reused.json"
    assert pins["reused"] == digest(collision)
    cache = {k:r["reply"] for k,r in read(collision).items()}
    sources = {}
    for name in parts:
        sources[name] = {}
        for i, group in pieces(queue(name, pins), LIMIT):
            part = block_path(name, i)
            if not part.is_file():
                continue
            chunk = read(part)
            assert chunk["plan"] == digest(path) and chunk["keys"] == [r["key"] for r in group]
            assert not any(k in cache for k in chunk["keys"])
            cache.update(zip(chunk["keys"],chunk["replies"],strict=True))
            sources[name][part.name] = digest(part)
    return cache, sources


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    parser=cli.add_subparsers(dest="phase", required=True)
    parser.add_parser("plan")
    run=parser.add_parser("decode")
    run.add_argument("parts", nargs="+", choices=NAMES)
    args=cli.parse_args()
    plan() if args.phase=="plan" else decode(args.parts)
