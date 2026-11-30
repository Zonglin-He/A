"""Verify sealed predictions, then score the full 3EED language-query roster."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

from native import CORE, DATA, PLATFORMS, REPO, RUN, SOURCES, TABLE, VAL_N, VIEWS, configure, digest, read, write

METRICS = ("acc25", "acc50", "miou")
TRANSFERS = [(s, t) for s in PLATFORMS for t in PLATFORMS if s != t]
FROZEN = "frozen_qwen"
DIAGNOSTIC = "_given_class_span"


def by_uid(items):
    output = {r["uid"]: r for r in items}
    assert len(output) == len(items)
    return output


def verify_seals(sources):
    inventory = read(TABLE / "inventory.json")
    core = read(CORE / "release-seal.json")
    assert digest(CORE / "results.json") == core["results"]
    verified = {}
    for platform in PLATFORMS:
        roster = TABLE / "inputs" / f"{platform}-val.json"
        assert digest(roster) == inventory["inputs"][f"{platform}-val"]
        frozen = TABLE / "predictions" / f"{platform}.json"
        frozen_seal = read(frozen.with_suffix(".seal.json"))
        assert frozen_seal["labels_read"] is False and digest(frozen) == frozen_seal["payload"]
        lean = CORE / "predictions" / f"{platform}.json"
        lean_seal = lean.with_suffix(".seal.json")
        assert digest(lean_seal) == core["predictions"][platform]
        assert read(lean_seal)["labels_read"] is False and digest(lean) == read(lean_seal)["payload"]
        rows = read(roster)
        uids = [row["uid"] for row in rows]
        assert len(set(uids)) == len(rows) == VAL_N[platform]
        assert set(uids) == set(by_uid(read(frozen))) == set(by_uid(read(lean)))
        externals = {}
        for source in sources:
            root = RUN / "predictions" / source
            seal_file = root / f"{platform}.seal.json"
            seal = read(seal_file)
            assert seal["n"] == len(rows) and seal["input"] == digest(roster)
            assert seal["labels_read"] is False
            assert seal["native_code"] == digest(Path(__file__).with_name("native.py"))
            if source == "released_union":
                from native import RELEASE_SHA
                assert seal["checkpoint"] == RELEASE_SHA
            else:
                receipt = read(RUN / "training" / source / "complete.json")
                assert receipt["kind"] == "Matched Reproduction"
                assert seal["checkpoint"] == receipt["checkpoint"]
            identities = []
            for i, expected in enumerate(seal["shards"]):
                index = root / platform / f"{i:04d}.json"
                assert digest(index) == expected
                data = read(index)
                assert digest(index.with_suffix(".npz")) == data["output"]
                identities.extend(r["uid"] for r in data["rows"])
            assert uids == identities
            externals[source] = digest(seal_file)
        verified[platform] = dict(ours=digest(lean), frozen=digest(frozen), roster=digest(roster), external=externals)
    return verified


@lru_cache(maxsize=1024)
def frame_ground_info(path):
    return read(path)["ground_info"]


def class_span_box(row, boxes, soft, tokenizer):
    from src.joint_det_dataset import M3ED_SYNONYMS, WAYMO_SYNONYMS, get_positive_map

    if not boxes.any():
        return None
    platform = row["platform"]
    path = DATA / platform / row["recording"] / row["frame_dir"] / "meta_info.json"
    obj = frame_ground_info(path)[row["slot"]]
    utterance = row["frame"]["text"]
    assert obj["caption"] == utterance
    caption = " " + " ".join(utterance.replace(",", " ,").split()) + " "
    category = obj["class"].lower()
    synonyms = WAYMO_SYNONYMS if platform == "waymo" else M3ED_SYNONYMS
    for word in synonyms.get(category, [category]):
        match = re.search(r"\b"+re.escape(word)+r"\b", caption, re.IGNORECASE)
        if match:
            break
    else:
        raise ValueError(f"No official span for roster query {row['uid']}")
    tokens = tokenizer.batch_encode_plus([caption], padding="longest", return_tensors="pt")
    mask = (get_positive_map(tokens, [match.span()])[0] > 0)[:soft.shape[-1]]
    order = torch.from_numpy(soft[:, mask].sum(-1)).argsort(descending=True)
    chosen = boxes[int(order[0])]
    return chosen.tolist() if np.isfinite(chosen).all() and (chosen[3:] > 0).all() else None


def native_outputs(platform, rows, sources, given_span, tokenizer):
    outputs = {r["uid"]: {} for r in rows}
    for source in sources:
        root = RUN / "predictions" / source
        offset = 0
        for i, _ in enumerate(read(root / f"{platform}.seal.json")["shards"]):
            index = root / platform / f"{i:04d}.json"
            items = read(index)["rows"]
            for x in items:
                outputs[x["uid"]][source] = x["box"]
            if given_span:
                with np.load(index.with_suffix(".npz"), allow_pickle=False) as shard:
                    for r, boxes, probs in zip(rows[offset:offset+len(items)], shard["boxes"], shard["token_posteriors"], strict=True):
                        outputs[r["uid"]][source + DIAGNOSTIC] = class_span_box(r, boxes, probs, tokenizer)
            offset += len(items)
        assert offset == len(rows)
    return outputs


def native_iou(gt, outputs, platform, suffix, evaluator):
    from metrics import box_geometry, oriented_iou
    from utils.transform_waymo import transform_to_front_view

    primary, supplement = dict.fromkeys(outputs, 0.), dict.fromkeys(outputs, 0.)
    present = [n for n, b in outputs.items() if b is not None]
    if present:
        target = np.asarray(gt[:7], dtype=np.float64)[None]
        if platform == "waymo":
            _, target = transform_to_front_view(np.zeros((1, 3)), target, VIEWS[suffix])
        if platform == "drone":
            target[0, 2] += 1.8
        boxes = [outputs[name] for name in present]
        score, _ = evaluator(torch.tensor(target, dtype=torch.float32), torch.tensor(boxes, dtype=torch.float32))
        primary.update(zip(present, map(float, score[0]), strict=True))
        target_geometry = box_geometry(target[0])
        supplement.update(zip(present, (oriented_iou(target_geometry, box_geometry(box)) for box in boxes), strict=True))
    return primary, supplement


def summarize(ious):
    ious = np.asarray(ious)
    return dict(n=len(ious), acc25=float((ious > .25).mean() * 100),
                acc50=float((ious > .5).mean() * 100), miou=float(ious.mean() * 100))


def macro(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def plan_bootstrap(rows, seed, draws):
    rng = np.random.default_rng(seed)
    names, units = np.unique([r["recording"] for r in rows], return_inverse=True)
    n = len(names)
    sampling = rng.integers(0, n, size=(draws, n))
    counts = np.bincount(units, minlength=n)[sampling].sum(1)
    return units, sampling, counts


def recording_bootstrap(a, b, plan):
    units, sampling, counts = plan
    differences = np.stack(((a > .25).astype(float) - (b > .25), (a > .5).astype(float) - (b > .5), a-b))
    values = []
    for diff in differences:
        numerators = np.bincount(units, weights=diff, minlength=sampling.shape[1])
        values.append(100 * numerators[sampling].sum(1) / counts)
    return np.stack(values)


def intervals(draws):
    return {k: list(map(float, np.quantile(d, [.025, .975]))) for k, d in zip(METRICS, draws, strict=True)}


def aggregate(data, sources, kind):
    values = {p: {name: np.asarray([r[kind][name] for r in rows]) for name in rows[0][kind]} for p, rows in data.items()}
    names = [name for name in values[PLATFORMS[0]]]
    per_platform = {name: {p: summarize(values[p][name]) for p in PLATFORMS} for name in names}
    pooled = {name: summarize(np.concatenate([values[p][name] for p in PLATFORMS])) for name in names}
    macros = {name: macro(list(per_platform[name].values())) for name in names}
    cross_methods = {"ours": lambda source: "ours_" + source, FROZEN: lambda _: FROZEN}
    if all(s in sources for s in PLATFORMS):
        cross_methods["3eed_matched"] = lambda source: source
    cross = {name: {f"{s}_to_{t}": per_platform[model(s)][t] for s, t in TRANSFERS}
             for name, model in cross_methods.items()}
    return dict(per_platform=per_platform, pooled=pooled, platform_macro=macros, cross=cross,
                six_direction_macro={name: macro(list(rows.values())) for name, rows in cross.items()})


def paired(data, sources, draws):
    intervals_by_direction = {}
    boot = {}
    for idx, (p, rows) in enumerate(data.items()):
        plan = plan_bootstrap(rows, 20261129 + idx, draws)
        values = {key: np.asarray([r["official"][key] for r in rows]) for key in rows[0]["official"]}
        for model in SOURCES:
            tests = [(FROZEN, model != p and model != "union")]
            if model in sources:
                tests.append((model, model != p and model != "union"))
            if model == "union" and "released_union" in sources:
                tests.append(("released_union", False))
            for name, transfer in tests:
                tag = f"ours_{model}:{name}:{p}"
                draws_out = recording_bootstrap(values["ours_"+model], values[name], plan)
                intervals_by_direction[tag] = dict(interval95_pp=intervals(draws_out),
                                                   n=len(rows), recordings=len(set(plan[0])))
                if transfer:
                    key = FROZEN if name == FROZEN else "3eed_matched"
                    boot.setdefault(key, []).append(draws_out)
                if model == "union":
                    boot.setdefault("union:"+name, []).append((draws_out, plan[-1]))
    union = {}
    for key, samples in boot.items():
        if not key.startswith("union:"):
            continue
        estimates, counts = zip(*samples, strict=True)
        weighted = sum(x*n for x, n in samples) / sum(counts)
        union[key.removeprefix("union:")] = dict(pooled=intervals(weighted),
                                                platform_macro=intervals(np.mean(estimates, axis=0)))
    return dict(samples=draws, direction=intervals_by_direction,
                six_direction={key: intervals(np.mean(stats, axis=0)) for key, stats in boot.items() if len(stats) == 6},
                ours_union=union)


def run(sources, given_span, draws):
    configure()
    sys.path.insert(0, str(REPO / "studies/3eed_table2_extent_20261129"))
    from metrics import init_evaluator, ious

    verified = verify_seals(sources)
    evaluator = init_evaluator()
    tokenizer = None
    if given_span:
        from native import RUNTIME
        from transformers import RobertaTokenizerFast
        tokenizer = RobertaTokenizerFast.from_pretrained(RUNTIME / "data/roberta_base", local_files_only=True)
    label_hash = read(TABLE / "inventory.json")["labels"]
    data = {}
    output = RUN / "scores"
    output.mkdir(exist_ok=True)
    for p in PLATFORMS:
        roster = read(TABLE / "inputs" / f"{p}-val.json")
        label_path = TABLE / "labels-offline" / f"{p}-val.json"
        assert digest(label_path) == label_hash[f"{p}-val"]
        labels = by_uid(read(label_path))
        ours = by_uid(read(CORE / "predictions" / f"{p}.json"))
        frozen = by_uid(read(TABLE / "predictions" / f"{p}.json"))
        externals = native_outputs(p, roster, sources, given_span, tokenizer)
        details = []
        assert labels.keys() == ours.keys() == frozen.keys() == externals.keys()
        for r in roster:
            uid = r["uid"]
            entry = ours[uid]
            pool = entry["pool"]["equivalent"]
            selections = entry["selected"]["equivalent_attention"]
            outputs = {FROZEN: frozen[uid]["native"]}
            outputs.update(("ours_"+s, pool[i] if i is not None and i >= 0 else None)
                           for s, i in selections.items())
            gt = labels[uid]["box"]
            measure = ious(gt, outputs, p, r["frame"]["suffix"], evaluator)
            ext = externals[uid]
            first, second = native_iou(gt, ext, p, r["frame"]["suffix"], evaluator)
            measure["official"].update(first)
            measure["oriented"].update(second)
            details.append(dict(uid=uid, recording=r["recording"], frame=r["frame_dir"], slot=r["slot"],
                                **measure, predictions=outputs|ext))
        data[p] = details
        with gzip.open(output / f"{p}.jsonl.gz", "wt", encoding="utf-8", compresslevel=4) as stream:
            for item in details:
                stream.write(json.dumps(item, separators=(",", ":"), allow_nan=False)+"\n")
    result = dict(verified=verified, sources=sources, given_class_span_diagnostic=given_span,
                  paired=paired(data, sources, draws), failures={p: dict(Counter(name for r in rows
                                                    for name, box in r["predictions"].items() if box is None))
                                                    for p, rows in data.items()},
                  official=aggregate(data, sources, "official"), oriented=aggregate(data, sources, "oriented"))
    write(output / "results.json", result)
    print(json.dumps(result["official"]["six_direction_macro"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="*", choices=("released_union", *SOURCES), default=["released_union"])
    parser.add_argument("--given-class-span", action="store_true")
    parser.add_argument("--draws", type=int, default=20000)
    opt = parser.parse_args()
    run(opt.sources, opt.given_class_span, opt.draws)
