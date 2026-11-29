"""Attribute losses in sealed predictions and test an additive proposal repair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "3eed_support_enclosing_20261129"))
import preflight as prior
from preflight import PLATFORMS, TABLE, configure_features, digest, prev, read, sweep, write

RUN = TABLE.parent / "3eed-enclosing-diagnosis-20261129"


def adjudicate(job):
    from metrics import ious
    from run import EVALUATOR

    platform, row, target = job
    unique = {}
    indices = {name: [unique.setdefault(None if box is None else tuple(box), len(unique))
                      for box in boxes] for name, boxes in row["pool"].items()}
    values = ious(target, {i: b for b, i in unique.items()}, platform, row["suffix"], EVALUATOR)
    return {kind: {name: [scores[i] for i in ids] for name, ids in indices.items()}
            for kind, scores in values.items()}


def paired(platform, rows, executor, split):
    inventory = read(TABLE / "inventory.json")
    key = f"{platform}-{split}"
    f = TABLE / "labels-offline" / f"{key}.json"
    assert digest(f) == inventory["labels"][key]
    truth = {r["uid"]: r["box"] for r in read(f)}
    scores = list(executor.map(adjudicate, ((platform, row, truth[row["uid"]]) for row in rows), chunksize=16))
    return scores


def diagnostic(rows, scores):
    from score_table import summary

    out = {}
    for kind in ("official", "oriented"):
        old, new = (np.array([q[kind][k][r["selected"][k]] for r, q in zip(rows, scores, strict=True)])
                    for k in ("original", "enclosing"))
        before, after = (np.array([max(q[kind][k]) for q in scores]) for k in ("original", "enclosing"))
        lost = (old > .5) & (new <= .5)
        ratios = []
        for r, worse in zip(rows, lost, strict=True):
            if worse:
                a, b = (r["pool"][k][r["selected"][k]] for k in ("original", "enclosing"))
                if a is not None and b is not None:
                    ratios.append(float(np.prod(b[3:6]) / np.prod(a[3:6])))
        out[kind] = dict(original=summary(old), enclosing=summary(new), original_oracle=summary(before),
                         enclosing_oracle=summary(after), oracle_lost=int(((before > .5) & (after <= .5)).sum()),
                         oracle_gained=int(((before <= .5) & (after > .5)).sum()),
                         lost=int(lost.sum()), lost_no_passing_candidate=int((lost & (after <= .5)).sum()),
                         lost_despite_passing_candidate=int((lost & (after > .5)).sum()),
                         rescued=int(((old <= .5) & (new > .5)).sum()),
                         lost_volume_pairs=len(ratios), lost_volume_ratio_median=float(np.median(ratios)) if ratios else None,
                         lost_enlarged_fraction=float(np.mean(np.asarray(ratios) > 1. + 1.e-8)) if ratios else None)
    return out


def diagnosis(workers):
    from run import init_worker

    configure_features(False)
    release = read(prior.RUN / "release-seal.json")
    key = release["fit"]["geometry"]["union"]
    result, total_rows, total_scores = {}, [], []
    with ProcessPoolExecutor(workers, initializer=init_worker) as executor:
        for platform in PLATFORMS:
            f = prior.RUN / "predictions" / f"{platform}.json"
            stamp = f.with_suffix(".seal.json")
            seal = read(stamp)
            assert digest(stamp) == release["predictions"][platform] and digest(f) == seal["payload"]
            rows = [dict(uid=r["uid"], suffix=r["suffix"],
                         pool={a: r["pool"][f"{a}_{key}"] for a in prior.KINDS},
                         selected={a: r["selected"][f"{a}_{key}"]["union"] for a in prior.KINDS}) for r in read(f)]
            scores = paired(platform, rows, executor, "val")
            result[platform] = diagnostic(rows, scores)
            total_rows.extend(rows)
            total_scores.extend(scores)
    result["pooled"] = diagnostic(total_rows, total_scores)
    published = read(prior.RUN / "results.json")["metrics"]
    for kind, report in result["pooled"].items():
        for name in ("original", "enclosing", "original_oracle", "enclosing_oracle"):
            assert report[name] == published[kind]["union"][name]["pooled"]
    write(RUN / "val_diagnosis.json", result)


def extend(original, enclosing):
    from extent_core import box_key
    from lean import CAP

    boxes = list(original)
    if boxes == [None]:
        return boxes
    seen = {box_key(box) for box in boxes}
    for box in enclosing:
        if len(boxes) == CAP:
            break
        key = box_key(box)
        if key not in seen:
            boxes.append(box)
            seen.add(key)
    return boxes


def features(job):
    from param_calibration import pool
    from extent_core import describe_pool
    from lean import CAP

    frame, replies, key, old, new = job
    boxes, context = ([None], None) if replies is None else pool(frame, replies, key)[:2]
    assert boxes == old
    merged = extend(old, new)
    samples = []
    for pool_ in (old, merged):
        n = len(pool_)
        nodes, edges = np.zeros((CAP, 14), np.float32), np.zeros((CAP, CAP, 8), np.float32)
        valid = np.arange(CAP) < n
        if n > 1:
            nodes[:n], edges[:n, :n] = describe_pool(context, pool_, False)
        samples.append((nodes, edges, valid))
    return merged, samples


def probe(workers):
    import torch
    from safetensors.torch import load_file
    from run import choose
    from predict_table import blind
    from qwen_cache import get_replies, input_key

    configure_features(False)
    from extent_core import ExtentRanker

    pins = prior.lock()
    geometry, _, models, _ = sweep.final()
    key = geometry["union"]
    model, receipt = models["union"]
    sys.addaudithook(blind)
    torch.set_float32_matmul_precision("high")
    network = ExtentRanker().eval().cuda()
    network.load_state_dict(load_file(model))
    cache, _ = get_replies(prev.SOURCE)
    inventory = read(TABLE / "inventory.json")
    out = {}
    with ProcessPoolExecutor(workers) as executor:
        for p in PLATFORMS:
            f = TABLE / "inputs" / f"{p}-train.json"
            assert digest(f) == inventory["inputs"][f"{p}-train"] == pins["inputs"][f"{p}-train"]
            manifest = read(f)
            rows = [r for r in manifest if r["role"] == "calibration"]
            assert len(rows) == inventory["platforms"][p]["train"]["roles"]["calibration"]
            assert not {r["recording"] for r in rows} & {r["recording"] for r in manifest if r["role"] == "train"}
            cached = prior.RUN / f"{p}-pretrain.json"
            stamp = cached.with_suffix(".seal.json")
            seal = read(stamp)
            assert digest(cached) == seal["payload"] and not seal["labels_read"]
            assert digest(stamp) == read(prior.RUN / "pretrain.json")["per_platform"][p]["seal"]
            pools = [(r["uid"], r["variants"][key]["boxes"]) for r in read(cached)]
            assert [r["uid"] for r in rows] == [uid for uid, _ in pools]
            jobs = ((r["frame"], None if r["missing"] else cache[input_key(r["frame"])], key, boxes["original"],
                     boxes["enclosing"]) for r, (_, boxes) in zip(rows, pools, strict=True))
            outputs = []
            records = zip(rows, pools, executor.map(features, jobs, chunksize=6), strict=True)
            for group in batched(records, 96):
                selections = {}
                for arm_i, arm in enumerate(("original", "additive")):
                    x = np.stack([r[2][1][arm_i][0] for r in group])
                    e = np.stack([r[2][1][arm_i][1] for r in group])
                    mask = np.stack([r[2][1][arm_i][2] for r in group])
                    selections[arm] = choose(network, tuple(torch.as_tensor(a, device="cuda") for a in (x, e, mask)), "argmax")
                for i, (r, (_, boxes), (merged, _)) in enumerate(group):
                    outputs.append(dict(uid=r["uid"], suffix=r["frame"]["suffix"],
                                        pool={**boxes, "additive": merged}, selected={a: int(s[i]) for a, s in selections.items()}))
            f = RUN / f"{p}-train.json"
            write(f, outputs)
            out[p] = digest(f)
            print("Sealed additive hypotheses", p, len(outputs), flush=True)
    write(RUN / "train-seal.json", dict(model=receipt, payload=out, code=digest(Path(__file__)), labels_read=False))


def score(workers):
    from run import init_worker
    from score_table import avg, summary

    configure_features(False)
    proof = read(RUN / "train-seal.json")
    assert proof["code"] == digest(Path(__file__)) and not proof["labels_read"]
    all_scores, report = [], {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as executor:
        for p in PLATFORMS:
            f = RUN / f"{p}-train.json"
            assert digest(f) == proof["payload"][p]
            rows = read(f)
            values = paired(p, rows, executor, "train")
            scores = np.array([[v["official"][a][r["selected"][a]] for a in ("original", "additive")] +
                               [max(v["official"][a]) for a in ("original", "additive", "enclosing")]
                               for r, v in zip(rows, values, strict=True)])
            all_scores.append(scores)
            assert np.all(scores[:, 3] >= scores[:, 2])
            report[p] = dict(added=int(sum(len(r["pool"]["additive"]) > len(r["pool"]["original"]) for r in rows)),
                             selected_extra=sum(r["selected"]["additive"] >= len(r["pool"]["original"]) for r in rows),
                             full_original=sum(len(r["pool"]["original"]) == 18 for r in rows),
                             metrics=[summary(s) for s in scores.T])
    report["macro"] = [avg([report[p]["metrics"][i] for p in PLATFORMS]) for i in range(5)]
    report["pooled"] = [summary(s) for s in np.concatenate(all_scores).T]
    control = read(prev.RUN / "final-choice.json")
    calibration = control["calibration"]["union"][control["temperature"]["union"]]
    assert report["macro"][0] == calibration["macro"]
    assert all(report[p]["metrics"][0] == calibration["platforms"][p] for p in PLATFORMS)
    names = ["original", "additive", "original_oracle", "additive_oracle", "enclosing_oracle"]
    write(RUN / "train_probe.json", dict(columns=names, results=report, proof=proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("diagnose", "predict", "score"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    {"diagnose": diagnosis, "predict": probe, "score": score}[args.phase](args.workers)
