"""Compare mean and centered attention windows using the sealed E3 cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "3eed_d4_language_selection_20261130"
sys.path.insert(0, str(SOURCE))
from evaluate import CORE, RUN as OLD, WIDTH_FACTOR, Region, base, candidate_inputs, d3, fit_region
from evaluate import get_scene, init_worker, one_iou, summary, truth_membership, valid_windows, weights_on_returns
from run_qwen_3eed import D4_REGISTRATION

RUN = base.WORK / "runs/3eed-d4-attention-window-20261130"
ARMS = ("D4", "E3", "E4", "E5", "E3-shuffled", "E4-shuffled", "E5-shuffled")
FORMS = ("E3", "E4", "E5")


def forms(mass, counts, roi_mean, suffix):
    return {"E3" + suffix: mass, "E4" + suffix: mass / counts,
            "E5" + suffix: mass - counts * roi_mean}


def sums(values, order, left, right):
    prefix = np.r_[0., np.cumsum(values[order], dtype=np.float64)]
    return prefix[right] - prefix[left]


def roi_tokens(scene, ids, shape):
    size = np.asarray(shape[::-1])
    at = np.floor(scene.uv[ids] / scene.size * size).astype(int).clip(0, size - 1)
    return at[:, 1] * size[0] + at[:, 0]


def token_collision(token_ids, target):
    positive = np.bincount(token_ids, weights=target, minlength=int(token_ids.max())+1)
    negative = np.bincount(token_ids, weights=~target, minlength=len(positive))
    shared = (positive > 0) & (negative > 0)
    npos, nneg = int(positive.sum()), int(negative.sum())
    pairs = npos * nneg
    ceiling = None
    if pairs:
        # Pairwise AUROC is maximized by ordering tokens by GT-positive fraction.
        counts = positive + negative
        fraction = np.divide(positive, counts, out=np.zeros_like(positive), where=counts > 0)
        ranks = rankdata(fraction[token_ids])
        ceiling = float((ranks[target].sum() - npos * (npos + 1) / 2) / pairs)
    return dict(target=npos, outside=nneg, target_shared=int(positive[shared].sum()),
                outside_shared=int(negative[shared].sum()), occupied=int((positive+negative > 0).sum()),
                target_tokens=int((positive > 0).sum()), mixed=int(shared.sum()),
                positive_negative_pairs=pairs, same_token_pairs=int(positive @ negative),
                auroc_ceiling=ceiling)


def pairwise(scores, hits):
    pairs = [(i, j) for i, j in combinations(range(len(hits)), 2) if hits[i] != hits[j]]
    if not pairs:
        return None
    margins = [(scores[i] - scores[j]) * int(hits[i] - hits[j]) for i, j in pairs]
    return float(np.mean([(1. if m > 0 else .5 if m == 0 else 0.) for m in margins]))


def judge(args):
    platform, item, reply, frozen, marks, signal, truth, old = args
    scene, span, regions = get_scene(item, reply)
    assert [r.associated.tolist() for r in regions] == [m["associated"] for m in marks["candidates"]]
    boxes = dict.fromkeys(ARMS, frozen["boxes"]["D4"])
    result = dict(uid=item["uid"], support={}, competition={}, collision=None, best_gt=None,
                  count_override=False, e4_more_gt_on_override=False, e5_more_gt_on_override=False)
    if regions:
        ids = np.flatnonzero(scene.evidence.g.inside(scene.uv, scene.window))
        order, ends, counts, starts = valid_windows(scene.rays[ids, 2], WIDTH_FACTOR * span)
        stop = ends[starts]
        sizes = counts[starts]
        fixed_scores = {"D4": sizes}
        k3 = [np.searchsorted(ids, r.associated) for r in regions]
        k3_sizes = np.array([len(r.associated) for r in regions])
        k3_scores = {"D4": k3_sizes}
        assert np.shape(signal["field"]) == np.shape(signal["shuffled_field"])
        for field, suffix in (("field", ""), ("shuffled_field", "-shuffled")):
            grid = np.asarray(signal[field], dtype=np.float64)
            weights = weights_on_returns(scene, ids, grid)
            tokens = roi_tokens(scene, ids, grid.shape)
            assert np.array_equal(weights, grid.ravel()[tokens])
            fixed_scores.update(forms(sums(weights, order, starts, stop), sizes, weights.mean(), suffix))
            k3_scores.update(forms(np.array([weights[k].sum() for k in k3]), k3_sizes, weights.mean(), suffix))
        choices = {a: int(np.lexsort((starts, -sizes, -v))[0]) for a, v in fixed_scores.items()}
        selected = {a: ids[order[starts[i]:stop[i]]] for a, i in choices.items()}
        assert np.array_equal(selected["D4"], regions[0].associated)
        assert fit_region(scene, regions[0])["box"] == boxes["D4"]
        # Every selection above uses only image and LiDAR signals. GT enters below.
        target = truth_membership(scene, truth, ids)
        result["collision"] = token_collision(tokens, target)
        hits = sums(target, order, starts, stop).astype(int)
        k3_hits = np.array([target[i].sum() for i in k3], dtype=int)
        result["competition"] = {a: pairwise(v, k3_hits) for a, v in k3_scores.items()}
        result["best_gt"] = int(hits.max())
        i = choices["E3"]
        # A smaller window ranks higher by mean attention and has strictly more GT support.
        overrides = (sizes < sizes[i]) & (fixed_scores["E4"] > fixed_scores["E4"][i]) & (hits > hits[i])
        result["count_override"] = bool(overrides.any())
        result["no_target_in_D4_window"] = bool(hits[choices["D4"]] == 0 and hits.max() > 0)
        for a in FORMS[1:]:
            result[a.lower() + "_more_gt_on_override"] = bool(overrides.any() and hits[choices[a]] > hits[i])
        for arm, chosen in selected.items():
            index = choices[arm]
            result["support"][arm] = dict(returns=len(chosen), hits=int(hits[index]),
                                          same_as_D4=bool(np.array_equal(chosen, selected["D4"])))
            if not result["support"][arm]["same_as_D4"]:
                points = scene.evidence.g.rigid_xyz(scene.rays[chosen], scene.evidence.raw["transform"])
                boxes[arm] = fit_region(scene, Region(points, chosen, float(fixed_scores[arm][index])))["box"]
        assert all([result["support"][a]["returns"], result["support"][a]["hits"]] == old["support"][a]
                   for a in ("D4", "E3", "E3-shuffled"))
        assert result["best_gt"] == old["best_fixed"] and result["collision"]["target"] == old["roi_gt"]
    scores = one_iou((platform, dict(suffix=frozen["suffix"], boxes=boxes), truth))
    for kind, values in scores.items():
        assert all(values[a] == old[kind][a] for a in ("D4", "E3", "E3-shuffled"))
    return dict(result, **scores)


def aggregate(rows):
    selected = [r for r in rows if r["support"]]
    visible = [r for r in selected if r["collision"]["target"] > 0]
    feasible = [r for r in visible if r["best_gt"] > 0]
    misses = [r for r in feasible if r["no_target_in_D4_window"]]
    arms = {}
    for name in ARMS:
        pairs = [r["competition"][name] for r in visible if r["competition"][name] is not None]
        arms[name] = dict(
            precision=float(np.mean([r["support"][name]["hits"]/r["support"][name]["returns"] for r in selected])),
            recall=float(np.mean([r["support"][name]["hits"]/r["collision"]["target"] for r in visible])),
            top1_best_gt=int(sum(r["support"][name]["hits"] == r["best_gt"] for r in feasible)),
            top3_distinct_pairwise=float(np.mean(pairs)), pairwise_n=len(pairs),
            retains_any_target_on_D4_miss=sum(r["support"][name]["hits"] > 0 for r in misses),
            same_selected_window_as_D4=sum(r["support"][name]["same_as_D4"] for r in selected),
            mean_selected_returns=float(np.mean([r["support"][name]["returns"] for r in selected])),
        )
    token_stats = [r["collision"] for r in visible]
    collision = {k: sum(v[k] for v in token_stats) for k in token_stats[0] if k != "auroc_ceiling"}
    collision["macro_target_shared"] = float(np.mean([v["target_shared"] / v["target"] for v in token_stats]))
    auroc = [v for v in token_stats if v["auroc_ceiling"] is not None]
    collision["auroc_n"] = len(auroc)
    collision["macro_auroc_ceiling"] = float(np.mean([v["auroc_ceiling"] for v in auroc]))
    return dict(n=len(rows), selected=len(selected), with_gt_roi=len(visible), with_gt_window=len(feasible),
                misses=len(misses),
                count_override=sum(r["count_override"] for r in visible),
                e4_more_gt_on_override=sum(r["e4_more_gt_on_override"] for r in visible),
                e5_more_gt_on_override=sum(r["e5_more_gt_on_override"] for r in visible),
                selections=arms, token_collision=collision,
                scores={kind:{a: summary(np.array([r[kind][a] for r in rows])) for a in ARMS}
                        for kind in ("official", "oriented")})


def execute(workers):
    from qwen_cache import input_key
    chosen, full, inventory, cache, banks = candidate_inputs()
    language = base.read(OLD / "language.seal.json")
    prior_result = base.read(OLD / "results.json")
    assert language["candidates"] == base.digest(OLD / "candidates.seal.json") and language["labels_read"] is False
    assert language["code"] == base.digest(SOURCE / "read_language.py")
    assert prior_result["language_seal"] == base.digest(OLD / "language.seal.json")
    core = base.read(CORE / "core-seal.json")
    assert core["plan"] == base.digest(CORE / "plan.json")
    assert base.read(CORE / "plan.json")["registration"] == base.digest(D4_REGISTRATION)
    prepared = {}
    for p, queries in chosen.items():
        language_path = OLD / f"{p}.language.json"
        assert language["payloads"][p] == base.digest(language_path)
        predictions = CORE / "predictions" / f"{p}.json"
        stamp = predictions.with_suffix(".seal.json")
        assert core["predictions"][p] == base.digest(stamp)
        receipt = base.read(stamp)
        assert receipt["payload"] == base.digest(predictions) and receipt["labels_read"] is False
        frozen = base.read(predictions)
        assert [r["uid"] for r in frozen] == [r["uid"] for r in full[p]]
        signals = base.read(language_path)
        old = base.read(OLD / f"{p}.scores.json")
        assert [r["uid"] for r in signals] == [r["uid"] for r in old] == [r["uid"] for r in queries]
        prepared[p] = {r["uid"]: r for r in frozen}, signals, old

    RUN.mkdir(parents=True, exist_ok=True)
    raw = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, queries in chosen.items():
            label_path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert base.digest(label_path) == inventory["labels"][f"{p}-val"]
            labels = {r["uid"]: r["box"] for r in base.read(label_path)}
            frozen, signals, old = prepared[p]
            jobs = ((p, r, None if r["missing"] else cache[input_key(r["frame"])], frozen[r["uid"]],
                     marks, signal, labels[r["uid"]], baseline)
                    for r, marks, signal, baseline in zip(queries, banks[p], signals, old, strict=True))
            raw[p] = list(pool.map(judge, jobs, chunksize=8))
            base.write(RUN / f"{p}.scores.json", raw[p])
            print(p, len(raw[p]), "queries verified", flush=True)
    groups = {p: [r["recording"] for r in v] for p, v in chosen.items()}
    parts = {**raw, "pooled": [r for batch in raw.values() for r in batch]}
    results = {p: aggregate(v) for p, v in parts.items()}
    for p, v in results.items():
        for kind, values in v["scores"].items():
            assert all(values[a] == prior_result["results"][p]["IoU"][kind][a]
                       for a in ("D4", "E3", "E3-shuffled"))
    comparisons = {}
    for a, b in [(a, "D4") for a in ARMS[1:]] + [(a, a+"-shuffled") for a in FORMS]:
        values = {p: {"TF2": np.asarray([r["official"][a] for r in v]),
                      "historical_F": np.asarray([r["official"][b] for r in v])} for p,v in raw.items()}
        comparisons[a + "_vs_" + b] = d3.previous.paired(values, groups)
    doc = dict(results=results, paired_official=comparisons,
               source_language=base.digest(OLD / "language.seal.json"),
               source_plan=base.digest(OLD / "plan.json"), code=base.digest(Path(__file__)),
               d4_registration=base.digest(D4_REGISTRATION), model_forwards=0, training_steps=0)
    base.write(RUN / "results.json", doc)
    (HERE / "results.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(results["pooled"]["scores"]["official"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    execute(parser.parse_args().workers)
