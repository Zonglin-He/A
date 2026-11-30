"""Score fixed D4 depth-window selection controls on the existing 384-query panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from read_points import BANDS, HERE, OLD, RUN, base, candidate_inputs, plan
from evaluate import CORE, WIDTH_FACTOR, d3, fit_region, get_scene, init_worker, one_iou, summary
from evaluate import truth_membership, valid_windows, weighted_region, weights_on_returns
from run_qwen_3eed import D4_REGISTRATION

OLD_ARMS = ("D4", "E3", "E3-shuffled", "Oracle-K3")
ATTENTION = ("E3", "E3-shuffled", *BANDS, *(name + "-shuffled" for name in BANDS))
SPATIAL = ("E7", "E8", "E8-shuffled")
ARMS = (*OLD_ARMS, *BANDS, *(name + "-shuffled" for name in BANDS), *SPATIAL)


def negative_distance(points, projection):
    offsets = points[:, None, :] - projection[None, :, :]
    return -float(np.sqrt(np.einsum("ijk,ijk->ij", offsets, offsets).min(axis=1)).mean())


def pairwise(scores, hits):
    values = [(scores[i] - scores[j]) * (int(hits[i]) - int(hits[j]))
              for i, j in combinations(range(len(hits)), 2) if hits[i] != hits[j]]
    return float(np.mean(np.sign(values) * 0.5 + 0.5)) if values else None


def judge(task):
    platform, item, reply, frozen, bank, original, signal, old_scores, truth = task
    scene, span, regions = get_scene(item, reply)
    assert [r.associated.tolist() for r in regions] == [m["associated"] for m in bank["candidates"]]
    assert frozen["uid"] == item["uid"] == original["uid"] == signal["uid"] == old_scores["uid"]
    k = len(regions)
    boxes = dict.fromkeys(ARMS, frozen["boxes"]["D4"])
    record = dict(uid=item["uid"], k=k, support={}, point_auroc={}, candidates={},
                  roi_gt=0, selected_points=len(signal["points"]), shuffled_points=len(signal["shuffled_points"]),
                  best_window_hits=0, point_geometry=None, wrong_point_geometry=None)
    if k:
        ids = np.flatnonzero(scene.evidence.g.inside(scene.uv, scene.window))
        positions = [np.searchsorted(ids, r.associated) for r in regions]
        counts = np.asarray([len(positions_i) for positions_i in positions])
        info = valid_windows(scene.rays[ids, 2], WIDTH_FACTOR * span)
        chosen = dict.fromkeys(ARMS, regions[0])
        scores = {"D4": counts}
        fields = {"E3": original["field"], "E3-shuffled": original["shuffled_field"],
                  **signal["bands"], **{a + "-shuffled": arr for a, arr in signal["shuffled_bands"].items()}}
        weights = {a: weights_on_returns(scene, ids, grid) for a, grid in fields.items()}
        for a, values in weights.items():
            scores[a] = np.array([values[idx].sum() for idx in positions])
            chosen[a] = weighted_region(scene, ids, info, values)
        center = ((scene.window[:2] + scene.window[2:]) * 0.5)[None, :]
        point_sets = {"E7": center}
        for name, key in (("E8", "points"), ("E8-shuffled", "shuffled_points")):
            if signal[key]:
                point_sets[name] = np.asarray(signal[key]) * (scene.size / 1000.)
        for a in SPATIAL:
            if k > 1 and a in point_sets:
                scores[a] = np.array([negative_distance(point_sets[a], scene.uv[r.associated]) for r in regions])
            else:
                scores[a] = counts
            chosen[a] = regions[int(scores[a].argmax())]
        assert fit_region(scene, regions[0])["box"] == boxes["D4"]
        parsed_boxes = {tuple(regions[0].associated): boxes["D4"]}
        for a, region in chosen.items():
            if a == "Oracle-K3":
                continue
            key = tuple(region.associated)
            if key not in parsed_boxes:
                parsed_boxes[key] = fit_region(scene, region)["box"]
            boxes[a] = parsed_boxes[key]

        # Labels enter only after determining all non-oracle windows and boxes.
        target = truth_membership(scene, truth, ids)
        hits = np.array([int(target[idx].sum()) for idx in positions])
        max_hits = int(hits.max())
        assert hits.tolist() == old_scores["candidate_hits"]
        record.update(roi_gt=int(target.sum()), best_window_hits=max_hits)
        chosen["Oracle-K3"] = regions[int(hits.argmax())]
        oracle_key = tuple(chosen["Oracle-K3"].associated)
        boxes["Oracle-K3"] = parsed_boxes[oracle_key] if oracle_key in parsed_boxes else fit_region(
            scene, chosen["Oracle-K3"])["box"]
        record["support"] = {
            a: dict(n=len(r.associated), hits=int(target[np.searchsorted(ids, r.associated)].sum()),
                    same_as_d4=bool(np.array_equal(r.associated, regions[0].associated)))
            for a, r in chosen.items()
        }
        for a, values in {**scores, "Oracle-K3": hits}.items():
            record["candidates"][a] = dict(pairwise=pairwise(values, hits),
                                           top1=int(hits[int(values.argmax())]) == max_hits)
        if target.any() and (~target).any():
            positive = int(target.sum())
            negative = len(target) - positive
            record["point_auroc"] = {a: float((rankdata(values)[target].sum() - positive*(positive+1)/2)
                                                   / (positive*negative)) for a, values in weights.items()}
            for a in ("E3", "E3-shuffled"):
                assert record["point_auroc"][a] == old_scores["point_auroc"][a]
        if k > 1 and target.any():
            uv = scene.uv[ids[target]]
            extent = float(np.linalg.norm(scene.window[2:] - scene.window[:2]))
            # Compare target-point proximity on identical valid-E8 queries and image coordinates.
            for arm, key in (("E8", "point_geometry"), ("E8-shuffled", "wrong_point_geometry")):
                if arm in point_sets:
                    points = point_sets[arm]
                    record[key] = dict(
                        normalized_to_truth=-negative_distance(points, uv) / extent,
                        center_to_truth=-negative_distance(center, uv) / extent,
                        in_qwen_roi=float(np.mean(((points >= scene.window[:2])
                                                    & (points <= scene.window[2:])).all(axis=1))),
                    )
        for a in OLD_ARMS:
            s = record["support"][a]
            assert [s["n"], s["hits"]] == old_scores["support"][a]
    values = one_iou((platform, dict(suffix=frozen["suffix"], boxes=boxes), truth))
    for kind, metrics in values.items():
        assert all(metrics[a] == old_scores[kind][a] for a in OLD_ARMS)
    return dict(record, **values)


def average(items):
    values = list(items)
    return float(np.mean(values)) if values else None


def aggregate(rows):
    active = [r for r in rows if r["k"]]
    visible = [r for r in active if r["roi_gt"]]
    competitive = [r for r in visible if r["k"] > 1 and r["best_window_hits"]]
    multi = [r for r in active if r["k"] > 1]
    missed = [r for r in competitive if r["support"]["D4"]["hits"] == 0]
    metrics = {}
    for a in ARMS:
        pair = [r["candidates"][a]["pairwise"] for r in competitive
                if r["candidates"][a]["pairwise"] is not None]
        metrics[a] = dict(
            precision=average(r["support"][a]["hits"] / r["support"][a]["n"] for r in active),
            recall=average(r["support"][a]["hits"] / r["roi_gt"] for r in visible),
            k3_top1=average(r["candidates"][a]["top1"] for r in competitive),
            k3_pairwise=average(pair), k3_pairwise_n=len(pair),
            changes=sum(not r["support"][a]["same_as_d4"] for r in active),
            rescued_points=sum(r["support"][a]["hits"] > 0 for r in missed),
            mean_returns=average(r["support"][a]["n"] for r in active),
        )
    proximity = {}
    for key in ("point_geometry", "wrong_point_geometry"):
        data = [r[key] for r in rows if r[key] is not None]
        proximity[key] = {"n": len(data)}
        for field in ("normalized_to_truth", "center_to_truth", "in_qwen_roi"):
            proximity[key][field] = average(v[field] for v in data)
    return dict(
        n=len(rows), active=len(active), visible=len(visible), multi=len(multi),
        competitive=len(competitive), recoverable_d4_misses=len(missed),
        point_histogram={str(n): sum(r["selected_points"] == n for r in multi) for n in range(6)},
        wrong_point_histogram={str(n): sum(r["shuffled_points"] == n for r in multi) for n in range(6)},
        proximity=proximity, support=metrics,
        point_auroc={a: dict(n=sum(a in r["point_auroc"] for r in rows),
                            mean=average(r["point_auroc"][a] for r in rows if a in r["point_auroc"]))
                     for a in ATTENTION},
        scores={kind: {a: summary(np.array([r[kind][a] for r in rows])) for a in ARMS}
                for kind in ("official", "oriented")},
    )


def execute(workers):
    from qwen_cache import input_key

    chosen, full, inventory, cache, banks = candidate_inputs()
    assert base.read(RUN / "plan.json") == json.loads(json.dumps(plan()))
    seal = base.read(RUN / "signals.seal.json")
    assert seal["plan"] == base.digest(RUN / "plan.json") and seal["labels_read"] is False
    language = base.read(OLD / "language.seal.json")
    core = base.read(CORE / "core-seal.json")
    assert core["plan"] == base.digest(CORE / "plan.json")
    assert base.read(CORE / "plan.json")["registration"] == base.digest(D4_REGISTRATION)
    all_inputs = {}
    for platform, queries in chosen.items():
        new_path = RUN / f"{platform}.signals.json"
        old_path = OLD / f"{platform}.language.json"
        assert seal["payloads"][platform] == base.digest(new_path)
        assert language["payloads"][platform] == base.digest(old_path)
        prediction = CORE / "predictions" / f"{platform}.json"
        stamp = prediction.with_suffix(".seal.json")
        assert core["predictions"][platform] == base.digest(stamp)
        receipt = base.read(stamp)
        assert receipt["payload"] == base.digest(prediction) and receipt["labels_read"] is False
        frozen = base.read(prediction)
        assert [r["uid"] for r in frozen] == [r["uid"] for r in full[platform]]
        originals = base.read(old_path)
        signals = base.read(new_path)
        old_scores = base.read(OLD / f"{platform}.scores.json")
        assert [r["uid"] for r in originals] == [r["uid"] for r in signals] == [
            r["uid"] for r in old_scores] == [r["uid"] for r in queries]
        all_inputs[platform] = ({r["uid"]: r for r in frozen}, originals, signals, old_scores)

    raw = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, queries in chosen.items():
            label_path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert base.digest(label_path) == inventory["labels"][f"{p}-val"]
            labels = {r["uid"]: r["box"] for r in base.read(label_path)}
            frozen, originals, signals, old_scores = all_inputs[p]
            jobs = ((p, row, None if row["missing"] else cache[input_key(row["frame"])],
                     frozen[row["uid"]], bank, original, signal, old, labels[row["uid"]])
                    for row, bank, original, signal, old in zip(
                        queries, banks[p], originals, signals, old_scores, strict=True))
            raw[p] = list(pool.map(judge, jobs, chunksize=8))
            base.write(RUN / f"{p}.scores.json", raw[p])
            print(p, len(raw[p]), "queries verified", flush=True)
    groups = {p: [r["recording"] for r in queries] for p, queries in chosen.items()}
    results = {p: aggregate(rows) for p, rows in raw.items()}
    results["pooled"] = aggregate([r for rows in raw.values() for r in rows])
    previous = base.read(OLD / "results.json")
    for p, result in results.items():
        for kind, values in result["scores"].items():
            assert all(values[a] == previous["results"][p]["IoU"][kind][a] for a in OLD_ARMS)
    comparisons = {}
    pairs = [(a, "D4") for a in (*BANDS, "E7", "E8")]
    pairs += [("E8", "E7"), ("E8", "E8-shuffled"), *((a, a + "-shuffled") for a in BANDS)]
    for a, b in pairs:
        evidence = {p: {"TF2": np.array([r["official"][a] for r in rows]),
                        "historical_F": np.array([r["official"][b] for r in rows])} for p, rows in raw.items()}
        comparisons[a + "_vs_" + b] = d3.previous.paired(evidence, groups)
    document = dict(
        results=results, paired_official=comparisons, recordings={p: len(set(g)) for p, g in groups.items()},
        plan=seal["plan"], signal_seal=base.digest(RUN / "signals.seal.json"),
        execution=seal["execution"], layer_sizes=seal["layer_sizes"],
        max_attention_replay_error=seal["max_attention_replay_error"],
        d4_registration=base.digest(D4_REGISTRATION),
        source_candidates=language["candidates"], source_attention=base.digest(OLD / "language.seal.json"),
    )
    base.write(RUN / "results.json", document)
    (HERE / "results.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(results["pooled"]["scores"]["official"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    execute(parser.parse_args().workers)
