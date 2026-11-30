"""Seal same-landmark left/right predictions and score them on frozen 3EED pairs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys

import numpy as np

from read_landmarks import HERE, BASE, OUT, panels, protocol as model_protocol
from landmark_spans import parse_adjacent
from p3_predict import bind, prepare
from run_p3 import OUT as P3, archived, init_worker, one_iou
from panels import install_scoring_geometry, read_inputs, targets

SIDES = ("left", "right")
ARMS = ("P3", "natural", "reversed")
MODEL_OUT = OUT
SPAN_MODE = "strict"


def protocol():
    return dict(source_model=BASE.digest(MODEL_OUT / "read-seal.json"), source_p3=BASE.digest(P3 / "seal.json"),
                source=BASE.digest(HERE / "evaluate_relations.py"),
                span_code=BASE.digest(HERE / "landmark_spans.py"), span_mode=SPAN_MODE,
                candidate_pool="Two independently sealed P3 candidates, from the two original queries",
                directional_test="Sign of the candidate vs landmark projected median horizontal coordinate",
                control_rule="First successful anchor per fixed pair order, swap only the signed relation",
                labels_read=False, qwen_training_steps=0)


def choice(x, landmark, side):
    if any(v is None for v in x):
        return None
    matched = [i for i, v in enumerate(x) if (v < landmark if side == "left" else v > landmark)]
    return matched[0] if len(matched) == 1 else None


def predict_pair(job):
    pair, output, query, previous = job
    assert pair["rgb_sha"] == output["rgb_sha"]
    ids = [r["uid"] for r in pair["queries"]]
    supports = [r["regions"][0] if r["regions"] else [] for r in pair["queries"]]
    scenes = [prepare(r["frame"], r["answers"]) for r in query]
    selected = next((i for i, (_, world) in enumerate(scenes) if world is not None), None)
    scene, world = (None, None) if selected is None else scenes[selected]
    boxes = [r["boxes"]["P3"] for r in previous]
    assert ids == [r["uid"] for r in query] == [r["uid"] for r in previous]
    if scene is not None:
        for s, w in scenes:
            if w is not None:
                assert np.array_equal(s.uv, scene.uv) and np.array_equal(w, world)
    u = [float(np.median(scene.uv[index, 0])) if index else None for index in supports]
    choices = [dict(P3=i, natural=i, reversed=i) for i in range(2)]
    statuses = list(output["status"])
    anchors = [None, None]
    control = None
    all_candidate_returns = np.union1d(*supports)
    for i, proposal in enumerate(output["natural"]):
        if proposal is None:
            continue
        if scene is None:
            statuses[i] = "no calibrated scene"
            continue
        window = np.asarray(proposal["box"], dtype=float) * np.tile(scene.size, 2) / 1000.
        indices, _ = bind(replace(scene, window=window), world)
        if not len(indices):
            statuses[i] = "no landmark LiDAR support"
            continue
        if len(np.intersect1d(indices, all_candidate_returns)) * 2 >= len(indices):
            statuses[i] = "overlap with candidate support"
            continue
        landmark = float(np.median(scene.uv[indices, 0]))
        anchors[i] = dict(indices=indices.tolist(), u=landmark, box=proposal["box"], name=proposal["landmark"],
                          side=proposal["side"])
        sides = {s: choice(u, landmark, s) for s in SIDES}
        if control is None:
            control = dict(anchor=i, by_side=sides)
        a = proposal["side"]
        b = "right" if a == "left" else "left"
        if sides[a] is None or sides[b] is None or any(x is None for x in boxes):
            statuses[i] = "no two-sided candidate decision"
            continue
        choices[i].update(natural=sides[a], reversed=sides[b])
        statuses[i] = "applied"
    return dict(rgb_sha=pair["rgb_sha"], uids=ids, suffix=[r["frame"]["suffix"] for r in query],
                supports=supports, boxes=boxes, anchors=anchors, selections=choices, statuses=statuses, control=control)


def build(workers):
    sys.addaudithook(BASE.blind)
    OUT.mkdir(exist_ok=True)
    _, collection = panels()
    source, _ = read_inputs()
    model = BASE.read(MODEL_OUT / "read-seal.json")
    assert model["protocol"] == model_protocol() and not model["labels_read"]
    payloads = {}
    extracted = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, pairs in collection.items():
            path = MODEL_OUT / f"{p}.landmarks.json"
            assert BASE.digest(path) == model["payloads"][p]
            items = {r["uid"]:r for r in source[p]}
            predictions = {r["uid"]:r for r in archived(P3, f"{p}.predictions.json", "seal.json", None)}
            jobs = []
            for pair, response in zip(pairs, BASE.read(path), strict=True):
                if SPAN_MODE == "adjacent":
                    reads = parse_adjacent(response["raw"], pair["texts"])
                    response = response | {"natural": [r for r, _ in reads], "status": [status for _, status in reads]}
                ids = [q["uid"] for q in pair["queries"]]
                jobs.append((pair, response, [items[i] for i in ids], [predictions[i] for i in ids]))
            extracted[p] = dict(Counter(s for _, response, _, _ in jobs for s in response["status"]))
            rows = list(pool.map(predict_pair, jobs, chunksize=4))
            location = OUT / f"{p}.sealed.json"
            BASE.write(location, rows)
            payloads[p] = BASE.digest(location)
            print(p, Counter(s for r in rows for s in r["statuses"]), flush=True)
    BASE.write(OUT / "prediction-seal.json", dict(protocol=protocol(), payloads=payloads, extracted=extracted, labels_read=False))


def target_membership(world, label):
    from metrics import box_geometry

    center, half, rotation, _ = box_geometry(label["box"][:7])
    return (np.abs((world - center) @ rotation) <= half + 1e-8).all(axis=1)


def score_pair(job):
    p, row, items, labels, previous = job
    assert row["uids"] == [r["uid"] for r in items] == [r["uid"] for r in previous]
    records = []
    for j, gt in enumerate(labels):
        values = one_iou((p, dict(suffix=row["suffix"][j], boxes={str(i): box for i, box in enumerate(row["boxes"])}),
                          gt["box"]))
        assert values["official"][str(j)] == previous[j]["official"]["P3"]
        vals = {a: values["official"][str(row["selections"][j][a])] for a in ARMS}
        records.append(dict(recording=gt["recording"], platform=p, route=row["statuses"][j],
                            candidate_oracle=max(values["official"].values()), iou=vals,
                            moved=row["selections"][j]["natural"] != j, direction_agrees=None))
    control = row["control"]
    audit = dict(status="no aligned landmark")
    if control is not None:
        scene, world = prepare(items[0]["frame"], items[0]["answers"])
        if world is None:
            scene, world = prepare(items[1]["frame"], items[1]["answers"])
        target = [target_membership(world, g) for g in labels]
        for i, candidate in enumerate(row["anchors"]):
            if candidate is None or target[i].sum() < 5:
                continue
            if (target[0] | target[1])[candidate["indices"]].mean() >= .50:
                continue
            x = float(np.median(scene.uv[target[i], 0]))
            if x != candidate["u"]:
                side = "left" if x < candidate["u"] else "right"
                records[i]["direction_agrees"] = candidate["side"] == side
        a = row["anchors"][control["anchor"]]
        from_targets = (target[0] | target[1])[a["indices"]].mean()
        if from_targets >= .50:
            audit["status"] = "landmark overlap with annotated target"
        elif not all(m.sum() >= 5 for m in target):
            audit["status"] = "insufficient labelled visible target returns"
        else:
            u = [float(np.median(scene.uv[each, 0])) for each in target]
            gt_side = {side: choice(u, a["u"], side) for side in SIDES}
            if any(i is None for i in gt_side.values()):
                audit["status"] = "GT targets not on opposite sides of landmark"
            else:
                truth_ids = {}
                for k, r in enumerate(row["supports"]):
                    hits = [int(m[r].sum()) for m in target]
                    truth_ids[k] = None if max(hits) < 5 or hits[0] == hits[1] else int(np.argmax(hits))
                predicted = {s: truth_ids.get(control["by_side"][s]) for s in SIDES}
                covered = len(set(truth_ids.values()) - {None}) == 2
                audit = dict(status="GT targets on opposite sides", coverage=covered,
                             resolves_both=all(predicted[s] == gt_side[s] for s in SIDES),
                             changes_candidate=(control["by_side"]["left"] != control["by_side"]["right"]
                                                and None not in control["by_side"].values()),
                             correct_directions=sum(predicted[s] == gt_side[s] for s in SIDES))
    return dict(records=records, audit=audit)


def summary(rows):
    if not rows:
        return {"n": 0}
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["platform"], r["recording"]].append(i)
    blocks = list(groups.values())
    cnt = np.array([len(b) for b in blocks])
    draw = np.random.default_rng(20261130).integers(len(blocks), size=(5000, len(blocks)))

    def effect(delta):
        totals = np.array([delta[b].sum() for b in blocks])
        values = 100 * totals[draw].sum(1) / cnt[draw].sum(1)
        return dict(pp=100 * float(delta.mean()), ci95=np.quantile(values, [.025, .975]).tolist())

    values = {a: np.array([r["iou"][a] for r in rows]) for a in ARMS}
    return dict(n=len(rows), recordings=len(blocks), moves=sum(r["moved"] for r in rows),
                oracle_acc50=100 * np.mean([r["candidate_oracle"] > .5 for r in rows]),
                scores={a: dict(miou=100 * float(v.mean()), acc50=100 * float((v > .5).mean()))
                        for a, v in values.items()},
                natural_vs_P3=dict(miou=effect(values["natural"] - values["P3"]),
                                   acc50=effect((values["natural"] > .5).astype(float) - (values["P3"] > .5))),
                natural_vs_reversed=dict(miou=effect(values["natural"] - values["reversed"]),
                    acc50=effect((values["natural"] > .5).astype(float) - (values["reversed"] > .5))))


def describe(pairs):
    rows = [v for r in pairs for v in r["records"]]
    stages = Counter(r["route"] for r in rows)
    controls = [r["audit"] for r in pairs]
    eligible = [r for r in controls if r["status"] == "GT targets on opposite sides"]
    active = [r for r in rows if r["route"] == "applied"]
    return dict(paired_images=len(pairs), natural_statuses=stages, all_queries=summary(rows),
                measurable_natural_directions=sum(r["direction_agrees"] is not None for r in rows),
                directions_agree_with_gt=sum(r["direction_agrees"] is True for r in rows),
                measurable_applied_directions=sum(r["direction_agrees"] is not None for r in active),
                applied_directions_agree_with_gt=sum(r["direction_agrees"] is True for r in active),
                valid_natural=summary(active), control={"statuses":Counter(r["status"] for r in controls),
                "valid":len(eligible), "both_targets_covered":sum(r["coverage"] for r in eligible),
                "changes_candidate":sum(r["changes_candidate"] for r in eligible),
                "both_correct":sum(r["resolves_both"] for r in eligible),
                "correct_directions":sum(r["correct_directions"] for r in eligible)})


def score(workers):
    install_scoring_geometry()
    inputs, _ = read_inputs()
    original = BASE.read(OUT / "prediction-seal.json")
    assert original["protocol"] == protocol() and not original["labels_read"]
    by_platform = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, stamp in original["payloads"].items():
            path = OUT / f"{p}.sealed.json"
            assert BASE.digest(path) == stamp
            rows = BASE.read(path)
            keys = {k for r in rows for k in r["uids"]}
            selected = {r["uid"]:r for r in inputs[p] if r["uid"] in keys}
            labels = targets(p, list(selected.values()))
            prev = {r["uid"]: r for r in BASE.read(P3 / f"{p}.scored.json") if r["uid"] in keys}
            jobs = ((p, r, [selected[k] for k in r["uids"]], [labels[k] for k in r["uids"]],
                     [prev[k] for k in r["uids"]]) for r in rows)
            values = list(pool.map(score_pair, jobs, chunksize=6))
            BASE.write(OUT / f"{p}.scored.json", values)
            by_platform[p] = values
    by_platform["3EED"] = [item for group in by_platform.values() for item in group]
    BASE.write(HERE / f"{SPAN_MODE}-results.json", dict(extractions=original["extracted"], aggregate={p: describe(r) for p, r in by_platform.items()},
        protocol=protocol(), seal=BASE.digest(OUT / "prediction-seal.json")))
    print("3EED landmark experiment finished", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    cli.add_argument("--workers", default=8, type=int)
    cli.add_argument("--span", choices=("strict", "adjacent"), default="strict")
    a = cli.parse_args()
    SPAN_MODE = a.span
    if SPAN_MODE == "adjacent":
        OUT = MODEL_OUT / "adjacent"
    {"build": build, "score": score}[a.stage](a.workers)
