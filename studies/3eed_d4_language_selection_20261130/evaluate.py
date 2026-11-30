"""Build D4 window candidates and score language-conditioned selection offline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_center_diagnosis_20261130"))
from diagnose import CORE, MIN_SUPPORT, WIDTH_FACTOR, UngroundedEvidence, base, d3, init_worker
from diagnose import Region, depth_regions, fit_region, one_iou, prepare, validate_rows
from run_qwen_3eed import D4_REGISTRATION
from score_table import summary

RUN = base.WORK / "runs/3eed-d4-language-selection-20261130"
PANEL_N = 128
K = 3
MAX_MARKS = 96
SALT = "D4-language-window-dev-20261130-v1"
ARMS = ("D4", "E1", "E2", "E3", "Oracle-K3")
CONTROLS = ("E1-shuffled", "E3-shuffled")


def stable(value):
    return sha256(f"{SALT}|{value}".encode()).hexdigest()


def panel():
    roster, inventory = base.roster()
    chosen = {p: sorted(rows, key=lambda r: stable(r["uid"]))[:PANEL_N] for p, rows in roster.items()}
    cache, pin = base.replies(roster)
    assert pin == base.locked()["qwen"] and not any(pin["absent"].values())
    return chosen, roster, inventory, cache, pin


def get_scene(item, reply):
    scene, span = prepare(item["frame"], reply, None)
    if scene is None or scene.window is None:
        return scene, span, []
    evidence = UngroundedEvidence(item["frame"], None)
    evidence.raw = scene.evidence.raw
    scene = replace(scene, evidence=evidence)
    return scene, span, depth_regions(evidence, scene.spec, scene.size, scene.window, span, K)


def make_record(args):
    item, reply = args
    scene, _, regions = get_scene(item, reply)
    candidates = []
    for region in regions:
        ids = region.associated
        uv = scene.uv[ids]
        # Uniformly sample the display points across pixel order. Scores use every return.
        display = np.lexsort((uv[:, 0], uv[:, 1]))
        if len(display) > MAX_MARKS:
            display = display[np.linspace(0, len(display) - 1, MAX_MARKS, dtype=int)]
        candidates.append(dict(associated=ids.tolist(), marks=uv[display].tolist(),
                               median=np.median(uv, axis=0).tolist()))
    letters = sorted("ABC"[:len(candidates)], key=lambda c: stable(item["uid"] + "|" + c))
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], candidates=candidates, letters=letters)


def build(workers):
    from qwen_cache import input_key
    sys.addaudithook(base.blind)
    chosen, _, inventory, cache, pin = panel()
    run_plan = dict(salt=SALT, cap=K, min_support=MIN_SUPPORT, width_factor=WIDTH_FACTOR,
                    marks=MAX_MARKS, dataset={p: inventory["inputs"][f"{p}-val"] for p in chosen},
                    queries={p: [r["uid"] for r in rows] for p, rows in chosen.items()},
                    qwen_cache=pin, registration=base.digest(D4_REGISTRATION),
                    code={f: base.digest(HERE / f) for f in ("evaluate.py", "read_language.py")},
                    labels_read=False)
    RUN.mkdir(parents=True, exist_ok=True)
    base.write(RUN / "plan.json", run_plan)
    seals = {}
    with ProcessPoolExecutor(workers, initializer=d3.d2.init_worker, initargs=({},)) as pool:
        for p, rows in chosen.items():
            tasks = ((r, None if r["missing"] else cache[input_key(r["frame"])]) for r in rows)
            out = list(pool.map(make_record, tasks, chunksize=8))
            assert [r["uid"] for r in out] == run_plan["queries"][p]
            file = RUN / f"{p}.candidates.json"
            base.write(file, out)
            seals[p] = base.digest(file)
            print(p, "label-blind panel", len(rows), "with 2+ candidates",
                  sum(len(r["candidates"]) > 1 for r in out), flush=True)
    base.write(RUN / "candidates.seal.json", dict(plan=base.digest(RUN / "plan.json"), payloads=seals, labels_read=False))


def candidate_inputs():
    chosen, roster, inventory, cache, pin = panel()
    labels = base.read(RUN / "plan.json")
    receipt = base.read(RUN / "candidates.seal.json")
    assert receipt["plan"] == base.digest(RUN / "plan.json") and receipt["labels_read"] is False
    assert labels["qwen_cache"] == pin and labels["registration"] == base.digest(D4_REGISTRATION)
    assert labels["code"] == {f: base.digest(HERE / f) for f in ("evaluate.py", "read_language.py")}
    banks = {}
    for p, rows in chosen.items():
        file = RUN / f"{p}.candidates.json"
        assert receipt["payloads"][p] == base.digest(file)
        banks[p] = base.read(file)
        assert [r["uid"] for r in banks[p]] == labels["queries"][p] == [r["uid"] for r in rows]
    return chosen, roster, inventory, cache, banks


def truth_membership(scene, target, ids):
    from metrics import box_geometry

    model = scene.evidence.g.rigid_xyz(scene.rays[ids], scene.evidence.raw["transform"])
    raw = scene.evidence.g.rigid_xyz(model, scene.raw_from_model)
    center, half, axes, _ = box_geometry(target[:7])
    return (abs((raw - center) @ axes) <= half + 1e-8).all(axis=1)


def valid_windows(depths, width):
    order = np.argsort(depths, kind="stable")
    z = depths[order]
    ends = np.searchsorted(z, z + width, side="right")
    counts = ends - np.arange(len(z))
    starts = np.flatnonzero(counts >= MIN_SUPPORT)
    return order, ends, counts, starts


def weights_on_returns(scene, ids, grid):
    image = np.asarray(grid, dtype=float)
    assert image.ndim == 2 and np.isfinite(image).all() and (image >= 0).all() and image.max() > 0
    size = np.asarray(image.shape[::-1])
    coords = np.floor(scene.uv[ids] / scene.size * size).astype(int).clip(0, size - 1)
    return image[coords[:, 1], coords[:, 0]]


def weighted_region(scene, ids, info, weights):
    order, ends, counts, starts = info
    prefix = np.r_[0., np.cumsum(weights[order])]
    score = prefix[ends[starts]] - prefix[starts]
    best = int(np.lexsort((starts, -counts[starts], -score))[0])
    left = starts[best]
    selected = ids[order[left:ends[left]]]
    points = scene.evidence.g.rigid_xyz(scene.rays[selected], scene.evidence.raw["transform"])
    return Region(points, selected, float(score[best]))


def judge(task):
    p, item, reply, frozen, prior, marks, labels, signal = task
    scene, span, regions = get_scene(item, reply)
    count = len(regions)
    assert [r.associated.tolist() for r in regions] == [m["associated"] for m in marks["candidates"]]
    result = dict(uid=item["uid"], k=count, roi_gt=0, best_fixed=0, candidate_hits=[], counts=[])
    measured = {}
    boxes = dict.fromkeys((*ARMS, *CONTROLS), frozen["boxes"]["D4"])
    if count:
        ids = np.flatnonzero(scene.evidence.g.inside(scene.uv, scene.window))
        target = truth_membership(scene, labels, ids)
        info = valid_windows(scene.rays[ids, 2], WIDTH_FACTOR * span)
        order, ends, _, starts = info
        prefix = np.r_[0, np.cumsum(target[order], dtype=int)]
        hits = [int(target[np.searchsorted(ids, r.associated)].sum()) for r in regions]
        result.update(roi_gt=int(target.sum()), best_fixed=int((prefix[ends[starts]] - prefix[starts]).max()),
                      candidate_hits=hits, counts=[len(r.associated) for r in regions])
        assert hits[0] <= max(hits) <= result["best_fixed"] <= result["roi_gt"]
        if signal is not None:
            chosen = dict.fromkeys((*ARMS, *CONTROLS), regions[0])
            chosen["Oracle-K3"] = regions[int(np.argmax(hits))]
            if count >= 2:
                for arm, logits in (("E1", signal["logits"]), ("E1-shuffled", signal["shuffled_logits"])):
                    probability = np.exp(np.asarray(logits) - max(logits))
                    chosen[arm] = regions[int(probability.argmax())]
                    if arm == "E1":
                        chosen["E2"] = regions[int((probability * np.asarray(result["counts"])).argmax())]
            for arm, name in (("E3", "field"), ("E3-shuffled", "shuffled_field")):
                weights = weights_on_returns(scene, ids, signal[name])
                chosen[arm] = weighted_region(scene, ids, info, weights)
                if target.any() and (~target).any():
                    from scipy.stats import rankdata
                    a, b = target.sum(), (~target).sum()
                    measured[arm] = float((rankdata(weights)[target].sum() - a * (a + 1) / 2) / (a * b))
            original = fit_region(scene, regions[0])["box"]
            assert original == frozen["boxes"]["D4"]
            for arm, region in chosen.items():
                if not np.array_equal(region.associated, regions[0].associated):
                    boxes[arm] = fit_region(scene, region)["box"]
            result["support"] = {arm: [len(r.associated), int(target[np.searchsorted(ids, r.associated)].sum())]
                                 for arm, r in chosen.items()}
    if signal is None:
        return result
    scores = one_iou((p, dict(suffix=frozen["suffix"], boxes=boxes), labels))
    assert all(scores[k]["D4"] == prior[k]["D4"] for k in scores)
    return dict(result, point_auroc=measured, **scores)


def summarize_coverage(rows):
    active = [r for r in rows if r["k"] and r["roi_gt"]]
    multi = [r for r in active if r["k"] > 1]
    missed = [r for r in active if r["candidate_hits"][0] == 0]
    return dict(n=len(rows), histogram={str(k): sum(r["k"] == k for r in rows) for k in range(4)},
                with_target=len(active), gt_visible_multi=len(multi),
                missed_all=len(missed), recovered_by_candidates=sum(max(r["candidate_hits"]) > 0 for r in missed),
                recall_D4=float(np.mean([r["candidate_hits"][0] / r["roi_gt"] for r in active])),
                recall_K3=float(np.mean([max(r["candidate_hits"]) / r["roi_gt"] for r in active])),
                recall_all_fixed=float(np.mean([r["best_fixed"] / r["roi_gt"] for r in active])))


def summarize(rows):
    out = dict(IoU={kind: {a: summary(np.array([r[kind][a] for r in rows])) for a in (*ARMS, *CONTROLS)}
                    for kind in ("official", "oriented")}, support={}, point_auroc={})
    active = [r for r in rows if r["k"]]
    visible = [r for r in active if r["roi_gt"]]
    for a in (*ARMS, *CONTROLS):
        out["support"][a] = dict(precision=float(np.mean([r["support"][a][1] / r["support"][a][0] for r in active])),
                                 recall=float(np.mean([r["support"][a][1] / r["roi_gt"] for r in visible])),
                                 selected=len(active), visible=len(visible))
    for a in ("E3", "E3-shuffled"):
        values = [r["point_auroc"][a] for r in rows if a in r["point_auroc"]]
        out["point_auroc"][a] = dict(n=len(values), mean=float(np.mean(values)) if values else None)
    return out


def offline(workers, *, coverage):
    from qwen_cache import input_key

    chosen, full, inventory, cache, banks = candidate_inputs()
    pins = base.read(CORE / "core-seal.json")
    assert pins["plan"] == base.digest(CORE / "plan.json")
    frozen = {}
    for p, roster in full.items():
        path = CORE / "predictions" / f"{p}.json"
        seal = path.with_suffix(".seal.json")
        assert base.digest(seal) == pins["predictions"][p]
        assert base.read(seal)["payload"] == base.digest(path) and not base.read(seal)["labels_read"]
        rows = base.read(path)
        validate_rows(rows, roster)
        frozen[p] = {r["uid"]: r for r in rows}
    signals = {}
    if not coverage:
        proof = base.read(RUN / "language.seal.json")
        assert proof["candidates"] == base.digest(RUN / "candidates.seal.json") and not proof["labels_read"]
        for p, rows in chosen.items():
            file = RUN / f"{p}.language.json"
            assert proof["payloads"][p] == base.digest(file)
            signals[p] = base.read(file)
            assert [r["uid"] for r in signals[p]] == [r["uid"] for r in rows]
    raw = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, rows in chosen.items():
            label_path = base.TABLE / "labels-offline" / f"{p}-val.json"
            assert base.digest(label_path) == inventory["labels"][f"{p}-val"]
            targets = {r["uid"]: r["box"] for r in base.read(label_path)}
            prior = {r["uid"]: r for r in base.read(CORE / "predictions" / f"{p}.scores.json")}
            jobs = ((p, row, None if row["missing"] else cache[input_key(row["frame"])],
                     frozen[p][row["uid"]], prior[row["uid"]], bank, targets[row["uid"]],
                     None if coverage else signal)
                    for row, bank, signal in zip(rows, banks[p], signals.get(p, [None] * len(rows)), strict=True))
            raw[p] = list(pool.map(judge, jobs, chunksize=8))
            if not coverage:
                base.write(RUN / f"{p}.scores.json", raw[p])
    subsets = {**raw, "pooled": [r for items in raw.values() for r in items]}
    counts = {p: summarize_coverage(v) for p, v in subsets.items()}
    if coverage:
        base.write(RUN / "coverage.json", counts)
        print(counts, flush=True)
        return
    assert counts == base.read(RUN / "coverage.json")
    grouped = {p: [r["recording"] for r in rows] for p, rows in chosen.items()}
    combined = {p: summarize(rows) for p, rows in subsets.items()}
    official = {a: d3.previous.paired({
        p: {"TF2": np.asarray([r["official"][a] for r in v]),
            "historical_F": np.asarray([r["official"]["D4"] for r in v])}
        for p, v in raw.items()
    }, grouped) for a in (*ARMS[1:], *CONTROLS)}
    base.write(RUN / "results.json", dict(
        coverage=counts, results=combined, paired_official=official,
        recordings={p: len(set(g)) for p, g in grouped.items()},
        protocol=base.digest(RUN / "plan.json"), language_seal=base.digest(RUN / "language.seal.json"),
        model_execution=base.read(RUN / "language.seal.json")["execution"],
        d4_registration=base.digest(D4_REGISTRATION),
        multi_only={p: summarize([r for r in v if r["k"] > 1]) for p, v in subsets.items()},
    ))
    print(combined["pooled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "coverage", "score"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.phase == "build":
        build(args.workers)
    else:
        offline(args.workers, coverage=args.phase == "coverage")
