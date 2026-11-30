"""Compare P2 with frozen P1, separately exposing yaw and binding changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from p2_predict import HERE, bind, prepare, six, solve
from mechanism_inputs import init_worker, one_iou
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets
from run_p_diagnosis import BASE, EVIDENCE, QP
from face_groups import CACHE as FACE_ABLATION

ROOT = BASE.WORK / "runs"
P1 = ROOT / "3eed-semantic-boundary-20261130/no-top-robustness"
OUT = ROOT / "3eed-p2-simplified-20261130"
ARMS = ("P1", "P2 fixed yaw", "P2", "P2 no ground filter", "P2 no MAD", "P2 KDE only")
BINDING = ((True, True), (False, True), (True, False), (False, False))


def plan():
    return dict(code={f: BASE.digest(HERE / f) for f in ("p2_predict.py", "run_p2.py")},
                baselines={k: BASE.digest(v) for k, v in {
                    "P1": P1 / "seal.json", "original six face": QP / "predictions.seal.json",
                    "ground anchor only": FACE_ABLATION / "seal.json"}.items()},
                factors=list(six.FACTORS), previous_exposure=True, qwen_calls=0, tasks_trained=0,
                yaw_ranking="final normalized QP residual + inherited clipped first-ray residual",
                binding_ablation={arm: {"ground_filter": a, "trim_mad": b}
                                  for arm, (a, b) in zip(ARMS[2:], BINDING, strict=True)})


def archived(root, filename, manifest, field):
    path = root / filename
    seal = BASE.read(root / manifest)
    receipt = seal["panels"][filename.split(".")[0]]
    assert not seal.get("labels_read", False)
    assert BASE.digest(path) == (receipt if field is None else receipt[field])
    return BASE.read(path)


def same_box(a, b):
    if a is None or b is None:
        return a is b
    return np.allclose(a, b, atol=1e-9, rtol=0)


def run_case(task):
    item, p1, qp, ground = task
    assert item["uid"] == p1["uid"] == qp["uid"] == ground["uid"]
    scene, world = prepare(item["frame"], item["answers"])
    boxes = {f"P1@{f}": p1["boxes"][str(f)]["no top"] for f in six.FACTORS}
    force = {str(f): p1["boxes"][str(f)]["P"] for f in six.FACTORS}
    diagnostics = {}
    for name, (gf, mad) in zip(ARMS[2:], BINDING, strict=True):
        indices, plane = (np.empty(0, dtype=int), None) if world is None else bind(
            scene, world, ground_filter=gf, trim_mad=mad)
        if name == "P2":
            from hashlib import sha256
            fingerprint = sha256(np.sort(indices).astype("<i8").tobytes()).hexdigest() if len(indices) else None
            assert len(indices) == qp["support"] and fingerprint == qp["support_digest"]
            variant, _ = solve(scene, world, indices, plane, six.FACTORS, yaw_by_scale=force)
            assert same_box(variant["1.0"], ground["boxes"]["ground anchor only"]), (
                item["uid"], variant["1.0"], ground["boxes"]["ground anchor only"])
            boxes.update({f"P2 fixed yaw@{k}": v for k, v in variant.items()})
        variant, trace = solve(scene, world, indices, plane, six.FACTORS)
        boxes.update({f"{name}@{k}": v for k, v in variant.items()})
        diagnostics[name] = {"support": len(indices), "nominal": trace["1.0"]}
    p1_count = diagnostics["P2"]["nominal"]["poses"] + int("1.0" in qp["ray_loss"])
    return dict(uid=item["uid"], suffix=item["frame"]["suffix"], boxes=boxes,
                diagnostics=diagnostics, nominal_p1_logical_solves=p1_count)


def build(workers):
    sys.addaudithook(BASE.blind)
    panels, inputs = read_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in panels.items():
            f = f"{p}.predictions.json"
            source_p1 = archived(P1, f, "seal.json", None)
            source_qp = archived(QP, f, "predictions.seal.json", "payload")
            source_ground = archived(FACE_ABLATION, f, "seal.json", None)
            jobs = zip(items, source_p1, source_qp, source_ground, strict=True)
            rows = list(pool.map(run_case, jobs, chunksize=8))
            BASE.write(OUT / f, rows)
            hashes[p] = BASE.digest(OUT / f)
            print(p, len(rows), "queries × 3 scales sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(plan=plan(), sources=inputs, panels=hashes, labels_read=False))


def score_row(task):
    from metrics import box_geometry, oriented_iou

    panel, row, gt, old = task
    assert row["uid"] == old["uid"]
    label = gt["box"]
    if panel in PLATFORMS:
        vals = one_iou((panel, row, label))
    else:
        truth = box_geometry(label[:7])
        vals = {"oriented": {k: 0. if b is None else oriented_iou(truth, box_geometry(b))
                             for k, b in row["boxes"].items()}}
    for metric, scores in vals.items():
        for f in six.FACTORS:
            assert scores[f"P1@{f}"] == old[metric][f"no top@{f}"]
            scores[f"Lite-B@{f}"] = old[metric][f"Lite-B@{f}"]
    boxes = row["boxes"]
    base, alt = boxes["P1@1.0"], boxes["P2@1.0"]
    yaw_changed = base is not None and alt is not None and abs(np.sin(base[6] - alt[6])) > 1e-8
    return dict(uid=row["uid"], platform=panel, recording=gt["recording"], yaw_changed=bool(yaw_changed),
                diagnostics=row["diagnostics"], p1_solves=row["nominal_p1_logical_solves"], **vals)


def summarize(rows):
    from collections import defaultdict

    clusters = defaultdict(list)
    for i, r in enumerate(rows):
        clusters[r["platform"], r["recording"]].append(i)
    groups = list(clusters.values())
    sizes = np.asarray([len(g) for g in groups])
    draws = np.random.default_rng(20261130).integers(len(groups), size=(5000, len(groups)))

    def paired(change):
        sums = np.asarray([change[g].sum() for g in groups])
        sampled = sums[draws].sum(1) / sizes[draws].sum(1)
        return dict(pp=100 * float(change.mean()), ci95=(100 * np.quantile(sampled, [.025, .975])).tolist())

    result = dict(n=len(rows), recordings=len(groups), changed_yaw=sum(r["yaw_changed"] for r in rows),
                  p1_mean_logical_solves=float(np.mean([r["p1_solves"] for r in rows])))
    result["binding"] = {}
    base_support = [r["diagnostics"]["P2"]["support"] for r in rows]
    for arm in ARMS[2:]:
        rows_arm = [r["diagnostics"][arm] for r in rows]
        result["binding"][arm] = dict(
            mean_support=float(np.mean([r["support"] for r in rows_arm])),
            empty_support=sum(r["support"] == 0 for r in rows_arm),
            support_count_changed=sum(r["support"] != n for r, n in zip(rows_arm, base_support, strict=True)),
            fallback=sum(r["nominal"]["solved"] == 0 for r in rows_arm),
            ground_row=sum(r["nominal"]["has_ground_row"] for r in rows_arm),
            mean_logical_solves=float(np.mean([r["nominal"]["poses"] for r in rows_arm])))
    for m in ("official", "oriented"):
        if m not in rows[0]:
            continue
        values = {f: {a: np.asarray([r[m][f"{a}@{f}"] for r in rows]) for a in (*ARMS, "Lite-B")}
                  for f in six.FACTORS}
        result[m] = {}
        for f, scores in values.items():
            block = {}
            for a, v in scores.items():
                p1 = scores["P1"]
                d = dict(miou=100 * float(v.mean()), acc25=100 * float((v > .25).mean()),
                         acc50=100 * float((v > .50).mean()), versus_p1=paired(v - p1),
                         acc50_vs_p1=paired((v > .50).astype(float) - (p1 > .50)))
                if a in ("P2", "P2 fixed yaw"):
                    d["versus_lite_b"] = paired(v - scores["Lite-B"])
                    if f != 1.0:
                        delta_nominal = values[1.][a] - values[1.]["P1"]
                        d["robustness_vs_p1"] = paired(v - p1 - delta_nominal)
                if a.startswith("P2 no") or a == "P2 KDE only":
                    d["versus_p2"] = paired(v - scores["P2"])
                if a == "P2":
                    d["versus_fixed_yaw"] = paired(v - scores["P2 fixed yaw"])
                block[a] = d
            result[m][str(f)] = block
    return result


def score(workers):
    seal = BASE.read(OUT / "seal.json")
    assert not seal["labels_read"] and seal["plan"] == plan()
    inputs, pins = read_inputs()
    assert pins == seal["sources"]
    install_scoring_geometry()
    by_panel = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, items in inputs.items():
            file = OUT / f"{p}.predictions.json"
            assert BASE.digest(file) == seal["panels"][p]
            data = BASE.read(file)
            labels = targets(p, items)
            p1 = BASE.read(P1 / f"{p}.scored.json")
            jobs = ((p, row, labels[row["uid"]], old) for row, old in zip(data, p1, strict=True))
            by_panel[p] = list(pool.map(score_row, jobs, chunksize=16))
            BASE.write(OUT / f"{p}.scored.json", by_panel[p])
            print(p, len(by_panel[p]), "queries scored", flush=True)
    by_panel["3EED"] = [r for p in PLATFORMS for r in by_panel[p]]
    by_panel["Mono3DRefer"] = by_panel["mono-test"] + by_panel["mono-train"]
    BASE.write(HERE / "results.json", dict(protocol=plan(), prediction_sha256=BASE.digest(OUT / "seal.json"),
                                          panels={p: summarize(data) for p, data in by_panel.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    {"build": build, "score": score}[args.stage](args.workers)
