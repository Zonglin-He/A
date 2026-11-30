"""Full paired size-perturbation replay with the top pseudo-measurement removed."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from boundary_geometry import BASE, DIAGNOSIS, HERE, PREVIOUS, QP, RUN, compare_top, six
from face_groups import CACHE as DIAGNOSED_TOP
from panels import PLATFORMS, install_scoring_geometry, read_inputs, targets
from run_p_diagnosis import EVIDENCE
from mechanism_inputs import init_worker, one_iou

OUT = RUN / "no-top-robustness"
ARMS = ("Lite-B", "P", "no top")


def pins():
    comparisons = {"previous_P": PREVIOUS / "predictions.seal.json",
                   "QP": QP / "predictions.seal.json", "known_no_top": DIAGNOSED_TOP / "seal.json"}
    return dict(code={f: BASE.digest(HERE / f) for f in ("boundary_geometry.py", Path(__file__).name)},
                sources={n: BASE.digest(p) for n, p in comparisons.items()},
                factors=list(six.FACTORS), draws=5000, qwen_calls=0, label_access=False)


def build(workers):
    sys.addaudithook(BASE.blind)
    items, _ = read_inputs()
    plan = pins()
    OUT.mkdir(parents=True, exist_ok=True)
    prior = BASE.read(PREVIOUS / "predictions.seal.json")
    qp = BASE.read(QP / "predictions.seal.json")
    old_abs = BASE.read(DIAGNOSED_TOP / "seal.json")
    sealed = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, cases in items.items():
            filename = f"{p}.predictions.json"
            inputs = ((QP, qp["panels"][p]["payload"]), (PREVIOUS, prior["panels"][p]["payload"]),
                      (DIAGNOSED_TOP, old_abs["panels"][p]))
            bank = []
            for path, sha in inputs:
                file = path / filename
                assert BASE.digest(file) == sha
                bank.append(BASE.read(file))
            rows = list(pool.map(compare_top, zip(cases, *bank, strict=True), chunksize=14))
            file = OUT / filename
            BASE.write(file, rows)
            sealed[p] = BASE.digest(file)
            print(p, len(rows), "three-scale outputs sealed", flush=True)
    BASE.write(OUT / "seal.json", dict(protocol=plan, panels=sealed, labels_read=False))


def score_query(task):
    from metrics import box_geometry, oriented_iou

    p, r, prior_p, lite, gt = task
    assert r["uid"] == lite["uid"] == prior_p["uid"]
    gt_box = gt["box"]
    boxes = {f"{arm}@{key}": box for key, group in r["boxes"].items() for arm, box in group.items()}
    boxes.update({f"Lite-B@{f}": lite["boxes"][f"Lite-B@{f:g}"] for f in six.FACTORS})
    if p in PLATFORMS:
        values = one_iou((p, dict(boxes=boxes, suffix=r["suffix"]), gt_box))
    else:
        g = box_geometry(gt_box[:7])
        values = {"oriented": {n: 0. if b is None else oriented_iou(g, box_geometry(b)) for n, b in boxes.items()}}
    for which, block in values.items():
        for f in six.FACTORS:
            assert block[f"P@{f}"] == prior_p[which][f"P@{f}"]
    return dict(uid=r["uid"], platform=p, recording=gt["recording"], active=r["active"], **values)


def significance(rows, seed=20261130):
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[r["platform"], r["recording"]].append(i)
    ids = list(buckets.values())
    n = np.array([len(v) for v in ids])
    indices = np.random.default_rng(seed).integers(len(ids), size=(5000, len(ids)))

    def apply(delta):
        totals = np.array([delta[v].sum() for v in ids])
        boot = totals[indices].sum(1) / n[indices].sum(1)
        return dict(pp=100 * float(np.mean(delta)), ci95=(100 * np.quantile(boot, [.025, .975])).tolist())
    return apply


def summary(rows):
    result = dict(n=len(rows), active={k: sum(r["active"][k] for r in rows) for k in rows[0]["active"]})
    significance_of = significance(rows)
    for m in ("official", "oriented"):
        if m not in rows[0]:
            continue
        out = {}
        q = lambda f, a: np.asarray([r[m][f"{a}@{f}"] for r in rows])
        for f in six.FACTORS:
            vals = {a: q(f, a) for a in ARMS}
            block = {a: dict(miou=100 * float(v.mean()), acc25=100 * float((v > .25).mean()),
                             acc50=100 * float((v > .50).mean())) for a, v in vals.items()}
            for a in ("P", "Lite-B"):
                d = vals["no top"] - vals[a]
                block[f"comparison vs {a}"] = dict(miou=significance_of(d),
                    acc50=significance_of((vals["no top"] > .50).astype(float) - (vals[a] > .50)))
                if f != 1.:
                    block[f"comparison vs {a}"]["perturbation_loss_reduction"] = significance_of(
                        d - (q(1., "no top") - q(1., a)))
            out[str(f)] = block
        result[m] = out
    return result


def score(workers):
    sealed = BASE.read(OUT / "seal.json")
    assert sealed["protocol"] == pins() and not sealed["labels_read"]
    items, _ = read_inputs()
    install_scoring_geometry()
    data = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p, cases in items.items():
            f = OUT / f"{p}.predictions.json"
            assert BASE.digest(f) == sealed["panels"][p]
            lite = EVIDENCE / f"{p}.json"
            assert BASE.digest(lite) == BASE.read(EVIDENCE / f"{p}.seal.json")["predictions"]
            rows = BASE.read(f)
            labels = targets(p, cases)
            prev = BASE.read(PREVIOUS / f"{p}.scored.json")
            tasks = ((p, r, a, b, labels[r["uid"]]) for r, a, b in zip(rows, prev, BASE.read(lite), strict=True))
            data[p] = list(pool.map(score_query, tasks, chunksize=18))
            BASE.write(OUT / f"{p}.scored.json", data[p])
            print(p, len(data[p]), "queries scored", flush=True)
    data["3EED"] = [r for p in PLATFORMS for r in data[p]]
    data["Mono3DRefer"] = data["mono-test"] + data["mono-train"]
    BASE.write(HERE / "top-robustness.json", dict(protocol=pins(), seal=BASE.digest(OUT / "seal.json"),
                                                panels={p: summary(v) for p, v in data.items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("build", "score"))
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    {"build": build, "score": score}[a.stage](a.workers)
