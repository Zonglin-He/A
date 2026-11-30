"""Rescore frozen 3EED controls and optionally sealed, full-coverage peer predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "3eed_d4_paper_20261130"))
from core_ablation import RUN as CORE, base, d3, one_iou
from run_qwen_3eed import D4_REGISTRATION
from score_table import summary

RUN = base.WORK / "runs/3eed-d4-external-baselines-20261130"
CONTROLS = ("frozen_qwen", "D4")


def validate_rows(rows, roster):
    keys = [(row["uid"], row["suffix"]) for row in rows]
    expected = [(row["uid"], row["frame"]["suffix"]) for row in roster]
    if keys != expected:
        raise ValueError("Predictions must follow the full sealed query roster, including missing predictions.")


def load_peer(name, folder, platform, roster, inv):
    path = folder / f"{platform}.json"
    seal_path = path.with_suffix(".seal.json")
    seal = base.read(seal_path)
    if (seal["payload"] != base.digest(path) or seal["labels_read"] is not False
            or seal["roster"] != inv["inputs"][f"{platform}-val"]
            or seal["coordinate_system"] != "3eed_raw_lidar_center_lwh_zyx_radians"):
        raise ValueError(f"Invalid prediction seal for {name}/{platform}")
    rows = base.read(path)
    validate_rows(rows, roster)
    for row in rows:
        if row["box"] is None:
            continue
        box = np.asarray(row["box"], dtype=float)
        if box.shape not in ((7,), (9,)) or not np.isfinite(box).all() or (box[3:6] <= 0).any():
            raise ValueError(f"Invalid metric 3D box from {name} for {row['uid']}")
    return rows, base.digest(seal_path)


def score(peers, workers):
    seal = base.read(CORE / "core-seal.json")
    assert seal["plan"] == base.digest(CORE / "plan.json")
    assert seal["result"] == base.digest(CORE / "core-results.json")
    assert base.read(CORE / "plan.json")["registration"] == base.digest(D4_REGISTRATION)
    previous = base.read(CORE / "core-results.json")
    roster, inv = base.roster()
    data, receipts = {}, {}
    methods = (*CONTROLS, *peers)
    # Read and validate every participant's predictions before opening the labels.
    for platform, group in roster.items():
        path = CORE / "predictions" / f"{platform}.json"
        seal_path = path.with_suffix(".seal.json")
        assert seal["predictions"][platform] == base.digest(seal_path)
        receipt = base.read(seal_path)
        assert receipt["payload"] == base.digest(path) and receipt["labels_read"] is False
        rows = base.read(path)
        validate_rows(rows, group)
        for row in rows:
            row["boxes"] = {name: row["boxes"][name] for name in CONTROLS}
        receipts[platform] = {"controls": base.digest(seal_path)}
        for name, folder in peers.items():
            external, receipts[platform][name] = load_peer(name, folder, platform, group, inv)
            for row, other in zip(rows, external, strict=True):
                row["boxes"][name] = other["box"]
        data[platform] = rows

    RUN.mkdir(parents=True, exist_ok=True)
    raw = {}
    with ProcessPoolExecutor(workers, initializer=d3.previous.init_eval) as pool:
        for platform, rows in data.items():
            labels = base.TABLE / "labels-offline" / f"{platform}-val.json"
            assert base.digest(labels) == inv["labels"][f"{platform}-val"]
            truth = {row["uid"]: row["box"] for row in base.read(labels)}
            assert truth.keys() == {row["uid"] for row in rows}
            tasks = ((platform, row, truth[row["uid"]]) for row in rows)
            raw[platform] = list(pool.map(one_iou, tasks, chunksize=32))
            base.write(RUN / f"{platform}.scores.json",
                       [dict(uid=row["uid"], **item) for row, item in zip(rows, raw[platform], strict=True)])

    results = {}
    groups = {platform: [row["recording"] for row in rows] for platform, rows in roster.items()}
    for kind in ("official", "oriented"):
        values = {platform: {name: np.array([row[kind][name] for row in rows]) for name in methods}
                  for platform, rows in raw.items()}
        platform_scores = {platform: {name: summary(v) for name, v in scores.items()}
                           for platform, scores in values.items()}
        pooled = {name: summary(np.concatenate([v[name] for v in values.values()])) for name in methods}
        for name in CONTROLS:
            assert pooled[name] == previous["metrics"][kind]["pooled"][name]
            assert all(v[name] == previous["metrics"][kind]["platform"][p][name]
                       for p, v in platform_scores.items())
        results[kind] = dict(platform=platform_scores, pooled=pooled,
                             d4_minus={name: d3.previous.paired({
                                 p: {"TF2": vals["D4"], "historical_F": vals[name]} for p, vals in values.items()
                             }, groups) for name in methods if name != "D4"})
    counts = {p: {name: sum(row["boxes"][name] is not None for row in rows) for name in methods}
              for p, rows in data.items()}
    base.write(RUN / "results.json", dict(
        counts=base.COUNTS, predictions_present=counts, metrics=results,
        d4_registration=base.digest(D4_REGISTRATION), label_reads_after_prediction_seals=True,
        evaluator_sha256=base.digest(base.WORK / "assets/upstream-3eed/utils/eval_det.py"),
        input_sha256={p: inv["inputs"][f"{p}-val"] for p in roster}, prediction_seals=receipts,
    ))
    print(results["official"]["pooled"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--peer", nargs=2, action="append", default=[], metavar=("NAME", "SEALED_FOLDER"))
    cli.add_argument("--workers", default=6, type=int)
    args = cli.parse_args()
    folders = {name: Path(folder) for name, folder in args.peer}
    if len(folders) != len(args.peer) or set(folders) & set(CONTROLS):
        cli.error("Peer names must be unique and distinct from the built-in controls.")
    score(folders, args.workers)
