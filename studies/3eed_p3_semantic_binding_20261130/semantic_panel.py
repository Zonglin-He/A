"""Prepare same-image referring pairs and seal the competing depth regions before text scoring."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys

from semantic_regions import HERE, bind, competition
from p3_predict import prepare, solve_p3
from run_p3 import BASE, OUT as FROZEN, QP, archived, init_worker
from panels import PLATFORMS, read_inputs
from native_cohort import choose_pairs, quantize

OUT = BASE.WORK / "runs/3eed-p3-semantic-binding-20261130"
REGISTRATION = HERE.parents[1] / "QWEN_P3_CANDIDATE.json"
MAX_PAIRS = 64


def plan():
    locked = BASE.read(REGISTRATION)
    for item in (locked["entry"], *locked["dependency_pins"]):
        assert BASE.digest(HERE.parents[1] / item["file"]) == item["sha256"]
    return dict(code={f: BASE.digest(HERE / f) for f in ("semantic_regions.py", "semantic_panel.py", "prefill.py", "score_binding.py")},
                source_p3=BASE.digest(FROZEN / "seal.json"), p3_registration=BASE.digest(REGISTRATION),
                model_revision=locked["qwen_revision"], cap_pairs_per_platform=MAX_PAIRS,
                same_image_rule="Distinct text, native ROI IoU <= 0.5, one hashed pair per image.",
                pair_inclusion="At least one query has two KDE regions; labels only verify distinct GT boxes later.",
                number_regions=3, nominal_prior=True, train_steps=0, labels_read=False)


def query(item, frozen, q):
    scene, world = prepare(item["frame"], item["answers"])
    if world is None:
        assert not q["support"]
        return dict(uid=item["uid"], regions=[], heights=[], roi_count=0)
    ids, plane = bind(scene, world)
    fingerprint = sha256(sorted_bytes(ids)).hexdigest() if len(ids) else None
    assert len(ids) == q["support"] and fingerprint == q["support_digest"]
    regions, heights, roi = competition(scene, world, ids, plane)
    if regions:
        replay, _ = solve_p3(scene, world, ids)
        assert replay["1.0"] == frozen["boxes"]["P3"]
    return dict(uid=item["uid"], regions=[r.tolist() for r in regions], heights=heights, roi_count=len(roi))


def sorted_bytes(ids):
    return ids[ids.argsort()].astype("<i8").tobytes()


def inspect_pair(task):
    p, left, right, caches, qp = task
    assert left["frame"]["rgb_sha"] == right["frame"]["rgb_sha"]
    work = [query(r, caches[r["uid"]], qp[r["uid"]]) for r in (left, right)]
    return dict(platform=p, rgb_sha=left["frame"]["rgb_sha"], rgb=left["frame"]["rgb"],
                texts=[r["frame"]["text"] for r in (left, right)], queries=work)


def build(workers):
    sys.addaudithook(BASE.blind)
    source, pins = read_inputs()
    record = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    payloads = {}
    stats = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for p in PLATFORMS:
            possible = []
            for item in source[p]:
                rect = None if item["answers"] is None else quantize(item["answers"]["2d"]["value"])
                if rect is not None:
                    possible.append(item | {"native": rect})
            pairs = choose_pairs(possible)
            f = f"{p}.predictions.json"
            cache = {r["uid"]: r for r in archived(FROZEN, f, "seal.json", None)}
            qp = {r["uid"]: r for r in archived(QP, f, "predictions.seal.json", "payload")}
            selected = []
            inspected = 0
            # Trade Python serialization overhead for a deterministic early stop.
            for off in range(0, len(pairs), 24):
                batch = pairs[off:off + 24]
                jobs = ((p, a, b, {r["uid"]: cache[r["uid"]] for r in (a, b)},
                         {r["uid"]: qp[r["uid"]] for r in (a, b)}) for a, b in batch)
                for item in pool.map(inspect_pair, jobs, chunksize=3):
                    inspected += 1
                    if any(len(q["regions"]) >= 2 for q in item["queries"]):
                        selected.append(item)
                    if len(selected) == MAX_PAIRS:
                        break
                if len(selected) == MAX_PAIRS:
                    break
            out = OUT / f"{p}.panel.json"
            BASE.write(out, selected)
            payloads[p] = BASE.digest(out)
            stats[p] = dict(available_images=len(pairs), images_inspected=inspected, paired_images=len(selected),
                            competitive_queries=sum(len(q["regions"]) >= 2 for r in selected for q in r["queries"]))
            print(p, stats[p], flush=True)
    BASE.write(OUT / "panel-seal.json", dict(plan=record, sensors=pins, payloads=payloads, panels=stats,
                                            labels_read=False))


def panels():
    seal = BASE.read(OUT / "panel-seal.json")
    assert seal["plan"] == plan() and not seal["labels_read"]
    out = {}
    for p, digest in seal["payloads"].items():
        file = OUT / f"{p}.panel.json"
        assert BASE.digest(file) == digest
        out[p] = BASE.read(file)
    return seal, out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    build(cli.parse_args().workers)
