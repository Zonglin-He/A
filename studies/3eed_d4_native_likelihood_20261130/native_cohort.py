"""Seal existing candidates and the language-crossed development panels without labels."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for name in ("3eed_d4_language_selection_20261130", "3eed_d4_horizontal_alignment_20261130"):
    sys.path.insert(0, str(HERE.parent / name))
from run_horizontal import base, init_worker
from run_templates import validate_rows

RUN = base.WORK / "runs/3eed-d4-native-likelihood-20261130"
PARENT = base.WORK / "runs/3eed-d4-physical-evidence-20261130"
OLD = base.WORK / "runs/3eed-d4-language-selection-20261130"
REG = HERE.parents[1] / "QWEN_D4_METHOD.json"
N_PAIRS = 32
N_MAIN = 128


def stable(value):
    return sha256(f"native-likelihood-20261130|{value}".encode()).hexdigest()


def project(frame, boxes):
    from cray_simple import geometry as g
    from geometry import extent_corners, sensor_pixels
    from live_2d import visible_rectangle
    from trace_pairs import box_axes

    if not any(box is not None for box in boxes):
        return [None] * len(boxes)
    spec, size, transform = g.camera(frame)
    proposals = []
    for value in boxes:
        if value is None:
            proposals.append(None)
            continue
        box = np.asarray(value)
        polygon = extent_corners(box[:3], box[3:6], box_axes(box[6]))
        pixels = sensor_pixels(g.rigid_xyz(polygon, transform), spec)
        rect = None if pixels is None else visible_rectangle(np.r_[pixels.min(0), pixels.max(0)], size)
        proposals.append(quantize(None if rect is None else rect/np.tile(size,2)*1000))
    return proposals


def quantize(value):
    if value is None:
        return None
    q = np.floor(np.clip(value,0,1000) + .5).astype(int)
    return q.tolist() if (q[:2] < q[2:]).all() else None


def image_iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    both = np.maximum(0, np.minimum(a[2:],b[2:]) - np.maximum(a[:2],b[:2])).prod()
    return float(both/((a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - both))


def common():
    parent = base.read(PARENT / "prediction-seal.json")
    assert parent["labels_read"] is False and parent["plan"] == base.digest(PARENT / "protocol.json")
    assert base.read(PARENT / "protocol.json")["d4_registration"] == base.digest(REG)
    roster, inventory = base.roster()
    prior = base.read(OLD / "candidates.seal.json")
    assert not prior["labels_read"] and prior["plan"] == base.digest(OLD / "plan.json")
    original = base.read(OLD / "plan.json")
    return roster, inventory, parent, original


def prepare_main(job):
    platform, row, wrong, study, beginning = job
    candidates = study["candidates"]
    # Eligibility uses the prior positive reference score and a valid image projection.
    references = [r["reference"] if r["reference_score"] > 0 else None for r in candidates]
    pixels = project(row["frame"],references)
    eligible = [i for i,q in enumerate(pixels) if q is not None]
    rectangle = quantize(beginning)
    fallback = 0
    physical = max(eligible,key=lambda i:candidates[i]["reference_score"],default=fallback)
    image = max(eligible,key=lambda i:image_iou(pixels[i],rectangle),default=fallback) if rectangle else fallback
    # Stable under exactly repeated quantized boxes irrespective of batch layout.
    return dict(uid=row["uid"], platform=platform, image_path=row["frame"]["rgb"], rgb=row["frame"]["rgb_sha"],
                texts=[row["frame"]["text"],wrong], choices=pixels, eligible=eligible,
                physical_ref=physical, image_ref=image, parent_winner=study["selected"],
                prior_roi=rectangle)


def prepare_pair(job):
    p, left, right = job
    a,b = left,right
    assert a["frame"]["rgb_sha"] == b["frame"]["rgb_sha"]
    frames=[x["frame"] for x in (a,b)]
    actual=project(frames[0],[x["reference"] for x in (a,b)])
    cached=[x["native"] for x in (a,b)]
    if None in actual or actual[0] == actual[1]:
        return None
    return dict(platform=p, uids=[a["uid"],b["uid"]], recording=a["recording"],
                rgb=frames[0]["rgb_sha"], image_path=frames[0]["rgb"], texts=[f["text"] for f in frames],
                d4=actual, roi=cached, input_roi_iou=image_iou(*cached))


def choose_pairs(group):
    from itertools import combinations

    images=defaultdict(list)
    for v in group:
        images[v["frame"]["rgb_sha"]].append(v)
    out=[]
    for key, members in sorted(images.items(),key=lambda pair:stable(pair[0])):
        candidates=[]
        for a,b in combinations(sorted(members,key=lambda q:q["uid"]),2):
            if a["frame"]["text"] != b["frame"]["text"] and image_iou(a["native"],b["native"]) <= .5:
                candidates.append((stable(a["uid"]+"|"+b["uid"]),a,b))
        if candidates:
            _,a,b=min(candidates,key=lambda v:v[0])
            out.append((a,b))
    return out


def build(workers):
    sys.addaudithook(base.blind)
    from qwen_cache import input_key
    sys.path.insert(0, str(HERE.parent / "3eed_d4_language_selection_20261130"))
    from read_language import mismatches

    roster, inventory, parent, old = common()
    replies, cache = base.replies(roster)
    assert cache == base.locked()["qwen"] and not any(cache["absent"].values())
    RUN.mkdir(exist_ok=True, parents=True)
    payloads={}
    counts={}
    with ProcessPoolExecutor(workers,initializer=init_worker) as pool:
        for p, full in roster.items():
            source=PARENT/f"{p}.prediction.json"
            assert parent["payloads"][p] == base.digest(source)
            raw=base.read(source)
            validate_rows(raw, full)
            pred={r["uid"]:r for r in raw}
            by_uid={r["uid"]:r for r in full}
            main=[by_uid[k] for k in old["queries"][p]]
            assert len(main)==N_MAIN
            wrong=mismatches(main)
            begin={r["uid"]: None if r["missing"] else replies[input_key(r["frame"])]["2d"]["value"]
                   for r in full}
            primary=list(pool.map(prepare_main,
                ((p,r,wrong[r["uid"]],pred[r["uid"]],begin[r["uid"]]) for r in main),chunksize=12))
            pairs=choose_pairs([dict(r,native=quantize(begin[r["uid"]]),reference=pred[r["uid"]]["candidates"][0]["reference"])
                         for r in full if begin[r["uid"]] is not None and pred[r["uid"]]["candidates"]])
            tests=[]
            # Extra alternatives only backfill invalid or identical raster projections.
            for result in pool.map(prepare_pair,((p,a,b) for a,b in pairs[:N_PAIRS*2]),chunksize=4):
                if result is not None:
                    tests.append(result)
                if len(tests)==N_PAIRS:
                    break
            assert len(tests)==N_PAIRS
            work=dict(main=primary,pairs=tests)
            dst=RUN/f"{p}.candidates.json"
            base.write(dst,work)
            payloads[p]=base.digest(dst)
            counts[p]=dict(main=len(primary), pairs=len(tests), candidate_pair_frames=len(pairs),
                           main_active=sum(len(r["eligible"])>0 for r in primary))
            print(p,counts[p],flush=True)
    plan=dict(labels_read=False,d4=base.digest(REG),parent=base.digest(PARENT/"prediction-seal.json"),
              previous_panel=base.digest(OLD/"plan.json"),cache_plan=cache["plan"],
              code={n:base.digest(HERE/n) for n in ("native_cohort.py","likelihood.py","score_likelihood.py")},
              candidate_gate="positive frozen preprojection physical score and valid quantized 2D rectangle",
              pair_rule="same image, distinct text, native ROI IoU at most .5, stable hashed query pair per image",
              normalization="mean over every response token; numeric-token subset as diagnostic",
              panel=counts,payloads=payloads)
    base.write(RUN/"candidates.seal.json",plan)


def read_panel():
    seal=base.read(RUN/"candidates.seal.json")
    assert seal["labels_read"] is False and seal["d4"]==base.digest(REG)
    assert seal["parent"] == base.digest(PARENT/"prediction-seal.json")
    assert seal["previous_panel"]==base.digest(OLD/"plan.json")
    assert all(base.digest(HERE/f)==h for f,h in seal["code"].items())
    blocks={}
    for p,h in seal["payloads"].items():
        dst=RUN/f"{p}.candidates.json"
        assert base.digest(dst)==h
        blocks[p]=base.read(dst)
    return seal,blocks


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=8)
    build(ap.parse_args().workers)
