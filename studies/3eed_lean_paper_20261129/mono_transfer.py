"""Replay frozen 3EED Union Lean on the already exposed KITTI-paired Mono3DRefer panel."""
from pathlib import Path
import sys

import numpy as np

from verifier_trials import RUN, base, digest, read, write

OLD=RUN.parent/"2d-pose-finalization-20261128"


def predict():
    from paper_entry import predict as infer

    base.configure_features(False)
    sys.addaudithook(base.blind)
    f,ckpt=base.learned_checkpoints(base.lock())["equivalent_attention"]["union"]
    source=read(OLD/"mono-input-seal.json")
    manifest=OLD/"mono-inputs.json"
    archived=OLD/"mono-raw-predictions-private.json"
    assert source["manifest"]==digest(manifest) and not source["target_labels_read"]
    assert read(OLD/"mono-prediction-seal.json")["payload"]==digest(archived)
    frames={r["uid"]:r for r in read(manifest)}
    answers=read(archived)["predictions"]
    assert frames.keys()=={r["uid"] for r in answers}
    rows=[dict(uid=r["uid"],ours=infer(frames[r["uid"]],r["replies"],str(f))["box"],native=r["outputs"]["native"]) for r in answers]
    path=RUN/"mono-lean-private.json"
    write(path,rows)
    write(RUN/"mono-lean-seal.json",dict(payload=digest(path), checkpoint=ckpt, manifest=digest(manifest),replies=digest(archived),
                                       labels_read=False,preexisting_panel_exposure=True))


def score():
    from score_table import summary
    from metrics import box_geometry,oriented_iou
    base.configure_features(False)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"3eed_2d_pose_finalization_20261128"))
    from run_mono import labels_for_panel

    f=RUN/"mono-lean-private.json"
    seal=read(RUN/"mono-lean-seal.json")
    assert seal["payload"]==digest(f) and not seal["labels_read"]
    source=read(OLD/"mono-input-seal.json")
    gt,archive=labels_for_panel(source)
    rows=read(f)
    assert gt.keys()=={r["uid"] for r in rows}
    scores={k:np.zeros(len(rows)) for k in ("native","ours")}
    for i,r in enumerate(rows):
        target=box_geometry(gt[r["uid"]]["box"])
        for k in scores:
            if r[k] is not None:
                scores[k][i]=oriented_iou(target,box_geometry(r[k]))
    write(RUN/"mono_transfer.json",dict(n=len(rows),recordings=len({v["recording"] for v in gt.values()}), scores={k:summary(v) for k,v in scores.items()},
        seal=seal,kitti_label_archive=archive,protocol="Mono3DRefer Test with extra matched KITTI Velodyne, one cached query/image, oriented IoU, historical exposure"))


if __name__=="__main__":
    {"predict":predict,"score":score}[sys.argv[1]]()
