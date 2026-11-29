"""Train the source-only matched controls with the frozen architecture and budget."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import save_file

from build import CONFIG, HERE, NEW, RUN, TABLE, batches, configure_features, digest, pieces, read, write
from train_models import CyclingRows, calibrate, masked_kl, predict_indices, protocol


def block_target(event, args):
    if event != "open" or not isinstance(args[0], (str,bytes,Path)):
        return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if (path.is_relative_to(RUN) or path.is_relative_to(TABLE)) and any(
            Path(p).stem.endswith("-val") or p == "predictions" for p in path.parts):
        raise PermissionError(f"Target reads blocked during source fit: {path}")


@torch.inference_mode()
def choose(model, data, threshold, *, size=64):
    nodes, edges, valid = data
    if threshold == "argmax":
        return np.concatenate([model(x, edges[i:i+len(x)], valid[i:i+len(x)]).masked_fill(
            ~valid[i:i+len(x)], -torch.inf).argmax(1).cpu().numpy()
            for i,x in pieces(nodes,size)])
    raw=predict_indices(model,*data,batch_size=size)
    if threshold is None:
        return np.zeros(len(nodes),int)
    return np.where(raw[:,1]>threshold,raw[:,0].astype(int),0)


def source_bank(arm):
    rows, parts = [], []
    for info, values in batches("waymo-train"):
        rows.extend(info["rows"][arm])
        parts.append(tuple(values[f"{arm}_{field}"] for field in ("nodes","edges","valid","labels")))
    tensors=tuple(torch.as_tensor(np.concatenate(values),device="cuda")
                  for values in zip(*parts,strict=True))
    fit=np.array([r["role"]=="train" for r in rows])
    cal=np.array([r["role"]=="calibration" and r["mode"]>0 for r in rows])
    assert fit.sum()==14620 and cal.sum()==3032
    assert not {r["recording"] for r,b in zip(rows,fit) if b} & {r["recording"] for r,b in zip(rows,cal) if b}
    return tensors,np.flatnonzero(fit),np.flatnonzero(cal)


def train(arm):
    from extent_core import ExtentRanker

    config=protocol()
    model_dir=RUN/"models"/arm
    model_dir.mkdir(parents=True,exist_ok=True)
    checkpoint,receipt=(model_dir/f for f in ("model.safetensors","seal.json"))
    pins=dict(protocol=digest(CONFIG), source_bank=digest(RUN/"banks/waymo-train/seal.json"),
              official_protocol=digest(HERE.parent/"3eed_table2_extent_20261129/PROTOCOL.json"),
              training_code=digest(Path(__file__)))
    if receipt.is_file():
        seal=read(receipt)
        assert seal["pins"]==pins and seal["checkpoint"]==digest(checkpoint)
        return
    protected=arm=="tree_protected"
    data, fit, cal = source_bank(arm)
    inputs=tuple(x[cal] for x in data[:3])
    truth=data[-1][cal].cpu().numpy()
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("high")
    model=ExtentRanker().cuda()
    assert sum(p.numel() for p in model.parameters())==160705
    optimizer=torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config["epochs"],eta_min=config["cosine_min_learning_rate"])
    samplers=CyclingRows(fit,config["seed"])
    history=[]
    best=None
    for epoch in range(1,config["epochs"]+1):
        model.train()
        losses=[]
        for _ in range(config["steps_per_epoch"]):
            indices=samplers.take(config["batch_size"])
            x,e,valid,y=(v[indices] for v in data)
            optimizer.zero_grad(set_to_none=True)
            loss=masked_kl(model(x,e,valid),y,valid,config["risk"] if protected else 0.,
                           config["utility_temperature"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),config["gradient_clip"])
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        model.eval()
        gain=0.
        if protected:
            raw=predict_indices(model,*inputs)
            threshold,gain=calibrate(raw,truth)
            use=(raw[:,1]>threshold) if threshold is not None else np.zeros(len(raw),bool)
            selection=np.where(use,raw[:,0].astype(int),0)
        else:
            threshold="argmax"
            selection=choose(model,inputs,threshold,size=config["batch_size"])
        selected=truth[np.arange(len(truth)),selection]
        card=dict(epoch=epoch,threshold=threshold,calibration_miou=float(selected.mean()),
                  calibration_acc50=float((selected>.5).mean()),loss=float(torch.stack(losses).mean()))
        history.append(card)
        criterion=(gain,-int((selection!=0).sum())) if protected else (card["calibration_miou"],)
        if best is None or criterion>best[0]:
            best=criterion, card, {k:v.cpu().clone() for k,v in model.state_dict().items()}
        print(arm,card,flush=True)
    _,selected,state=best
    save_file(state,checkpoint)
    write(receipt,dict(pins=pins,selected=selected,history=history,checkpoint=digest(checkpoint),
          steps=config["epochs"]*config["steps_per_epoch"], seed=config["seed"],
          fit_views=len(fit),calibration_views=len(cal),views_used=int(samplers.used.sum())))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arms",choices=NEW,nargs="+")
    args=cli.parse_args()
    sys.addaudithook(block_target)
    configure_features(False)
    for arm in args.arms:
        train(arm)
