"""Fit budget-matched single-source and balanced Union tree-direct Verifiers."""
import argparse
import os
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from source import ABLATION, HERE, LOCK, MODE, PLATFORMS, RUN, SETTINGS, TABLE, bank_dir
from source import configure_features, digest, locked, read, source_batches, write
from train import choose
from train_models import CyclingRows, masked_kl, protocol


def install_source_guard(*roots):
    def audit(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes,Path)):
            return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if any(p.is_relative_to(root) for root in roots) and any(
                Path(k).stem.endswith("-val") or k=="predictions" for k in p.parts):
            raise PermissionError(f"Target input unavailable to source fit: {p}")
    sys.addaudithook(audit)


def load_arrays(shards, platform):
    records, arrays=[],[]
    for rows,values in shards:
        records.extend(rows)
        arrays.append(values)
    data=tuple(torch.as_tensor(np.concatenate(v),device="cuda") for v in zip(*arrays,strict=True))
    fit=np.array([r["role"]=="train" for r in records])
    raw=np.array([r["role"]=="calibration" for r in records])
    cal=raw&np.array([r["mode"]>0 for r in records])
    fit_recordings={r["recording"] for r,m in zip(records,fit,strict=True) if m}
    cal_recordings={r["recording"] for r,m in zip(records,cal,strict=True) if m}
    roles=read(TABLE/"inventory.json")["platforms"][platform]["train"]["roles"]
    assert not fit_recordings & cal_recordings and fit.sum()==5*roles["train"]
    assert raw.sum()==5*roles["calibration"] and cal.sum()==4*roles["calibration"]
    stats=dict(fit_views=int(fit.sum()), calibration_views=int(cal.sum()), fit_recordings=len(fit_recordings),
               calibration_recordings=len(cal_recordings),source_views=len(records))
    return data,np.flatnonzero(fit),np.flatnonzero(cal),stats


def frozen_loss(scores, truth, valid, temperature):
    return masked_kl(scores,truth,valid,0.,temperature)


def fit(directory,data,pins,loss_fn=frozen_loss):
    from extent_core import ExtentRanker

    cfg=protocol()
    directory.mkdir(parents=True,exist_ok=True)
    path,receipt=(directory/n for n in ("model.safetensors","seal.json"))
    if receipt.is_file():
        prior=read(receipt)
        assert prior["pins"]==pins and prior["checkpoint"]==digest(path)
        return
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    model=ExtentRanker().cuda()
    assert sum(p.numel() for p in model.parameters())==160705
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg["epochs"],eta_min=cfg["cosine_min_learning_rate"])
    samplers={k:CyclingRows(indices,cfg["seed"]+PLATFORMS.index(k)) for k,(_,indices,_,_) in data.items()}
    views=cfg["batch_size"]//len(data)
    assert views*len(data)==cfg["batch_size"]
    calibration=tuple(torch.cat([v[i][cal] for v,_,cal,_ in data.values()]) for i in range(4))
    y_true=calibration[3].cpu().numpy()
    best,history=None,[]
    started=perf_counter()
    for epoch in range(1,cfg["epochs"]+1):
        model.train()
        losses=[]
        for _ in range(cfg["steps_per_epoch"]):
            parts=[(data[k][0],s.take(views)) for k,s in samplers.items()]
            nodes,edges,valid,truth=(torch.cat([v[i][j] for v,j in parts]) for i in range(4))
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(nodes,edges,valid),truth,valid,cfg["utility_temperature"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"])
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        model.eval()
        ids=choose(model,calibration[:3],"argmax",size=cfg["batch_size"])
        values=y_true[np.arange(len(y_true)),ids]
        card=dict(epoch=epoch,threshold="argmax",calibration_miou=float(values.mean()),
                  calibration_acc50=float((values>.5).mean()),loss=float(torch.stack(losses).mean()))
        history.append(card)
        if best is None or card["calibration_miou"]>best[0]["calibration_miou"]:
            best=card,{k:v.cpu().clone() for k,v in model.state_dict().items()}
        print(directory.name,card,flush=True)
    selected,state=best
    save_file(state,path)
    steps=cfg["epochs"]*cfg["steps_per_epoch"]
    write(receipt,dict(pins=pins,checkpoint=digest(path),selected=selected,history=history,
          steps=steps,source_statistics={k:v[3] for k,v in data.items()},
          presentations={k:steps*views for k in data},used_views={k:int(s.used.sum()) for k,s in samplers.items()},
          seconds=perf_counter()-started,reused=False))


def restore_vehicle():
    binding=locked()
    old=ABLATION/"models"/MODE
    r=read(old/"seal.json")
    assert digest(old/"seal.json")==binding["vehicle_model_receipt"]
    assert r["steps"]==1536 and r["selected"]["threshold"]=="argmax"
    assert r["selected"]==max(r["history"],key=lambda c:c["calibration_miou"])
    target=RUN/"models"/"waymo"
    target.mkdir(parents=True,exist_ok=True)
    f=target/"model.safetensors"
    temp=f.with_suffix(".tmp")
    copyfile(old/"model.safetensors",temp)
    assert digest(temp)==r["checkpoint"]==binding["vehicle_checkpoint"]
    temp.replace(f)
    write(target/"seal.json",dict(r,presentations={"waymo":147456},reused=True,
          frozen_lock=digest(LOCK),source_receipt=binding["vehicle_model_receipt"]))
    print("Vehicle checkpoint restored",r["checkpoint"],flush=True)


def run(names):
    lock=locked()
    settings={k:PLATFORMS if k=="union" else (k,) for k in SETTINGS[1:]}
    for name in names:
        if name=="waymo":
            restore_vehicle()
            continue
        platforms=settings[name]
        pins=dict(freeze=digest(LOCK),training=digest(Path(__file__)),source={
            p:(lock["vehicle_train_bank"] if p=="waymo" else digest(bank_dir(p)/"seal.json")) for p in platforms})
        data={p:load_arrays(source_batches(p),p) for p in platforms}
        fit(RUN/"models"/name,data,pins)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("settings",nargs="+",choices=SETTINGS)
    opt=cli.parse_args()
    install_source_guard(RUN,TABLE,ABLATION)
    configure_features(False)
    run(opt.settings)
