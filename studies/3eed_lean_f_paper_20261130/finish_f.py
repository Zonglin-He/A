"""Run the frozen fitter with its expected parameter count set for Self-Attention."""
import argparse
import inspect
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch

import f_paper_ablation as experiment
import fallback_study as parent

trainer = parent.trainer
frozen_loss = trainer.frozen_loss
CyclingRows, choose = trainer.CyclingRows, trainer.choose
read, write, digest = trainer.read, trainer.write, trainer.digest
PLATFORMS = trainer.PLATFORMS


def protocol():
    return trainer.protocol()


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
    assert sum(p.numel() for p in model.parameters())==159517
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



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("fit","predict","score"))
    args = cli.parse_args()
    experiment.prior, experiment.harness, experiment.trainer = parent, parent.harness, trainer
    assert inspect.getsource(fit).replace("==159517", "==160705").rstrip() == inspect.getsource(trainer.fit).rstrip()
    if args.phase == "fit":
        original = trainer.fit

        def match_capacity(directory,data,pins,loss_fn):
            implementation = fit if pins["model"] == "equivalent_self" else original
            return implementation(directory,data,pins,loss_fn)

        with patch.object(trainer,"fit",match_capacity):
            experiment.fit()
        source = Path(trainer.__file__)
        stamps = experiment.check_models(read(experiment.RUN/"lock.json"))["equivalent_self"]
        write(experiment.RUN/"standard-fit.json",dict(code=digest(Path(__file__)),frozen=digest(source),
              parameters=159517, checkpoint_seals=stamps))
    elif args.phase == "predict":
        standard=read(experiment.RUN/"standard-fit.json")
        assert standard["code"]==digest(Path(__file__)) and standard["frozen"]==digest(Path(trainer.__file__))
        assert standard["checkpoint_seals"]==experiment.check_models(experiment.locked())["equivalent_self"]
        experiment.predict()
    else:
        experiment.score()


if __name__ == "__main__":
    main()
