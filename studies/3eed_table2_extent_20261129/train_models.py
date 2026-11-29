"""Train four budget-matched ExtentAttention1 Verifiers using official Train only."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from common import HERE, PLATFORMS, REPO, RUN, SOURCES, digest, pieces, read, write
from features import bank, configure_features

PROTOCOL = HERE/"PROTOCOL.json"


def source_guard():
    def audit(event,args):
        if event != "open" or not isinstance(args[0],(str,bytes,Path)):
            return
        path=Path(os.path.abspath(os.fsdecode(args[0])))
        if path.is_relative_to(RUN):
            if any(Path(component).stem.endswith("-val") or component.startswith("predictions") for component in path.parts):
                raise PermissionError(f"Target data blocked in source fit: {path}")
    sys.addaudithook(audit)


class CyclingRows:
    """Exhaust each deterministic shuffled cycle before resampling."""
    def __init__(self, indices, seed):
        self.indices = indices
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, int)
        self.cursor = 0
        self.used = np.zeros(indices.max()+1, bool)

    def take(self, size):
        batches = []
        while size:
            if self.cursor == len(self.order):
                self.order = self.rng.permutation(self.indices)
                self.cursor = 0
            end = min(len(self.order), self.cursor+size)
            batches.append(self.order[self.cursor:end])
            size -= end-self.cursor
            self.cursor = end
        selection = np.concatenate(batches)
        self.used[selection] = True
        return selection


def protocol():
    config = read(PROTOCOL)
    assert config["extent_registration_sha256"] == digest(REPO/"QWEN_PAPER_METHOD.json")
    assert read(REPO/"QWEN_PAPER_METHOD.json")["method"] == "extent_attention1"
    return config


def load_platform(platform):
    name = f"{platform}-train"
    devices = []
    records = []
    for rows, array in bank(name):
        records.extend(rows)
        devices.append(tuple(array[k] for k in ("nodes","edges","valid","labels")))
    arrays = tuple(torch.as_tensor(np.concatenate(v),device="cuda")
                   for v in zip(*devices,strict=True))
    fit = np.array([r["role"]=="train" for r in records])
    cal = np.array([r["role"]=="calibration" and r["mode"]>0 for r in records])
    clean = np.array([r["role"]=="calibration" and r["mode"]==0 for r in records])
    train_records = {r["recording"] for r,m in zip(records,fit,strict=True) if m}
    calib_records = {r["recording"] for r,m in zip(records,cal,strict=True) if m}
    assert not train_records & calib_records and fit.any() and cal.any()
    counts = dict(source_views=len(records), train_views=int(fit.sum()), calibration_degraded_views=int(cal.sum()),
                  calibration_clean_views=int(clean.sum()), train_recordings=len(train_records),
                  calibration_recordings=len(calib_records))
    return arrays, np.flatnonzero(fit), np.flatnonzero(cal), counts


def masked_kl(logits, truth, valid, risk, temperature):
    anchor = truth[:,:1]
    utility = truth-risk*((anchor>.50)&(truth<=.50))
    target = (utility/temperature).masked_fill(~valid,-1.e4).softmax(1)
    return F.kl_div(logits.masked_fill(~valid,-1.e4).log_softmax(1), target, reduction="batchmean")


@torch.inference_mode()
def predict_indices(model, nodes, edges, valid, batch_size=96):
    out = []
    for i,block in pieces(nodes,batch_size):
        end=i+len(block)
        scores=model(block,edges[i:end],valid[i:end])
        s, j=(scores[:,1:]-scores[:,:1]).masked_fill(~valid[i:end,1:],-torch.inf).max(1)
        out.append(torch.stack((j+1,s),dim=1).cpu().numpy())
    return np.concatenate(out)


def calibrate(raw, truth):
    candidates = raw[:,0].astype(int)
    before = truth[:,0]
    after = truth[np.arange(len(truth)), candidates]
    scores = raw[:,1]
    accepted = np.flatnonzero(np.isfinite(scores)&(scores>0.))
    ids = accepted[np.argsort(-scores[accepted],kind="stable")]
    if not len(ids):
        return None,0.
    harms = ((before[ids]>.5)&(after[ids]<=.5)).cumsum()
    gain = (after[ids]-before[ids]).astype(float).cumsum()
    ends = np.r_[np.flatnonzero(np.diff(scores[ids])!=0),len(ids)-1]
    safe = ends[(harms[ends]<=.01*len(truth))&(gain[ends]>0.)]
    if not len(safe):
        return None,0.
    end = safe[np.argmax(gain[safe])]
    return float(scores[ids[end+1]]) if end+1<len(ids) else 0., float(gain[end]/len(truth))


def training_plan(source):
    return PLATFORMS if source=="union" else (source,)


def train(source):
    from extent_core import ExtentRanker

    config = protocol()
    base = RUN/"models"/source
    base.mkdir(parents=True, exist_ok=True)
    p = base/"model.safetensors"
    receipt_path = base/"seal.json"
    banks = {k:digest(RUN/"banks"/f"{k}-train"/"seal.json") for k in training_plan(source)}
    pins = dict(protocol=digest(PROTOCOL), code=digest(Path(__file__)), banks=banks)
    if receipt_path.is_file():
        lock = read(receipt_path)
        assert lock["pins"]==pins and lock["checkpoint"]==digest(p)
        return
    data = {platform:load_platform(platform) for platform in banks}
    validation = tuple(torch.cat([arrays[k][vals] for arrays,_,vals,_ in data.values()]) for k in range(4))
    truth = validation[-1].cpu().numpy()
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("high")
    model = ExtentRanker().cuda()
    assert sum(v.numel() for v in model.parameters())==160705
    opt = torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,config["epochs"],eta_min=config["cosine_min_learning_rate"])
    samplers = {k:CyclingRows(fit, config["seed"]+PLATFORMS.index(k)) for k,(_,fit,_,_) in data.items()}
    per_platform = config["batch_size"]//len(samplers)
    assert per_platform*len(samplers)==config["batch_size"]
    winner, history = None, []
    started = perf_counter()
    for epoch in range(1,config["epochs"]+1):
        model.train()
        losses = []
        for _ in range(config["steps_per_epoch"]):
            batches = [(data[k][0], s.take(per_platform)) for k,s in samplers.items()]
            x,e,m,y = (torch.cat([d[k][i] for d,i in batches]) for k in range(4))
            opt.zero_grad(set_to_none=True)
            loss = masked_kl(model(x,e,m),y,m,config["risk"],config["utility_temperature"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),config["gradient_clip"])
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        model.eval()
        raw = predict_indices(model,*validation[:3])
        threshold, gain = calibrate(raw,truth)
        use = raw[:,1]>threshold if threshold is not None else np.zeros(len(raw),bool)
        ids = np.where(use, raw[:,0].astype(int),0)
        values = truth[np.arange(len(truth)),ids]
        card = dict(epoch=epoch, threshold=threshold, gain=gain, replacements=int(use.sum()),
                    calibration_miou=float(values.mean()), calibration_acc50=float((values>.50).mean()),
                    loss=float(torch.stack(losses).mean()))
        history.append(card)
        criterion = gain,-int(use.sum())
        if winner is None or criterion>winner[0]:
            winner = criterion,card,{k:v.cpu().clone() for k,v in model.state_dict().items()}
        print("Verifier source",source,card,flush=True)
    _, selected, parameters = winner
    save_file(parameters,p)
    write(receipt_path,dict(source=source,pins=pins,checkpoint=digest(p),selected=selected,
          source_statistics={k:d[-1] for k,d in data.items()},
          used_query_views={k:int(s.used.sum()) for k,s in samplers.items()},
          presentations={k:per_platform*config["steps_per_epoch"]*config["epochs"] for k in samplers},
          history=history, steps=config["steps_per_epoch"]*config["epochs"],
          seconds=perf_counter()-started))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("sources", nargs="+", choices=SOURCES)
    args=cli.parse_args()
    source_guard()
    configure_features(True)
    for source in args.sources:
        train(source)
