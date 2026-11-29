"""Source-only matched verifier controls over the frozen Lean candidate banks."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "3eed_lean_core_ablation_20261129"))
import core_run as base

RUN = base.TABLE.parent / "3eed-lean-paper-20261129"
SEED = 20261128
PLATFORMS = base.PLATFORMS
read, write, digest = base.read, base.write, base.digest


@dataclass(frozen=True)
class Trial:
    arm: str = "equivalent"
    architecture: str = "relation"
    source: tuple = PLATFORMS
    seed: int = SEED
    features: str = "all"
    loss: str = "soft"
    fraction: float = 1.
    layers: int = 1
    width: int = 128
    heads: int = 4
    target: tuple = PLATFORMS


CORE = {"full": Trial(), "scale": Trial(arm="ordinary"),
        "mlp": Trial(architecture="mlp"), "scale_mlp": Trial(arm="ordinary", architecture="mlp"),
        "self_attention": Trial(architecture="self")}
P0 = {**CORE,
      **{f"lopo_{p}": Trial(source=tuple(s for s in PLATFORMS if s != p), target=(p,)) for p in PLATFORMS},
      **{f"{name}_seed{idx}": Trial(**{**vars(t), "seed": SEED+idx}) for idx in (1,2)
         for name,t in CORE.items() if name != "self_attention"}}
P1 = {**{f"no_{group}": Trial(features=group) for group in ("point", "ray", "image", "prior", "edge")},
      **{f"loss_{name}": Trial(loss=name) for name in ("hard", "regression", "pairwise")},
      **{f"fraction_{round(f*100):02d}": Trial(fraction=f) for f in (.01,.05,.10,.25,.50)}}
P2 = {**{f"layers_{v}": Trial(layers=v) for v in (2,3)},
      **{f"width_{v}": Trial(width=v) for v in (32,64)},
      **{f"heads_{v}": Trial(heads=v) for v in (1,2)}}
PHASES = dict(p0=P0,p1=P1,p2=P2)
MASK = dict(point=(0,4), ray=(4,7), image=(7,10), prior=(10,14))
ARCHIVE = dict(full="equivalent_attention", scale="ordinary_attention", mlp="equivalent_mlp")


class ZeroProjection(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, tensor):
        return tensor.new_zeros((*tensor.shape[:-1], self.size))


def network(t):
    import extent_core
    import verifier

    if t.architecture == "mlp":
        return base.IndependentRanker()
    if t.architecture == "relation" and (t.width,t.heads,t.layers)==(128,4,1) and t.features=="all":
        return extent_core.ExtentRanker()
    # Width and head ablations use the same residual/FF/readout recipe as the frozen architecture.
    with patch.multiple(verifier, WIDTH=t.width, HEADS=t.heads, DEPTH=t.layers):
        net = verifier.RelativeVerifier()
    net.embedding[0] = nn.LayerNorm(14)
    net.embedding[1] = nn.Linear(14,t.width)
    del net.gate
    for block in net.layers:
        if t.architecture == "self":
            block.edge_bias = ZeroProjection(t.heads)
            block.edge_value = ZeroProjection(t.width)
        else:
            block.edge_bias = nn.Linear(8,t.heads)
            block.edge_value = nn.Linear(8,t.width)

    class Ranker(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = net.embedding
            self.layers = net.layers
            self.final = net.final
            self.rank = net.rank

        def forward(self, nodes, edges, valid):
            if t.features in MASK:
                a,b = MASK[t.features]
                nodes = nodes.clone()
                nodes[..., a:b] = 0.
            if t.features == "edge":
                edges = torch.zeros_like(edges)
            x = self.embedding(nodes)
            with patch.multiple(verifier, WIDTH=t.width, HEADS=t.heads):
                for layer in self.layers:
                    x = layer(x,edges,valid)
            return self.rank(self.final(x)).squeeze(-1)

    return Ranker()


def source_arrays(p,arm):
    from fit import load_arrays

    path, batches = base.bank_source(p,arm,base.lock())
    records = []

    def stream():
        for m, arrays in batches:
            records.extend(m)
            yield m, arrays

    return load_arrays(stream(),p), records, digest(path)


def labels_loss(name,s,y,m):
    from run import soft_ce

    if name=="soft":
        return soft_ce(s,y,m,.025)
    if name=="hard":
        return F.cross_entropy(s.masked_fill(~m,-1.e4), y.masked_fill(~m,-1.).argmax(-1))
    if name=="regression":
        return ((s.sigmoid()-y).square()*m).sum()/m.sum()
    pairs = (y[:,:,None]>y[:,None,:]) & m[:,:,None] & m[:,None,:]
    return (F.softplus(s[:,None,:]-s[:,:,None])*pairs).sum()/pairs.sum().clamp(min=1)


def subset(indices, records, fraction):
    if fraction==1.:
        return indices
    import hashlib

    recs = sorted({records[i]["recording"] for i in indices}, key=lambda s: hashlib.sha256(("data-efficiency|"+s).encode()).digest())
    keep = set(recs[:int(np.ceil(fraction*len(recs)))])
    return np.array([i for i in indices if records[i]["recording"] in keep])


def fit_one(name,t,cache):
    from train_models import CyclingRows
    from train_lean import archived_protocol
    from run import choose

    selected = {p:cache[p,t.arm] for p in t.source}
    pins = dict(spec=vars(t), code=digest(Path(__file__)), banks={p:v[2] for p,v in selected.items()})
    # Match the JSON representation used by resumed jobs.
    pins["spec"] = {**pins["spec"], "source":list(t.source), "target":list(t.target)}
    home = RUN/"models"/name
    path, seal = home/"model.safetensors", home/"seal.json"
    if seal.exists():
        r=read(seal)
        assert r["pins"]==pins and r["checkpoint"]==digest(path)
        return
    home.mkdir(parents=True,exist_ok=True)
    cfg=archived_protocol()
    torch.manual_seed(t.seed)
    net=network(t).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg["epochs"],eta_min=cfg["cosine_min_learning_rate"])
    use={p:subset(v[0][1],v[1],t.fraction) for p,v in selected.items()}
    samplers={p:CyclingRows(i,t.seed+PLATFORMS.index(p)) for p,i in use.items()}
    views=cfg["batch_size"]//len(selected)
    cal=tuple(torch.cat([v[0][0][i][v[0][2]] for v in selected.values()]) for i in range(4))
    target=cal[3].cpu().numpy()
    best,history=None,[]
    start=perf_counter()
    for epoch in range(cfg["epochs"]):
        net.train()
        for _ in range(cfg["steps_per_epoch"]):
            batches=[(selected[p][0][0], sampler.take(views)) for p,sampler in samplers.items()]
            x,e,m,y=(torch.cat([bank[k][ids] for bank,ids in batches]) for k in range(4))
            optimizer.zero_grad(set_to_none=True)
            loss=labels_loss(t.loss,net(x,e,m),y,m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["gradient_clip"])
            optimizer.step()
        scheduler.step()
        net.eval()
        idx=choose(net,cal[:3],"argmax",size=cfg["batch_size"])
        miou=float(target[np.arange(len(idx)),idx].mean())
        history.append(miou)
        if best is None or miou>best[0]:
            best=miou,epoch+1,{k:v.cpu().clone() for k,v in net.state_dict().items()}
    save_file(best[2],path)
    write(seal,dict(pins=pins,checkpoint=digest(path),trainable=sum(p.numel() for p in net.parameters()),
                   steps=cfg["epochs"]*cfg["steps_per_epoch"],presentations={p:cfg["epochs"]*cfg["steps_per_epoch"]*views for p in selected},
                   fit_views={p:len(v) for p,v in use.items()},fit_recordings={p:len({selected[p][1][i]["recording"] for i in v}) for p,v in use.items()},
                   source_calibration_history=history,epoch=best[1],seconds=perf_counter()-start))
    print("Verifier sealed",name,best[:2],flush=True)


def train(trials):
    from run import soft_ce

    base.setup()
    base.configure_features(False)
    from fit import install_source_guard

    install_source_guard(RUN,base.TABLE,base.RUN,base.prev.RUN)
    torch.set_float32_matmul_precision("high")
    cache={}
    for name,t in trials.items():
        if name in ARCHIVE:
            continue
        for p in t.source:
            if (p,t.arm) not in cache:
                cache[p,t.arm]=source_arrays(p,t.arm)
        fit_one(name,t,cache)


def model_paths(trials):
    original=base.learned_checkpoints(base.lock())
    result={}
    for name in trials:
        if name in ARCHIVE:
            result[name]=original[ARCHIVE[name]]["union"]
        else:
            home=RUN/"models"/name
            stamp=home/"seal.json"
            path=home/"model.safetensors"
            r=read(stamp)
            assert r["checkpoint"]==digest(path) and r["pins"]["code"]==digest(Path(__file__))
            result[name]=(path,digest(stamp))
    return result


def predict(phase,trials):
    from run import soft_ce

    base.setup()
    base.configure_features(False)
    files=model_paths(trials)
    sys.addaudithook(base.blind)
    torch.set_float32_matmul_precision("high")
    nets={name:network(t).cuda().eval() for name,t in trials.items()}
    for name,net in nets.items():
        net.load_state_dict(load_file(files[name][0]))
    out=RUN/phase
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for p in PLATFORMS:
            active={name:t for name,t in trials.items() if p in t.target}
            rows=[]
            old=base.RUN/"predictions"/f"{p}.json"
            past=read(old)
            archived=read(old.with_suffix(".seal.json"))
            assert digest(old)==archived["payload"] and not archived["labels_read"]
            for meta, data in base.archive.batches(f"{p}-val"):
                vectors={arm:tuple(torch.as_tensor(data[f"{arm}_{k}"],device="cuda") for k in ("nodes","edges","valid"))
                         for arm in {t.arm for t in active.values()}}
                scores={name:nets[name](*vectors[t.arm]).masked_fill(~vectors[t.arm][2],-torch.inf).cpu().numpy()
                        for name,t in active.items()}
                for i,uid in enumerate(meta["uids"]):
                    before=past[len(rows)]
                    boxes={a:meta["arms"][a][i]["boxes"] for a in vectors}
                    assert before["uid"]==uid and all(before["pool"][a]==v for a,v in boxes.items())
                    vals={name:x[i,:len(boxes[active[name].arm])].tolist() for name,x in scores.items()}
                    for name in ARCHIVE.keys() & vals.keys():
                        assert np.argmax(vals[name])==before["selected"][ARCHIVE[name]]["union"]
                    rows.append(dict(uid=uid,scores=vals))
            f=out/f"{p}.json"
            assert len(rows)==archived["n"]
            write(f,rows)
            write(f.with_suffix(".seal.json"),dict(n=len(rows),payload=digest(f),old=digest(old),labels_read=False,
                  model={n:files[n][1] for n in active}))
            print("Predictions sealed",phase,p,len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("train","predict"))
    cli.add_argument("phase",choices=PHASES)
    args=cli.parse_args()
    if args.action=="train":
        train(PHASES[args.phase])
    else:
        predict(args.phase,PHASES[args.phase])
