"""Build selected geometry and calibrate the Verifier distribution temperature."""
import argparse
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from param_calibration import (BASE_TAU, DEFAULT, GRID, HERE, ORIGINAL, PLATFORMS, RUN, SETTINGS,
                         TABLE, TAUS, configure_features, decision, digest, lock, pool, read, width, write)
from metrics import init_evaluator, ious
from score_table import avg, summary

import locked_width as driver

archive=width.parent.archive


def freeze():
    lock()
    chosen=decision()["choices"]
    refs=dict(parameters=digest(RUN/"lock.json"),geometry=digest(RUN/"geometry-choice.json"),
              driver=digest(Path(__file__)))
    path=RUN/"training-lock.json"
    if path.exists():
        assert read(path)==refs
    else:
        write(path,refs)
    return chosen,refs


def setup():
    archive.RUN=RUN
    archive.lock=lambda:{**lock(),**read(RUN/"training-lock.json")}
    archive.initialize=width.parent.initialize_bank
    archive.source_worker=driver.source_worker
    archive.val_worker=driver.val_worker
    driver.scaled=pool


def materialize(which, workers):
    choices,_=freeze()
    setup()
    for p in PLATFORMS:
        keys={choices[p],choices["union"]} if which=="train" else set(choices.values())
        archive.ARMS=tuple(k for k in GRID if k!=DEFAULT and k in keys)
        if archive.ARMS:
            print("Materialize",p,which,archive.ARMS,flush=True)
            archive.build((f"{p}-{which}",),workers)


def platforms(setting):
    return PLATFORMS if setting=="union" else (setting,)


def selected_bank(platform,key):
    return (ORIGINAL,"w08") if key==DEFAULT else (RUN,key)


def stream(platform,key):
    root,arm=selected_bank(platform,key)
    with patch.object(archive,"RUN",root):
        yield from driver.arrays(platform,arm)


def load_training(p,key):
    from fit import load_arrays

    meta=[]
    def shards():
        for rows,arrays in stream(p,key):
            meta.extend(rows)
            yield rows,arrays
    data=load_arrays(shards(),p)
    clean=np.flatnonzero([r["mode"]==0 and r["role"]=="calibration" for r in meta])
    return data,tuple(x[clean] for x in data[0][:3]),[meta[i]["uid"] for i in clean]


def checkpoint_dir(setting,key,tau):
    if key==DEFAULT and tau==BASE_TAU:
        return ORIGINAL/"models"/setting
    return RUN/"models"/setting/tau


def checkpoint(setting,key,tau,refs):
    home=checkpoint_dir(setting,key,tau)
    file=home/"model.safetensors"
    stamp=home/"seal.json"
    card=read(stamp)
    assert card["steps"]==1536 and card["checkpoint"]==digest(file)
    assert card["selected"]["threshold"]=="argmax"
    assert card["presentations"]==(dict.fromkeys(PLATFORMS,49152) if setting=="union" else {setting:147456})
    if home.is_relative_to(ORIGINAL):
        assert digest(stamp)==read(ORIGINAL/"release-seal.json")["checkpoints"][setting]
    else:
        assert card["pins"]["geometry"]==refs["geometry"] and card["pins"]["key"]==key and card["pins"]["tau"]==TAUS[tau]
    return file,digest(stamp)


def source_quality(platform,key,uids,evaluator,inventory):
    f=RUN/f"{platform}-geometry.json"
    s=f.with_suffix(".seal.json")
    proof=read(s)
    assert proof["payload"]==digest(f) and not proof["labels_read"]
    assert digest(s)==decision()["source_seals"][platform]
    rows=read(f)
    assert [r["uid"] for r in rows]==uids
    labels=TABLE/"labels-offline"/f"{platform}-train.json"
    assert digest(labels)==inventory["labels"][f"{platform}-train"]
    truth={x["uid"]:x["box"] for x in read(labels)}
    scores=[]
    for row in rows:
        boxes=row["pools"][key][0]
        card=ious(truth[row["uid"]],dict(enumerate(boxes)),platform,row["suffix"],evaluator)["official"]
        padded=np.zeros(18)
        padded[:len(boxes)]=list(card.values())
        scores.append(padded)
    return np.stack(scores)


def train_and_select():
    geometry,refs=freeze()
    setup()
    from run import soft_ce
    configure_features(False)
    from extent_core import ExtentRanker
    from fit import choose, fit, install_source_guard
    from train_lean import archived_protocol
    import fit as trainer

    install_source_guard(RUN,TABLE)
    inventory=read(TABLE/"inventory.json")
    evaluator=init_evaluator()
    loaded,quality,votes,receipts={}, {}, {}, {}
    for setting,key in geometry.items():
        use=platforms(setting)
        votes[setting],receipts[setting]={},{}
        for p in use:
            if (p,key) not in loaded:
                loaded[p,key]=load_training(p,key)
                _,_,uids=loaded[p,key]
                quality[p,key]=source_quality(p,key,uids,evaluator,inventory)
        for tau,value in TAUS.items():
            root=checkpoint_dir(setting,key,tau)
            if not root.is_relative_to(ORIGINAL):
                source={p:digest(selected_bank(p,key)[0]/"banks"/f"{p}-train"/"seal.json") for p in use}
                pins=dict(**refs,source=source,tau=value,key=key)
                with patch.object(trainer,"protocol",lambda:dict(archived_protocol(),utility_temperature=value)):
                    fit(root,{p:loaded[p,key][0] for p in use},pins,soft_ce)
            ckpt,receipt=checkpoint(setting,key,tau,refs)
            model=ExtentRanker().eval().cuda()
            model.load_state_dict(load_file(ckpt))
            details={}
            for p in use:
                indices=choose(model,loaded[p,key][1],"argmax")
                values=quality[p,key]
                details[p]=summary(values[np.arange(len(values)),indices])
            votes[setting][tau]=dict(macro=avg(list(details.values())),platforms=details)
            receipts[setting][tau]=receipt
    selected={}
    for setting in SETTINGS:
        scores=votes[setting]
        selected[setting]=max(TAUS,key=lambda t:(scores[t]["macro"]["acc50"],scores[t]["macro"]["miou"],
                                               -abs(TAUS[t]-.05),-TAUS[t]))
    proof=dict(geometry=geometry,temperature=selected,calibration=votes,trials=receipts,lock=refs,val_labels_read=False)
    path=RUN/"final-choice.json"
    if path.is_file():
        assert read(path)==proof
    else:
        write(path,proof)
    print("Source-locked final settings",geometry,selected,flush=True)


def final():
    geometry,refs=freeze()
    proof=read(RUN/"final-choice.json")
    assert not proof["val_labels_read"] and proof["lock"]==refs and proof["geometry"]==geometry
    models={s:checkpoint(s,g,proof["temperature"][s],refs) for s,g in geometry.items()}
    assert all(proof["trials"][s][proof["temperature"][s]]==m[1] for s,m in models.items())
    return geometry,proof["temperature"],models,digest(RUN/"final-choice.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("train-banks","val-banks","train"))
    cli.add_argument("--workers",type=int,default=14)
    args=cli.parse_args()
    if args.phase=="train":
        train_and_select()
    else:
        materialize(args.phase.split("-")[0],args.workers)
