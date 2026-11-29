"""Train, predict, and score the four frozen Shared Extent source settings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile
import sys

import torch
from safetensors.torch import load_file

from prepare import ABLATION, LOCK, PLATFORMS, PROTOCOL, RUN, SETTINGS, TABLE, TRIAL, TRIAL_CODE
from prepare import batches, configure_features, digest, directory, locked, read, source_batches, write

sys.path.insert(0,str(TRIAL_CODE))
from evaluate import soft_ce
from fit import choose, fit, install_source_guard, load_arrays
from predict_table import blind
from score_table import aggregates, one, scorer_init
from train_models import protocol as trainer_protocol


def training_config():
    new=read(PROTOCOL)["training"]
    cfg=trainer_protocol()
    keys=dict(seed="seed",epochs="epochs",batch="batch_size",updates_per_epoch="steps_per_epoch",
              source_views="source_views_per_query",optimizer="optimizer",learning_rate="learning_rate",
              cosine_min_learning_rate="cosine_min_learning_rate",weight_decay="weight_decay",
              gradient_clip="gradient_clip")
    assert all(new[k]==cfg[v] for k,v in keys.items())
    assert read(PROTOCOL)["objective"]["temperature"]==cfg["utility_temperature"]==.05
    assert new["settings"]==list(SETTINGS)
    return cfg


def restore_vehicle(contract):
    archived=TRIAL/"models/extent"
    old=read(archived/"seal.json")
    assert digest(archived/"seal.json")==contract["vehicle_receipt"]
    assert old["selected"]==max(old["history"],key=lambda r:r["calibration_miou"])
    assert old["steps"]==1536 and old["presentations"]=={"waymo":147456}
    assert old["selected"]["threshold"]=="argmax"
    dst=RUN/"models/waymo"
    dst.mkdir(exist_ok=True,parents=True)
    path=dst/"model.safetensors"
    receipt=dst/"seal.json"
    if receipt.is_file():
        assert read(receipt)["checkpoint"]==digest(path)==contract["vehicle_checkpoint"]
    else:
        temp=path.with_suffix(".tmp")
        copyfile(archived/"model.safetensors",temp)
        assert digest(temp)==old["checkpoint"]==contract["vehicle_checkpoint"]
        temp.replace(path)
        write(receipt,dict(old,reused=True,freeze=digest(LOCK),source_receipt=contract["vehicle_receipt"]))
    print("Vehicle weights verified",contract["vehicle_checkpoint"],flush=True)


def train(settings):
    install_source_guard(RUN,TABLE,ABLATION,TRIAL)
    configure_features(False)
    cfg=training_config()
    contract=locked()
    for name in settings:
        if name=="waymo":
            restore_vehicle(contract)
            continue
        sources=PLATFORMS if name=="union" else (name,)
        pins=dict(freeze=digest(LOCK),training=digest(Path(__file__)),objective="soft_cross_entropy",
                  source={p:(contract["vehicle_train_bank"] if p=="waymo" else digest(directory(p)/"seal.json"))
                          for p in sources},steps=cfg["steps_per_epoch"]*cfg["epochs"])
        dst=RUN/"models"/name
        receipt=dst/"seal.json"
        if receipt.is_file():
            assert read(receipt)["pins"]==pins and read(receipt)["checkpoint"]==digest(dst/"model.safetensors")
            continue
        data={p:load_arrays(source_batches(p),p) for p in sources}
        fit(dst,data,pins,soft_ce)


def checkpoints():
    c=locked()
    records={p:read(RUN/"models"/p/"seal.json") for p in SETTINGS}
    for p,r in records.items():
        path=RUN/"models"/p/"model.safetensors"
        assert digest(path)==r["checkpoint"] and r["selected"]["threshold"]=="argmax"
        assert r["steps"]==1536
        assert r["presentations"]==(dict.fromkeys(PLATFORMS,49152) if p=="union" else {p:147456})
        if p=="waymo":
            assert r["checkpoint"]==c["vehicle_checkpoint"] and r["source_receipt"]==c["vehicle_receipt"]
            assert r["freeze"]==digest(LOCK) and r["reused"]
        else:
            assert r["pins"]["freeze"]==digest(LOCK) and r["pins"]["objective"]=="soft_cross_entropy"
            assert r["pins"]["training"]==digest(Path(__file__)) and not r["reused"]
            assert set(r["pins"]["source"])==set(PLATFORMS if p=="union" else (p,))
    return records,{p:digest(RUN/"models"/p/"seal.json") for p in SETTINGS}


def predict(platforms):
    sys.addaudithook(blind)
    configure_features(False)
    from extent_core import ExtentRanker

    contract=locked()
    _,hashes=checkpoints()
    models={}
    torch.set_float32_matmul_precision("high")
    for name in SETTINGS:
        model=ExtentRanker().cuda().eval()
        model.load_state_dict(load_file(RUN/"models"/name/"model.safetensors"))
        models[name]=model
    output=RUN/"predictions"
    output.mkdir(exist_ok=True)
    for p in platforms:
        native=TABLE/"predictions"/f"{p}.json"
        archived=TRIAL/"predictions"/f"{p}.json"
        assert digest(native)==read(native.with_suffix(".seal.json"))["payload"]
        assert digest(archived.with_suffix(".seal.json"))==contract["extent_val_predictions"][p]
        assert digest(archived)==read(archived.with_suffix(".seal.json"))["payload"]
        references,previous=(iter(read(f)) for f in (native,archived))
        bank=TRIAL/"banks"/f"{p}-val"/"seal.json"
        assert digest(bank)==contract["extent_val_banks"][p] and read(bank)["label_free"]
        rows=[]
        for meta,arrays in batches(f"{p}-val"):
            x=tuple(torch.as_tensor(arrays[f"extent_{f}"],device="cuda") for f in ("nodes","edges","valid"))
            selected={k:choose(model,x,"argmax") for k,model in models.items()}
            for i,uid in enumerate(meta["uids"]):
                ref,old=next(references),next(previous)
                assert ref["uid"]==old["uid"]==uid
                pool=meta["arms"]["extent"][i]["pool"]
                ours={k:pool[chosen[i]] for k,chosen in selected.items()}
                assert ours["waymo"]==old["boxes"]["extent"],uid
                rows.append(dict(uid=uid,suffix=ref["suffix"],native=ref["native"],ours=ours))
        assert next(references,None) is None and next(previous,None) is None
        path=output/f"{p}.json"
        write(path,rows)
        write(path.with_suffix(".seal.json"),dict(n=len(rows),vehicle_exact=len(rows),payload=digest(path),
                    models=hashes,freeze=digest(LOCK),bank=digest(bank),labels_read=False))
        print("Shared Extent prediction seal",p,len(rows),flush=True)


def score():
    contract=locked()
    models,hashes=checkpoints()
    inventory=read(TABLE/"inventory.json")
    targets,prediction_seals={},{}
    for p in PLATFORMS:
        path=RUN/"predictions"/f"{p}.json"
        stamp=path.with_suffix(".seal.json")
        s=read(stamp)
        n=inventory["platforms"][p]["val"]["official_queries"]
        assert s["freeze"]==digest(LOCK) and s["models"]==hashes and not s["labels_read"]
        assert s["n"]==s["vehicle_exact"]==n and s["bank"]==contract["extent_val_banks"][p]
        assert s["payload"]==digest(path)
        targets[p]=read(path)
        prediction_seals[p]=digest(stamp)
    scores={}
    old=read(TABLE/"scores-private.json")
    with ProcessPoolExecutor(12,initializer=scorer_init) as workers:
        for p,items in targets.items():
            f=TABLE/"labels-offline"/f"{p}-val.json"
            assert digest(f)==inventory["labels"][f"{p}-val"]
            truth={r["uid"]:r["box"] for r in read(f)}
            assert set(truth)=={r["uid"] for r in items}
            rows=list(workers.map(one,((p,r,truth[r["uid"]]) for r in items),chunksize=32))
            for (uid,got),(uid0,ref) in zip(rows,old[p],strict=True):
                assert uid==uid0
                assert all(got[k]["frozen_qwen"]==ref[k]["frozen_qwen"] for k in got)
            scores[p]=rows
            print("Scored",p,len(rows),flush=True)
    previous=read(TRIAL/"results.json")["metrics"]
    evaluations={kind:aggregates(scores,kind) for kind in ("official","oriented")}
    for k,ev in evaluations.items():
        assert ev["platforms"]["waymo"]==previous[k]["by_platform"]["extent"]
        assert ev["union_pooled"]["waymo"]==previous[k]["pooled"]["extent"]
    write(RUN/"results.json",dict(evaluation=evaluations,models=models,prediction_seals=prediction_seals,
          vehicle_prediction_matches=9694,all_target_predictions_sealed=True,freeze=digest(LOCK),
          released_membership=contract["released_membership"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("train","predict","score"))
    p.add_argument("settings",nargs="*",choices=SETTINGS)
    opt=p.parse_args()
    if opt.phase=="train":
        train(opt.settings or SETTINGS)
    elif opt.phase=="predict":
        predict(opt.settings or PLATFORMS)
    else:
        score()
