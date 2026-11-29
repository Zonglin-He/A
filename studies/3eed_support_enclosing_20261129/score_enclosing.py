"""Score the fixed-reference intervention against the sealed tuned Lean control."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from matched import RUN, PLATFORMS, TABLE, checkpoints, configure_features, digest, driver, freeze, prev, read, write


def main():
    from run import init_worker
    from evaluate_params import evaluate_choices

    cfg=freeze()
    paths=checkpoints(cfg)
    configure_features(False)
    inv=read(TABLE/"inventory.json")
    archived=read(prev.RUN/"results.json")["metrics"]
    payload,seals,values,recordings={},{},{},{}
    for p in PLATFORMS:
        file=RUN/"predictions"/f"{p}.json"
        stamp=file.with_suffix(".seal.json")
        seal=read(stamp)
        assert seal["cfg"]==cfg and seal["payload"]==digest(file) and not seal["labels_read"]
        assert seal["checkpoints"]=={s:v[1] for s,v in paths.items()}
        assert seal["n"]==inv["platforms"][p]["val"]["official_queries"]
        payload[p]=read(file)
        seals[p]=digest(stamp)
    with ProcessPoolExecutor(14,initializer=init_worker) as executor:
        for p,rows in payload.items():
            f=TABLE/"labels-offline"/f"{p}-val.json"
            manifest=TABLE/"inputs"/f"{p}-val.json"
            assert digest(f)==inv["labels"][f"{p}-val"] and digest(manifest)==inv["inputs"][f"{p}-val"]
            truth={v["uid"]:v["box"] for v in read(f)}
            names={v["uid"]:v["recording"] for v in read(manifest)}
            assert truth.keys()==names.keys()=={r["uid"] for r in rows}
            values[p]=list(executor.map(evaluate_choices,((p,row,truth[row["uid"]]) for row in rows),chunksize=12))
            recordings[p]=[names[row["uid"]] for row in rows]
            print("Matched Val scored",p,len(rows),flush=True)
    metrics={}
    for kind in ("official","oriented"):
        metrics[kind]={}
        for s,key in cfg["geometry"].items():
            ref,var=f"original_{key}",f"enclosing_{key}"
            a={p:np.array([r["s"][kind][ref][s] for r in rows]) for p,rows in values.items()}
            b={p:np.array([r["s"][kind][var][s] for r in rows]) for p,rows in values.items()}
            oa={p:np.array([r["o"][kind][ref] for r in rows]) for p,rows in values.items()}
            ob={p:np.array([r["o"][kind][var] for r in rows]) for p,rows in values.items()}
            original,original_oracle=driver.combined(a),driver.combined(oa)
            assert original==archived[kind][s]["tuned"] and original_oracle==archived[kind][s]["oracle"]
            assert all(np.all(ob[p]>=b[p]) for p in PLATFORMS)
            metrics[kind][s]=dict(original=original,enclosing=driver.combined(b),
                original_oracle=original_oracle,enclosing_oracle=driver.combined(ob),
                rescued=sum(int(((a[p]<=.5)&(b[p]>.5)).sum()) for p in PLATFORMS),
                lost=sum(int(((a[p]>.5)&(b[p]<=.5)).sum()) for p in PLATFORMS),
                **driver.interval({p:(a[p],b[p]) for p in PLATFORMS},recordings))
    audit={}
    for p,rows in payload.items():
        audit[p]={}
        for key in set(cfg["geometry"].values()):
            all_=Counter()
            for r in rows:
                all_.update(r["audit"][key])
            audit[p][key]=dict(all_)
    write(RUN/"results.json",dict(metrics=metrics,fit_lock=cfg,checkpoints={s:v[1] for s,v in paths.items()},
                                 prediction_seals=seals,labels_after_freeze=True,audit=audit))


if __name__=="__main__":
    main()
