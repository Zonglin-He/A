"""Verify the standalone entry against all sealed development predictions."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from c3_predict import HERE, base, local, predict_all
from mechanism_inputs import frozen_data, init_worker

RUN = base.WORK/"runs/3eed-d4-c3-candidate-20261130"


def replay(job):
    frame,reply,expected=job
    result=predict_all(frame,reply)
    exact,delta={},{}
    for arm in local.ARMS:
        a,b=(d["boxes"][arm] for d in (result,expected))
        assert (a is None)==(b is None), frame["uid"]
        exact[arm]=a==b
        delta[arm]=max(abs(np.asarray(a)-b)) if a is not None else 0.
        assert delta[arm]<=1e-8,(frame["uid"],arm,delta[arm])
        assert expected["selected"].get(arm,{}).get("alpha",0.)==result["selected"].get(arm,{}).get("alpha",0.)
    return exact,delta


def run():
    roster,_,cache,_=frozen_data()
    stamp=local.RUN/"predictions.seal.json"
    seal=base.read(stamp)
    assert not seal["labels_read"] and seal["plan"]["code"]==base.digest(local.HERE/"study.py")
    results={}
    with ProcessPoolExecutor(10,initializer=init_worker) as pool:
        for p,rows in roster.items():
            path=local.RUN/f"{p}.predictions.json"
            assert base.digest(path)==seal["payloads"][p]
            expected=base.read(path)
            assert [r["uid"] for r in rows]==[r["uid"] for r in expected]
            jobs=((r["frame"],cache[r["uid"]],e) for r,e in zip(rows,expected,strict=True))
            out=list(pool.map(replay,jobs,chunksize=12))
            results[p]=dict(n=len(out),exact={a:sum(x[0][a] for x in out) for a in local.ARMS},
                max_delta={a:float(max(x[1][a] for x in out)) for a in local.ARMS})
            print(p,results[p],flush=True)
    value=dict(entry=base.digest(HERE/"c3_predict.py"),development=base.digest(stamp),results=results,
               labels_read=False)
    base.write(RUN/"replay.json",value)
    base.write(HERE/"replay_results.json",value)


if __name__=="__main__":
    run()
