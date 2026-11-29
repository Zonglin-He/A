"""Compare geometry latency on the same fixed, label-free query subset."""
from time import perf_counter

import numpy as np

from depth_data import ALL_ARMS, PLATFORMS, RUN, TABLE, configure_features, digest, lock, read, write
from qwen_cache import NAMES, get_replies, input_key


def run():
    lock()
    configure_features(False)
    import geometry_trial as shared
    from binding import pool

    cache,_=get_replies(NAMES)
    measurements={}
    for platform in PLATFORMS:
        rows=read(TABLE/"inputs"/f"{platform}-val.json")
        selected=np.linspace(0,len(rows)-1,40,dtype=int)
        elapsed={a:[] for a in ALL_ARMS}
        checked={a:0 for a in ALL_ARMS}
        for j,index in enumerate(selected):
            row=rows[index]
            frame=row["frame"]
            reply=cache[input_key(frame)]
            shift=j%len(ALL_ARMS)
            for arm in (*ALL_ARMS[shift:],*ALL_ARMS[:shift]):
                before=perf_counter()
                result=(shared.pool(frame,reply,arm="extent") if arm=="baseline" else pool(frame,reply,arm=arm))
                elapsed[arm].append(1000*(perf_counter()-before))
                checked[arm]+=sum(b is not None for b in result[0])
        measurements[platform]={a:dict(n=len(x),p50_ms=float(np.median(x)),p90_ms=float(np.quantile(x,.9)),
                                       nonempty_candidates=checked[a]) for a,x in elapsed.items()}
    write(RUN/"timing.json",dict(lock=digest(RUN/"lock.json"),queries=120,measurements=measurements))
    print("Matched geometry times saved",flush=True)


if __name__=="__main__":
    run()
