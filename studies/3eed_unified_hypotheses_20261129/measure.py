"""Measure matched CPU geometry on a fixed, label-free subset of the official replay."""
from collections import Counter
from time import perf_counter
from unittest.mock import patch

import numpy as np

from build import CONFIG, PLATFORMS, RUN, TABLE, configure_features, digest, read, write
from qwen_cache import NAMES, get_replies, input_key


def measure():
    configure_features(False)
    import extent_attention_entry as old
    import minimal
    from unified import pool

    qwen,_=get_replies(NAMES)
    amounts={}
    for platform in PLATFORMS:
        manifest=read(TABLE/"inputs"/f"{platform}-val.json")
        indices=np.linspace(0,len(manifest)-1,40,dtype=int)
        timings={k:[] for k in ("official","unified","tree_protected","tree_direct")}
        counts={k:Counter() for k in timings}
        for j,i in enumerate(indices):
            frame=manifest[i]["frame"]
            replies=qwen[input_key(frame)]
            old_trace=Counter()

            def instrument(f,name):
                def wrapped(*a,**kw):
                    old_trace[name]+=1
                    return f(*a,**kw)
                return wrapped

            def original():
                with patch.object(minimal.geometry,"raw_returns",instrument(minimal.geometry.raw_returns,"raw_reads")), \
                     patch.object(old.live_2d.live,"first_depth",instrument(old.live_2d.live.first_depth,"ray_casts")), \
                     patch.object(minimal,"recover_pose",instrument(minimal.recover_pose,"pose_builds")), \
                     patch.object(old,"anchor",instrument(old.anchor,"pose_builds")), \
                     patch.object(old,"anchored",instrument(old.anchored,"pose_builds")), \
                     patch.object(minimal,"select",instrument(minimal.select,"pose_rank")):
                    start=perf_counter()
                    boxes=old.extent_pool(frame,replies)[0]
                    end=perf_counter()
                return boxes,old_trace,end-start

            variants=[("official",None),("unified",{}),
                      ("tree_protected",dict(tree=True)),("tree_direct",dict(tree=True,protected=False))]
            variants=variants[j%len(variants):]+variants[:j%len(variants)]
            boxes={}
            for name,args in variants:
                if name=="official":
                    candidate,trace,elapsed=original()
                else:
                    start=perf_counter()
                    candidate,_,_,trace=pool(frame,replies,**args)
                    elapsed=perf_counter()-start
                boxes[name]=candidate
                counts[name].update(trace)
                timings[name].append(1000*elapsed)
            assert boxes["official"]==boxes["unified"]
        amounts[platform]={name:dict(n=len(data),p50_ms=float(np.median(data)),p90_ms=float(np.quantile(data,.90)),
                           counts=dict(counts[name])) for name,data in timings.items()}
    write(RUN/"timing.json",dict(protocol=digest(CONFIG),queries=120,mode="serial, resident, geometry-only",
          by_platform=amounts))
    print("Matched geometry timing recorded",flush=True)


if __name__=="__main__":
    measure()
