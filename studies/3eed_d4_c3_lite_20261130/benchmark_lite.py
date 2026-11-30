"""Measure the actual post-Qwen entry points on a fixed matched CPU panel."""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from c3_lite import HERE, base, frozen, legacy, predict_fixed, predict_analytic, predict_compact
from mechanism_inputs import NATIVE, frozen_data, init_worker

RUN=base.WORK/"runs/3eed-d4-c3-lite-20261130"
ENTRIES={"C3-original":frozen.predict,"C3-compact":predict_compact,
         "Lite-A":predict_fixed,"Lite-B":predict_analytic}
REPEATS=3


def clock_once(fn,frame,replies):
    start=perf_counter_ns()
    box=fn(frame,replies)["box"]
    return (perf_counter_ns()-start)/1e6,box


def instrument(fn,frame,replies):
    import cray_simple
    from live_2d import live

    counts=Counter()
    def observe(func,name,ray_argument=False):
        def wrapped(*args,**kwargs):
            counts[name]+=1
            if ray_argument:
                counts["ray_instances"]+=len(args[1])
            return func(*args,**kwargs)
        return wrapped

    calls=((cray_simple.geometry,"raw_returns","cloud_reads",False),
           (legacy,"depth_regions","support_extractions",False),
           (cray_simple,"pose_box","pose_boxes",False),
           (live,"first_depth","ray_calls",True))
    with ExitStack() as stack:
        for obj,attr,kind,rays in calls:
            stack.enter_context(patch.object(obj,attr,observe(getattr(obj,attr),kind,rays)))
        fn(frame,replies)
    return dict(counts)


def run():
    init_worker()
    roster,_,qwen,_=frozen_data()
    native_stamp=base.read(NATIVE/"candidates.seal.json")
    items=[]
    for platform,group in roster.items():
        path=NATIVE/f"{platform}.candidates.json"
        assert base.digest(path)==native_stamp["payloads"][platform]
        lookup={r["uid"]:r for r in group}
        for rec in base.read(path)["main"]:
            item=lookup[rec["uid"]]
            items.append((item,qwen[item["uid"]]))
    assert len(items)==384
    items.sort(key=lambda pair:sha256(("c3-lite-time|"+pair[0]["uid"]).encode()).hexdigest())
    cpu=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    for item,reply in items[:12]:
        for fn in ENTRIES.values():
            fn(item["frame"],reply)
    names=list(ENTRIES)
    observations={name:[] for name in names}
    differences={name:[] for name in names[1:]}
    for sweep in range(REPEATS):
        for i,(item,reply) in enumerate(items):
            shift=(sweep+i)%len(names)
            order=names[shift:]+names[:shift]
            states={}
            t={}
            for name in order:
                t[name],states[name]=clock_once(ENTRIES[name],item["frame"],reply)
                observations[name].append(t[name])
            assert states["C3-original"]==states["C3-compact"],item["uid"]
            for name in differences:
                differences[name].append(t[name]-t["C3-original"])
        print("timing sweep",sweep+1,"of",REPEATS,flush=True)
    counted={a:Counter() for a in names}
    for item,replies in items:
        for name in names:
            counted[name].update(instrument(ENTRIES[name],item["frame"],replies))
    detail={}
    for name,elapsed in observations.items():
        detail[name]=dict(median_ms=float(np.median(elapsed)),p90_ms=float(np.quantile(elapsed,.90)),
                          mean_ms=float(np.mean(elapsed)),counts=dict(counted[name]))
        if name in differences:
            detail[name]["median_paired_delta_ms"]=float(np.median(differences[name]))
    hardware=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name")),"unknown")
    result=dict(n=len(items),repeats=REPEATS,warmup_queries=12,cpu=hardware,affinity_core=cpu,
                panel=base.digest(NATIVE/"candidates.seal.json"),code=base.digest(Path(__file__)),
                scope="cached target replies to final 3D box, includes LiDAR file reads and calibrations",
                timing="warm OS caches, rotated query-matched sequential entries, counters counted separately",
                results=detail)
    base.write(RUN/"benchmark.json",result)
    base.write(HERE/"benchmark_results.json",result)


if __name__=="__main__":
    run()
