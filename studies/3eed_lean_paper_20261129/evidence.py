"""Replay the frozen geometry, recording hypotheses and independent ray evidence before scoring."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import prod
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import sys

import numpy as np

from verifier_trials import RUN, PLATFORMS, base, digest, read, write


def partition(before, after):
    a,b = before>0, after>0
    diff = abs(before[a&b]-after[a&b])
    return [int(len(a)),int((a!=b).sum()),int((diff>1.e-8).sum()),
            [int(np.sum((diff>lo)&(diff<=hi))) for lo,hi in ((0.,1.e-8),(1.e-8,.001),(.001,.01),(.01,.10),(.10,np.inf))]]


def feature_replay(job):
    import lean
    from extent_core import image_features
    from param_calibration import pool

    row, replies, before = job
    if replies is None:
        assert before["pool"]["equivalent"]==[None]
        return dict(uid=row["uid"],families=[],fallback="missing_input",ray={},physical=0,timing=None)
    audit, groups = [], []
    original = lean.hypotheses
    current = None
    old_project = lean.project

    def interval_(*args):
        nonlocal current
        current = old_project(*args)
        return current

    def capture(reference, support, selection, held, prior, transform, counters):
        nonlocal current
        current = None
        candidates = list(original(reference,support,selection,held,prior,transform,counters))
        audit.append(held)
        profile = dict(ref=reference.tolist(), selection=[], audit=[], role={"reference":0}, interval=False, range=None)
        if current is not None and current.interval is not None:
            profile["interval"]=True
            shortest = current.project(np.zeros(3))
            profile["range"] = float(np.clip(1.-prod(shortest[3:6])/prod(reference[3:6]),0,1))
            for name,b in (("minimum",shortest),("prior",current.project(prior))):
                profile["role"][name]=next((i for i,box in enumerate(candidates) if np.array_equal(box,b)), None)
            for tag,rays in (("selection",selection),("audit",held)):
                if not len(rays):
                    continue
                depth=lean.live.first_depth(reference,rays,transform)
                profile[tag]=[partition(depth,lean.live.first_depth(box,rays,transform)) for box in candidates[1:]]
        profile["family"]=[b.tolist() for b in candidates]
        groups.append(profile)
        yield from candidates

    start = perf_counter()
    with patch.object(lean,"hypotheses",capture), patch.object(lean,"project",interval_):
        boxes,ctx,meta,_ = pool(row["frame"],replies,base.KEY,audit=True)
    elapsed = perf_counter()-start
    assert boxes==before["pool"]["equivalent"],row["uid"]
    if ctx is None:
        return dict(uid=row["uid"],families=[],fallback=meta["readout"],ray={},physical=0,timing=elapsed)
    held=np.unique(np.concatenate(audit),axis=0)
    analysis={}
    for arm in ("equivalent","ordinary"):
        values=[]
        for b in before["pool"][arm]:
            if not len(held):
                values.append(None)
                continue
            entry=lean.live.first_depth(np.asarray(b),held,ctx["transform"])
            loss=np.where(entry>0,np.minimum(abs(entry-held[:,2]),.5),.5)
            values.append(float(loss.mean()))
        analysis[arm]=values
    scores=[]
    for b in boxes:
        rays=ctx["selection"]
        depth=lean.live.first_depth(np.asarray(b),rays,ctx["transform"]) if len(rays) else np.empty(0)
        physics=float(np.where(depth>0,np.exp(-abs(depth-rays[:,2])/.5),0.).mean()) if len(rays) else 1.
        scores.append(float(image_features(np.asarray(b),ctx)[0])*physics)
    return dict(uid=row["uid"],families=groups,fallback="physical",ray=analysis,physical=int(np.argmax(scores)),timing=elapsed)


def replay(workers):
    from qwen_cache import get_replies, input_key

    base.configure_features(False)
    sys.addaudithook(base.blind)
    source = base.read(base.RUN/"release-seal.json")
    bank,_ = get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    target = RUN/"evidence"
    target.mkdir(parents=True,exist_ok=True)
    for p in PLATFORMS:
        f = base.RUN/"predictions"/f"{p}.json"
        assert source["predictions"][p]==digest(f.with_suffix(".seal.json"))
        seal=read(f.with_suffix(".seal.json"))
        assert not seal["labels_read"] and seal["payload"]==digest(f)
        old = read(f)
        roster = base.TABLE/"inputs"/f"{p}-val.json"
        assert digest(roster)==source["lock"]["inputs"][f"{p}-val"]
        inputs=read(roster)
        assert [r["uid"] for r in inputs]==[r["uid"] for r in old]
        work=((r,None if r["missing"] else bank[input_key(r["frame"])],b) for r,b in zip(inputs,old,strict=True))
        with ProcessPoolExecutor(workers) as pool:
            rows=list(pool.map(feature_replay,work,chunksize=4))
        out=target/f"{p}.json"
        write(out,rows)
        write(out.with_suffix(".seal.json"),dict(payload=digest(out),n=len(rows),protocol=digest(Path(__file__)),labels_read=False,
                                                inputs=digest(roster),previous=digest(f)))
        print("Sealed geometric evidence",p,len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=12)
    replay(cli.parse_args().workers)
