"""Verify that diagnostic Audit does not change candidate boxes or ranker inputs."""
import hashlib
import sys
from pathlib import Path

import numpy as np

from evidence_run import PLATFORMS, RUN, TABLE, Evidence, blind, digest, encode, lock, matched, read, write


def verify():
    lock()
    sys.addaudithook(blind)
    matched.lean_base.prev.width.parent.initialize_bank(False)
    from qwen_cache import get_replies, input_key

    cache,_=get_replies(tuple(f"{p}-val" for p in PLATFORMS))
    sizes={}
    for p in PLATFORMS:
        rows=[r for r in read(TABLE/"inputs"/f"{p}-val.json") if not r["missing"]]
        rows=sorted(rows,key=lambda r:hashlib.sha256(("audit-switch:"+r["uid"]).encode()).digest())[:32]
        sizes[p]={}
        for a in ("A","D"):
            audited,ray_instances=0,0
            for r in rows:
                frame=r["frame"]; reply=cache[input_key(frame)]
                x,c,m,metrics,ns=Evidence(frame).pool(reply,a,audit=True)
                y,d,n,_,ts=Evidence(frame).pool(reply,a,audit=False)
                assert x==y and m==n and ns==ts
                assert all(np.array_equal(u,v) for u,v in zip(encode(x,c),encode(y,d),strict=True))
                audited+=metrics["audit_rays"]>0
                ray_instances+=metrics["audit_rays"]
            assert audited
            sizes[p][a]=dict(queries=len(rows),audited_queries=audited,audit_ray_instances=ray_instances)
    result=dict(code=digest(Path(__file__)),lock=digest(RUN/"lock.json"),
                exact_boxes_routes_features=True,cases=sizes)
    write(RUN/"audit-invariance.json",result)
    print(result,flush=True)


if __name__=="__main__":
    verify()
