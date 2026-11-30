"""Fix source and development Val panels before reading scores or image features."""
from collections import defaultdict, deque
from pathlib import Path
import hashlib
import sys

HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
sys.path.insert(0,str(STUDIES/"3eed_f_evidence_ablation_20261130"))
from evidence_run import PLATFORMS,TABLE,digest,read,write

OUT=TABLE.parent/"3eed-f-patch-evidence-20261130"
LIMITS={"train":192,"calibration":64,"val":192}


def order(token):
    return hashlib.sha256(("f-patch-20261130|"+token).encode()).hexdigest()


def take(rows, count):
    groups=defaultdict(deque)
    known=set()
    for r in sorted(rows,key=lambda r:order(r["uid"])):
        frame=r["recording"],r["frame_dir"]
        if r["missing"] or frame in known:
            continue
        known.add(frame)
        groups[r["recording"]].append(r)
    selection=[]
    while len(selection)<count:
        for name in sorted(groups,key=order):
            if groups[name]:
                selection.append(groups[name].popleft())
                if len(selection)==count:
                    return selection
        assert any(groups.values()), "Insufficient eligible queries"


def fixed():
    OUT.mkdir(parents=True,exist_ok=True)
    inv=read(TABLE/"inventory.json")
    source=read(TABLE/"qwen/plan.json")
    frozen=TABLE.parent/"3eed-f-evidence-ablation-20261130"
    pinned=dict(inputs=inv["inputs"],vision_revision=source["revision"],qwen_plan=digest(TABLE/"qwen/plan.json"),
                code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.json"),previous=digest(frozen/"release-seal.json"))
    phases={}
    rec={}
    for p in PLATFORMS:
        path=TABLE/"inputs"/f"{p}-train.json"
        val=TABLE/"inputs"/f"{p}-val.json"
        assert digest(path)==inv["inputs"][f"{p}-train"] and digest(val)==inv["inputs"][f"{p}-val"]
        rows=read(path)
        phases[p]={role:take([r for r in rows if r["role"]==role] if role!="val" else read(val),n)
                   for role,n in LIMITS.items()}
        rec[p]={k:len({r["recording"] for r in group}) for k,group in phases[p].items()}
        sets=[{r["recording"] for r in group} for group in phases[p].values()]
        assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    s=OUT/"panel.json"
    if s.is_file():
        assert phases==read(s)
    else:
        write(s,phases)
    proof=dict(pins=pinned,roster=digest(s),counts={p:dict(LIMITS) for p in PLATFORMS},recordings=rec)
    receipt=OUT/"panel-seal.json"
    if receipt.is_file():assert proof==read(receipt)
    else:write(receipt,proof)
    return phases,proof
