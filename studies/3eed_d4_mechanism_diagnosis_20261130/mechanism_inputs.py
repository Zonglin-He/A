"""Load the frozen data, predictions and explicitly identified offline annotations."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for study in ("3eed_d4_native_likelihood_20261130","3eed_d4_physical_evidence_20261130"):
    sys.path.insert(0,str(HERE.parent/study))
from native_cohort import REG, RUN as NATIVE, base, read_panel
from physical_entry import complete
from run_templates import CORE, bbox_scene, depth_regions, init_worker, one_iou, unpack

RUN = base.WORK/"runs/3eed-d4-mechanism-diagnosis-20261130"
PREVIOUS = base.WORK/"runs/3eed-d4-competitive-alignment-20261130"
ORACLE = base.WORK/"runs/3eed-d4-center-diagnosis-20261130"
SIZE = base.WORK/"runs/3eed-d4-size-diagnosis-20261130"
AXIS = base.WORK/"runs/3eed-d4-viewpoint-anchor-20261130"


def frozen_data():
    from qwen_cache import input_key

    roster, inventory = base.roster()
    cache, receipt = base.replies(roster)
    assert receipt == base.locked()["qwen"] and not any(receipt["absent"].values())
    qwen = {r["uid"]: None if r["missing"] else cache[input_key(r["frame"])]
            for group in roster.values() for r in group}
    seal_path = CORE/"core-seal.json"
    seal = base.read(seal_path)
    assert seal["plan"] == base.digest(CORE/"plan.json")
    assert base.read(CORE/"plan.json")["registration"] == base.digest(REG)
    predictions = {}
    for p in roster:
        file = CORE/"predictions"/f"{p}.json"
        stamp = file.with_suffix(".seal.json")
        assert base.digest(stamp) == seal["predictions"][p]
        r = base.read(stamp)
        assert not r["labels_read"] and r["payload"] == base.digest(file)
        predictions[p] = {v["uid"]:v for v in base.read(file)}
        assert list(predictions[p]) == [r["uid"] for r in roster[p]]
    return roster, inventory, qwen, predictions


def verified_previous():
    manifest = PREVIOUS/"protocol.json"
    seal = base.read(PREVIOUS/"predictions.seal.json")
    assert not seal["labels_read"] and seal["protocol"] == base.digest(manifest)
    assert base.read(manifest)["d4"] == base.digest(REG)
    archives = {}
    for p,h in seal["payloads"].items():
        file = PREVIOUS/f"{p}.predictions.json"
        assert h == base.digest(file)
        archives[p] = base.read(file)
    _, panels = read_panel()
    for p,v in archives.items():
        assert [r["uid"] for r in v] == [r["uid"] for r in panels[p]["main"]]
    return archives, panels


def truth(inventory, platform):
    file = base.TABLE/"labels-offline"/f"{platform}-val.json"
    assert base.digest(file) == inventory["labels"][f"{platform}-val"]
    return {v["uid"]:v["box"] for v in base.read(file)}


def oracle_rows(root, name):
    path = root/name
    return {r["uid"]:r for r in base.read(path)}, base.digest(path)
