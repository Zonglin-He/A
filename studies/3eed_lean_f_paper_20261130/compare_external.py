"""Score F and the sealed 3EED and Qwen predictions on the same queries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"3eed_formal_external_20261129"))
import score as benchmark
from native import PLATFORMS, RUN as EXTERNAL, TABLE, configure, digest, read, write

PARENT = TABLE.parent/"3eed-lean-depth-fallback-20261130"
OUTPUT = TABLE.parent/"3eed-lean-f-paper-20261130/external"
EVALUATOR = None


def initialize():
    from metrics import init_evaluator

    global EVALUATOR
    EVALUATOR = init_evaluator()


def score_one(job):
    from metrics import ious

    platform, suffix, gt, chosen, external = job
    result = ious(gt, chosen, platform, suffix, EVALUATOR)
    official, oriented = benchmark.native_iou(gt, external, platform, suffix, EVALUATOR)
    result["official"].update(official)
    result["oriented"].update(oriented)
    return result


def compare(model):
    configure()
    sys.path.insert(0, str(HERE.parent/"3eed_table2_extent_20261129"))
    root = EXTERNAL if model == "3eed" else EXTERNAL/"butd-local-port"
    output = OUTPUT if model == "3eed" else OUTPUT/model
    sources = ("released_union", *PLATFORMS) if model == "3eed" else (*PLATFORMS,"union")
    previous = read(root/"scores/results.json")
    benchmark.RUN = root
    release = read(PARENT/"release-seal.json")
    assert release["results"]==digest(PARENT/"results.json")
    assert release["lock"]==digest(PARENT/"lock.json")
    data, proofs = {}, benchmark.verify_seals(sources)
    inventory = read(TABLE/"inventory.json")
    for p,proof in proofs.items():
        path = PARENT/"predictions"/f"{p}.json"
        seal = path.with_suffix(".seal.json")
        receipt = read(seal)
        assert release["predictions"][p]==digest(seal) and receipt["labels_read"] is False
        assert receipt["payload"]==digest(path) and receipt["n"]==inventory["platforms"][p]["val"]["official_queries"]
        proof.pop("ours")
        proof["final_f"] = digest(seal)
    # All prediction receipts are checked before the first offline label access.
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8,initializer=initialize) as pool:
        for p in PLATFORMS:
            part = f"{p}-val"
            path = TABLE/"labels-offline"/f"{part}.json"
            assert digest(path)==inventory["labels"][part]
            labels = benchmark.by_uid(read(path))
            roster = read(TABLE/"inputs"/f"{part}.json")
            frozen = benchmark.by_uid(read(TABLE/"predictions"/f"{p}.json"))
            f = benchmark.by_uid(read(PARENT/"predictions"/f"{p}.json"))
            external = benchmark.native_outputs(p, roster, sources, False, None)
            assert labels.keys()==frozen.keys()==f.keys()==external.keys()
            def jobs():
                for r in roster:
                    uid = r["uid"]
                    row = f[uid]
                    chosen = {benchmark.FROZEN:frozen[uid]["native"]}
                    chosen.update(("ours_"+s,row["pool"]["F"][k]) for s,k in row["selected"]["F"].items())
                    yield p,r["frame"]["suffix"],labels[uid]["box"],chosen,external[uid]
            values = list(pool.map(score_one,jobs(),chunksize=16))
            data[p] = [dict(uid=r["uid"],recording=r["recording"],**v) for r,v in zip(roster,values,strict=True)]
            with gzip.open(output/f"{p}.jsonl.gz", "wt", encoding="utf-8",compresslevel=4) as stream:
                for row in data[p]:
                    stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            print("Rescored same queries",p,len(values),flush=True)
    score = {kind:benchmark.aggregate(data,sources,kind) for kind in ("official","oriented")}
    paired = benchmark.paired(data,sources,20000)
    original = read(PARENT/"results.json")["metrics"]
    for kind,out in score.items():
        for s in (*PLATFORMS,"union"):
            assert out["per_platform"]["ours_"+s]==original[kind]["F"]["settings"][s]["per_platform"]
        for method in (*sources,benchmark.FROZEN):
            assert out["per_platform"][method]==previous[kind]["per_platform"][method]
        if model == "butd":
            for key in ("cross","six_direction_macro"):
                out[key]["butd_local_port"] = out[key].pop("3eed_matched")
    if model == "butd":
        paired["six_direction"]["butd_local_port"] = paired["six_direction"].pop("3eed_matched")
    result = dict(scores=score, paired=paired, assets=proofs, baseline=model,
                  f_release=digest(PARENT/"release-seal.json"), code=digest(Path(__file__)),
                  scored_files={p:digest(output/f"{p}.jsonl.gz") for p in PLATFORMS})
    write(output/"results.json",result)
    print(result["scores"]["official"]["six_direction_macro"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=("3eed","butd"), default="3eed")
    compare(parser.parse_args().baseline)
