"""Check the normal paper runner with real sealed replies and four F checkpoints."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO.parent
RUN = WORK/"runs/3eed-lean-f-paper-20261130"
PARENT = WORK/"runs/3eed-lean-depth-fallback-20261130"
TABLE = WORK/"runs/3eed-table2-extent-20261129"
sys.path[:0] = [str(REPO/"tools/3eed_recovery"),str(HERE.parent/"3eed_table2_extent_20261129")]
import run_qwen_3eed as runner


def predict_checks():
    runner.source_paths(WORK/"assets/upstream-3eed")
    from qwen_cache import get_replies, input_key
    import run_original_schedule as qwen

    release = runner.read(PARENT/"release-seal.json")
    chosen = {}
    for p in runner.PLATFORMS:
        pred = PARENT/"predictions"/f"{p}.json"
        stamp = pred.with_suffix(".seal.json")
        assert release["predictions"][p]==runner.digest(stamp) and runner.read(stamp)["payload"]==runner.digest(pred)
        roster = {r["uid"]:r for r in runner.read(TABLE/"inputs"/f"{p}-val.json")}
        by_route = {}
        for item in runner.read(pred):
            route = item["routes"]["F"]
            if route in ("physical","depth_recovery") and route not in by_route:
                by_route[route] = item, roster[item["uid"]]
        assert len(by_route)==2
        chosen.update((a["uid"],(a,r)) for a,r in by_route.values())
    work = RUN/"registration-replay"
    work.mkdir()
    manifest = work/"inputs.json"
    rows = [{k:r["frame"][k] for k in runner.INPUT_FIELDS} for _,r in chosen.values()]
    runner.publish(manifest, rows)
    cache, _ = get_replies(tuple(f"{p}-val" for p in runner.PLATFORMS))
    replies = {uid:cache[input_key(r["frame"])] for uid,(_,r) in chosen.items()}
    registration = runner.read(runner.FINAL_PAPER_REGISTRATION)
    assert runner.PREDICTION_REGISTRATIONS["paper"] == runner.FINAL_PAPER_REGISTRATION
    receipt = {}
    for s in (*runner.PLATFORMS,"union"):
        output = work/s
        args = SimpleNamespace(manifest=manifest, output=output, method="paper", model_dir=None,
                               verifier_weights=None, verifier_source=None if s=="union" else s)
        with patch.object(qwen,"load_model",return_value=(None,None,None)), \
             patch.object(qwen,"predict",side_effect=lambda p,m,l,jobs:[replies[f["uid"]][task] for f,task in jobs]):
            runner.predict(args)
        seal = runner.read(output/"seal.json")
        lock = runner.read(runner.checked_file(registration["method_lock"]))
        assert seal["method_sha256"]==runner.digest(runner.FINAL_PAPER_REGISTRATION)
        assert seal["verifier_checkpoint_sha256"]==lock["source_checkpoints"][s]["sha256"]
        assert seal["predictions_sha256"]==runner.digest(output/"predictions.json") and not seal["target_labels_read"]
        for row in runner.read(output/"predictions.json"):
            a,_ = chosen[row["uid"]]
            box = row["predictions"][registration["method"]]
            idx = a["selected"]["F"][s]
            assert box==dict(box=a["pool"]["F"][idx],selected=idx,candidate_count=len(a["pool"]["F"]),readout=a["routes"]["F"])
        receipt[s] = runner.digest(output/"seal.json")
    labels = [dict(uid=uid,metadata=str(Path(r["frame"]["rgb"]).parent/"meta_info.json"),slot=r["slot"])
              for uid,(_,r) in chosen.items()]
    runner.publish(work/"offline-label-paths.json", labels)
    runner.publish(work/"prediction-replay.json",dict(n=len(rows),seals=receipt,exact_across_sources=True,
                                                        verified=['physical','depth_recovery']))


def score_checks():
    runner.source_paths(WORK/"assets/upstream-3eed")
    work = RUN/"registration-replay"
    prior = runner.read(work/"prediction-replay.json")
    sizes = {}
    for s,expected in prior["seals"].items():
        path = work/s/"seal.json"
        assert runner.digest(path)==expected
        output = path.with_name("scored.json")
        runner.score(SimpleNamespace(run=path.parent,output=output,manifest=work/"inputs.json",
                                     dataset=WORK/"assets/data/3eed_dataset",labels=work/"offline-label-paths.json"))
        sizes[s] = runner.read(output)["n"]
    assert set(sizes.values())=={prior["n"]}
    runner.publish(RUN/"final-entry-replay.json",dict(registration=runner.digest(runner.FINAL_PAPER_REGISTRATION),
         predict=prior,offline_runner_scores=sizes,runner_code=runner.digest(Path(runner.__file__))))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("predict","score"))
    {"predict":predict_checks,"score":score_checks}[cli.parse_args().phase]()
