"""Replay a stratified sample from sealed Val predictions through the live entries."""
from collections import Counter
from functools import partial
from pathlib import Path
import sys

from fallback_study import PLATFORMS, RUN, TABLE, blind, checkpoint_path, checkpoints, configure_features, digest, lock, read, write


def verify():
    sys.addaudithook(blind)
    configure_features(False)
    from candidate_entry import pool, predict
    from qwen_cache import get_replies, input_key
    from run_qwen_3eed import ROOT, registered_predictor

    registration = ROOT/"QWEN_PAPER_CANDIDATE.json"
    original = registered_predictor(read(registration))
    pins = lock()
    checkpoints(pins)
    fallback = partial(predict, checkpoint=str(checkpoint_path("union")), depth_fallback=True)
    parts = tuple(f"{p}-val" for p in PLATFORMS)
    cache, _ = get_replies(parts)
    release = read(RUN/"release-seal.json")
    assert release["lock"] == digest(RUN/"lock.json")
    count = {}
    for platform, part in zip(PLATFORMS, parts, strict=True):
        roster = TABLE/"inputs"/f"{part}.json"
        inventory = read(TABLE/"inventory.json")
        assert digest(roster) == inventory["inputs"][part]
        inputs = {r["uid"]:r for r in read(roster)}
        data = RUN/"predictions"/f"{platform}.json"
        seal = data.with_suffix(".seal.json")
        assert digest(seal) == release["predictions"][platform] and read(seal)["payload"] == digest(data)
        remaining = Counter(physical=4, depth_recovery=4, qwen_fallback=4, missing_input=4, missing_3d=4)
        count[platform] = Counter()
        for r in read(data):
            route = r["routes"]["F"]
            if not remaining[route]:
                continue
            remaining[route] -= 1
            row = inputs[r["uid"]]
            frame = row["frame"]
            replies = None if row["missing"] else cache[input_key(frame)]
            for arm, reader in (("D", original), ("F", fallback)):
                actual = reader(frame, replies)
                selected = r["selected"][arm]["union"]
                wanted = dict(box=r["pool"][arm][selected], candidate_count=len(r["pool"][arm]),
                              selected=selected, readout=r["routes"][arm])
                assert actual == wanted, (platform, r["uid"], arm)
                boxes, _, witnessed_route, _ = pool(frame, replies, depth_fallback=arm == "F", audit=True)
                assert boxes == r["pool"][arm] and witnessed_route == wanted["readout"]
            count[platform][route] += 1
    assert all(count[p]["physical"] == count[p]["depth_recovery"] == 4 for p in PLATFORMS)
    report = dict(registration=digest(registration), prediction_release=digest(RUN/"release-seal.json"),
                  result="exact boxes, pool order, selected index and route", cases=count,
                  arms=["D", "F"], total=sum(sum(x.values()) for x in count.values()))
    write(RUN/"entry-replay.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    verify()
