"""Check both registered readers against the sealed extent experiment."""
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate_ablation import dev_jobs, mono_jobs, runtime
from source_banks import RUN, digest, read, write
from cache_mono import guard

NAMES = ("ExtentAttention1", "ExtentAnchor8")


def main():
    sys.addaudithook(guard)
    runtime()
    from run_qwen_3eed import LIGHT_REGISTRATION, PAPER_REGISTRATION, checked_file, registered_predictor

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    paths = (PAPER_REGISTRATION, LIGHT_REGISTRATION)
    methods = [read(p) for p in paths]
    readers = [registered_predictor(method) for method in methods]
    module = importlib.import_module("extent_attention_entry")
    report = {}
    source = RUN / "extent-followup"
    for scope, (jobs, _) in (("development", dev_jobs()), ("mono", mono_jobs())):
        cache = source / f"{scope}-predictions-private.json"
        seal = read(source / f"{scope}-seal.json")
        assert seal["payload"] == digest(cache) and not seal["labels_read"]
        rows = {row["uid"]: row for row in read(cache)}
        assert len(rows) == len(jobs)
        count = dict(queries=len(rows), exact_pools=0, expected_payload=seal["payload"],
                     exact_boxes=dict.fromkeys(NAMES, 0), replacements=dict.fromkeys(NAMES, 0),
                     singleton_boxes_differ=dict.fromkeys(NAMES, 0))
        views, packed = [], {}
        for case, row, _ in jobs:
            frame, replies = row["frame"], row["raw"]
            expected = rows[frame["uid"]]
            pool, evidence, base = module.extent_pool(frame, replies)
            assert pool == expected["pools"]["extent"], (scope, frame["uid"], "pool")
            if case is not None:
                assert base == case["base"]
            count["exact_pools"] += 1
            views.append((frame, replies, base))
            packed[frame["uid"]] = pool, evidence, base
        with patch.object(module, "extent_pool", side_effect=lambda f, r, b=None: packed[f["uid"]]):
            for name, reader in zip(NAMES, readers, strict=True):
                step = reader.batch_size
                for start in range(0, len(views), step):
                    batch = views[start:start+step]
                    for (frame, replies, base), output in zip(batch, reader.batch_predict(batch), strict=True):
                        uid = frame["uid"]
                        pool = packed[uid][0]
                        selected = rows[uid]["choices"][name]
                        assert output["box"] == pool[selected], (scope, uid, name)
                        assert output["verifier_replaced"] == (selected != 0)
                        assert output["verifier_candidates"] == len(pool)
                        count["replacements"][name] += selected != 0
                        count["exact_boxes"][name] += 1
                        alone = reader(frame, replies, baseline=base)
                        count["singleton_boxes_differ"][name] += alone["box"] != output["box"]
        report[scope] = count
        print(scope, count, flush=True)
    write(RUN / "promotion-replay.json", dict(
        registries={name: digest(path) for name, path in zip(NAMES, paths, strict=True)},
        weights={name: read(checked_file(m["method_lock"]))["checkpoint"]["sha256"]
                 for name, m in zip(NAMES, methods, strict=True)},
        labels_read=False, blind_replay=report,
    ))


if __name__ == "__main__":
    main()
