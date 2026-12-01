"""Use the archived registry when checking a study sealed against quantile P4."""
import argparse
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from p4_minmax_predict import HERE
from run_p3 import BASE

SCRIPTS = ("experiment.py", "diagnose_minmax.py", "pure_minmax.py")


def replay(script, phase, workers):
    active = HERE.parents[1] / "QWEN_P4_CANDIDATE.json"
    archived = HERE.parents[1] / "QWEN_P4_QUANTILE_CANDIDATE.json"
    original_read, original_digest = BASE.read, BASE.digest

    def resolve(path):
        return archived if Path(path).resolve() == active else path

    with patch.object(BASE, "read", lambda path: original_read(resolve(path))), \
         patch.object(BASE, "digest", lambda path: original_digest(resolve(path))):
        if phase == "check":
            study = runpy.run_path(str(HERE / script))
            seal = BASE.read(study["OUT"] / "seal.json")
            assert not seal["labels_read"] and study["protocol"]() == seal["protocol"]
            for name, digest in seal["payloads"].items():
                assert BASE.digest(study["OUT"] / f"{name}.predictions.json") == digest
            print(f"{script}: archived registry and sealed predictions verified")
        else:
            sys.argv = [str(HERE / script), phase, "--workers", str(workers)]
            runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=SCRIPTS)
    parser.add_argument("phase", choices=("check", "build", "score"))
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    replay(a.study, a.phase, a.workers)
