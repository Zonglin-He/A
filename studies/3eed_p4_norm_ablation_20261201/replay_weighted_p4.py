"""Replay min–max studies against the weighted registry they were sealed with."""
import argparse
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from norm_ablation import BASE, HERE, OUT, P4, protocol


def replay(phase, workers):
    root = HERE.parents[1]
    active = root / "QWEN_P4_CANDIDATE.json"
    archived = root / "QWEN_P4_WEIGHTED_MINMAX_CANDIDATE.json"
    seal = BASE.read(OUT / "seal.json")
    assert BASE.digest(archived) == seal["protocol"]["registry"]
    original_read, original_digest = BASE.read, BASE.digest

    def resolve(path):
        return archived if Path(path).resolve() == active else path

    with patch.object(BASE, "read", lambda path: original_read(resolve(path))), \
         patch.object(BASE, "digest", lambda path: original_digest(resolve(path))):
        if phase == "check":
            assert not seal["labels_read"] and protocol() == seal["protocol"]
            assert all(BASE.digest(OUT / f"{platform}.predictions.json") == digest
                       for platform, digest in seal["payloads"].items())
            print("Archived weighted registry and all prediction hashes verified.")
            return
        scripts = {"audit": P4 / "audit_raw_box_failures.py", "render": P4 / "render_p4_component_case.py"}
        if phase in scripts:
            runpy.run_path(str(scripts[phase]), run_name="__main__")
        else:
            script = HERE / "norm_ablation.py"
            sys.argv = [str(script), phase, "--workers", str(workers)]
            runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("check", "build", "score", "audit", "render"))
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    replay(args.phase, args.workers)
