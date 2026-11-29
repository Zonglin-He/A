"""Registered single-query entry for the frozen Direct Physical Box Search."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import live_2d  # Bootstrap the same calibrated geometry dependencies used by the study.

_spec = spec_from_file_location("_3eed_direct_search", Path(__file__).with_name("search.py"))
_search = module_from_spec(_spec)
_spec.loader.exec_module(_search)


def predict(frame, replies):
    candidates, index, evidence = _search.search(frame, replies)
    return dict(box=candidates[index].tolist() if len(candidates) else None,
                readout=evidence["method"], candidates=len(candidates), score=evidence["score"],
                image_iou=evidence["si"], ray_score=evidence["sp"])
