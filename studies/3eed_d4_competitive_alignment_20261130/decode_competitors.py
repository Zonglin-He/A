"""Recover complete native coordinate arrays from a competitor readout."""
import json
from math import isfinite
import re

from read_competitors import CAP, quantize

NUMBER = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
QUARTET = r"\[\s*" + r"\s*,\s*".join([NUMBER] * 4) + r"\s*\]"
PLAIN = re.compile(QUARTET)
NAMED = re.compile(r'"bbox_2d"\s*:\s*(' + QUARTET + ')')


def decode(record, target):
    if record["status"] == "ok" or target is None:
        return record["boxes"], record["status"]
    raw = record.get("raw", "").strip()
    if raw.startswith("```json") and raw.endswith("```"):
        raw = raw[7:-3].strip()
    matches = NAMED.findall(raw)
    # Some native outputs start immediately with one or more coordinate arrays.
    if not matches and not re.sub(r"[\[\],\s]", "", PLAIN.sub("", raw)):
        matches = PLAIN.findall(raw)
    valid = []
    for part in matches:
        numbers = json.loads(part)
        box = quantize(numbers) if all(isfinite(v) and 0 <= v <= 1000 for v in numbers) else None
        if box is not None and box != target and box not in valid:
            valid.append(box)
    return (valid[:CAP], "recovered") if valid else (record["boxes"], record["status"])
