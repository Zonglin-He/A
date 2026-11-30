"""Allow exact adjacent landmark and relation fragments without paraphrase matching."""
import json
import re

from read_landmarks import normalized, validate


def exact_adjacent(entry, expression):
    reading, cause = validate(entry, expression)
    if cause != "unverified text span" or not isinstance(entry, dict):
        return reading, cause
    landmark, clause = (entry.get(k) for k in ("landmark", "clause"))
    if not isinstance(landmark, str) or not isinstance(clause, str):
        return None, cause
    spans = [normalized(s) for s in (landmark, clause)]
    if not all(spans):
        return None, cause
    text = normalized(expression)
    for a, b in (spans, spans[::-1]):
        joined = re.search(r"\b" + re.escape(a) + r"(?:,\s*|\s+)" + re.escape(b) + r"\b", text)
        if joined is None:
            continue
        reading, reason = validate(entry | {"clause": joined.group()}, expression)
        if reading is not None:
            return reading, "adjacent exact span"
        return None, reason
    return None, cause


def parse_adjacent(raw, expressions):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", raw):
        try:
            values, _ = decoder.raw_decode(raw[match.start():])
        except ValueError:
            continue
        if isinstance(values, list) and len(values) == 2 and all(v is None or isinstance(v, dict) for v in values):
            return [exact_adjacent(e, t) for e, t in zip(values, expressions, strict=True)]
    return [(None, "invalid format")] * 2
