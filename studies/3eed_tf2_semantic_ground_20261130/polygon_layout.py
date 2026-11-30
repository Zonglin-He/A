"""Normalize unambiguous JSON coordinate layouts before polygon validation."""
import json

from ground_polygons import parse


def decode(raw):
    polygons, status = parse(raw)
    if status not in ("partial", "invalid_polygons"):
        return polygons, status
    doc = raw.strip()
    if doc.startswith("```") and doc.endswith("```"):
        doc = doc.split("\n", 1)[-1][:-3].strip()
    value = json.loads(doc)
    entries = value.get("ground_polygons") if isinstance(value, dict) else None
    if not isinstance(entries, list) or not entries:
        return polygons, status

    def is_point(x):
        return isinstance(x, list) and len(x) == 2 and all(type(y) is int for y in x)

    def points(x):
        if isinstance(x, list) and len(x) >= 6 and len(x) % 2 == 0 and all(type(y) is int for y in x):
            return [x[i:i+2] for i in range(0, len(x), 2)]
        return x

    if all(is_point(x) for x in entries):
        entries = [entries]
    elif all(type(x) is int for x in entries):
        entries = [points(entries)]
    else:
        entries = [points(x) for x in entries]
    return parse(json.dumps({"ground_polygons": entries}))
