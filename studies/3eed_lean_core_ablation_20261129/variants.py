"""Match perturbation candidates to Lean candidate slots and expose a single-box comparator."""
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from torch import nn

KEY = "n5g20"
FACTORS = (.85, 1.15)
CAP = 18


class IndependentRanker(nn.Module):
    def __init__(self):
        super().__init__()
        from extent_core import DROP

        self.score = nn.Sequential(
            nn.LayerNorm(14),
            nn.Linear(14, 304), nn.GELU(), nn.Dropout(DROP),
            nn.Linear(304, 273), nn.GELU(), nn.Dropout(DROP),
            nn.Linear(273, 263), nn.GELU(), nn.Dropout(DROP),
            nn.LayerNorm(263), nn.Linear(263, 1),
        )

    def forward(self, nodes, edges, valid):
        return self.score(nodes).squeeze(-1)


def first_hit_changes(before, after):
    a, b = before > 0, after > 0
    return int(((a != b) | (a & b & (abs(after-before) > 1.e-8))).sum())


def fixed_scale(reference, mode, factor):
    from physical_readout import axes

    span = reference[3:6] * factor
    box = reference.copy()
    box[:3] += axes(box[6]) @ (mode * (span-reference[3:6]) / 2.)
    box[3:6] = span
    return box


def pools(frame, replies, *, audit=False):
    import lean
    from extent_core import box_key
    from param_calibration import pool

    if replies is None:
        empty = [None]
        return empty, empty, empty, None, "missing_input", {}
    hypotheses, project = lean.hypotheses, lean.project
    slots = {}
    first = None
    current = None

    def observe(*args):
        nonlocal current
        current = project(*args)
        return current

    def collect(reference, support, selection, held, prior, transform, stats):
        nonlocal first, current
        current = None
        group = list(hypotheses(reference, support, selection, held, prior, transform, stats))
        if first is None:
            first = reference
            if current is not None and current.interval is not None:
                prior_box = current.project(prior)
                # The original routine may fall back after the first-hit check.
                first = next((b for b in group if np.array_equal(b, prior_box)), reference)
        slots[box_key(reference)] = None
        for i, box in enumerate(group[1:]):
            slots.setdefault(box_key(box), (i, reference, current, selection, held, transform))
        yield from group

    with ExitStack() as stack:
        stack.enter_context(patch.object(lean, "hypotheses", collect))
        stack.enter_context(patch.object(lean, "project", observe))
        equivalent, context, meta, _ = pool(frame, replies, KEY, audit=audit)
    if first is None:
        assert len(equivalent) == 1
        return equivalent, equivalent, equivalent, context, meta["readout"], {}

    used = {key for key, slot in slots.items() if slot is None}
    ordinary = []
    counts = Counter(references=len(used), equivalent_slots=len(equivalent))
    for coords in equivalent:
        slot = slots[box_key(coords)]
        if slot is None:
            ordinary.append(coords)
            continue
        rank, reference, projection, selection, held, transform = slot
        factors = FACTORS[rank], FACTORS[1-rank], .925, 1.075
        for factor in factors:
            other = fixed_scale(reference, projection.interval.mode, factor)
            key = box_key(other)
            if key not in used:
                used.add(key)
                break
        else:
            raise RuntimeError("all fixed-scale diagnostics collide in the matched candidate pool")
        counts["perturbed_slots"] += 1
        counts["collision_fallbacks"] += int(factor != factors[0])
        ordinary.append(other.tolist())
        if audit:
            for name, rays in (("selection", selection), ("audit", held)):
                if not len(rays):
                    continue
                live = lean.live
                before = projection.depth if name == "selection" else live.first_depth(reference, rays, transform)
                counts[f"{name}_rays"] += len(rays)
                counts[f"{name}_equivalent_changes"] += first_hit_changes(
                    before, live.first_depth(np.asarray(coords), rays, transform))
                counts[f"{name}_ordinary_changes"] += first_hit_changes(before, live.first_depth(other, rays, transform))
    assert len(used) == len(equivalent) == len(ordinary) <= CAP
    assert counts["selection_equivalent_changes"] == 0
    return equivalent, ordinary, [first.tolist()], context, meta["readout"], dict(counts)
