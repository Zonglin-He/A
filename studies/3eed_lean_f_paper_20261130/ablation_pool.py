"""Use the frozen F pool and the existing matched extent-perturbation protocol."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

STUDIES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIES/"3eed_lean_depth_fallback_20261130"))
from candidate_entry import pool as candidate_pool
import matched
from variants import CAP, FACTORS, IndependentRanker, first_hit_changes, fixed_scale


def controls(frame, replies, *, audit=False):
    import lean
    from extent_core import box_key

    hypotheses, project = lean.hypotheses, lean.project
    entries, first, current = {}, None, None

    def record_projection(*args):
        nonlocal current
        current = project(*args)
        return current

    def record_family(reference, support, selection, held, prior, transform, stats):
        nonlocal first, current
        current = None
        family = list(hypotheses(reference, support, selection, held, prior, transform, stats))
        if first is None:
            first = reference
            if current is not None and current.interval is not None:
                projected = current.project(prior)
                first = next((b for b in family if np.array_equal(b, projected)), reference)
        entries[box_key(reference)] = None
        for index, box in enumerate(family[1:]):
            entries.setdefault(box_key(box), (index, reference, current, selection, held, transform))
        yield from family

    with patch.object(lean, "hypotheses", record_family), patch.object(lean, "project", record_projection):
        exact, case, route, _ = candidate_pool(frame, replies, depth_fallback=True, audit=audit)
    if first is None:
        assert len(exact) == 1
        return exact, exact, exact, case, route, {}

    used = {key for key, val in entries.items() if val is None}
    ordinary = []
    counts = Counter(references=len(used), equivalent_slots=len(exact))
    # Resolve same-geometry collisions without dropping a slot or using annotations.
    extra = tuple(np.linspace(.80, .90, 24)) + tuple(np.linspace(1.10, 1.20, 24))
    for coords in exact:
        slot = entries[box_key(coords)]
        if slot is None:
            ordinary.append(coords)
            continue
        rank, reference, projection, selection, held, transform = slot
        factors = (FACTORS[rank], FACTORS[1-rank], .925, 1.075, *extra)
        for position, factor in enumerate(factors):
            other = fixed_scale(reference, projection.interval.mode, factor)
            key = box_key(other)
            if key not in used:
                used.add(key)
                break
        else:
            raise RuntimeError("No distinct fixed-scale candidate for the protected slot")
        counts["perturbed_slots"] += 1
        counts["collision_fallbacks"] += int(position > 0)
        counts["expanded_collision_fallbacks"] += int(position >= 4)
        ordinary.append(other.tolist())
        if audit:
            for name, rays in (("selection", selection), ("audit", held)):
                if not len(rays):
                    continue
                depth = lean.live.first_depth
                origin = projection.depth if name == "selection" else depth(reference, rays, transform)
                counts[f"{name}_rays"] += len(rays)
                counts[f"{name}_equivalent_changes"] += first_hit_changes(origin, depth(np.asarray(coords), rays, transform))
                counts[f"{name}_ordinary_changes"] += first_hit_changes(origin, depth(other, rays, transform))
    assert len(used) == len(exact) == len(ordinary) <= CAP
    assert counts["selection_equivalent_changes"] == 0
    return exact, ordinary, [first.tolist()], case, route, dict(counts)


def source_worker(job):
    def ordinary(frame, replies):
        _, boxes, _, case, route, _ = controls(frame, replies)
        return boxes, case, {"readout": route}

    with patch("extent_attention_entry.extent_pool", ordinary):
        return {"ordinary": matched.archive.train_case(job)}


def val_worker(job):
    from extent_core import describe_pool

    row, replies = job
    original, ordinary, single, case, route, counts = controls(row["frame"], replies, audit=True)
    nodes, edges, valid = matched.archive.empty()
    n = len(ordinary)
    assert n == len(original) <= len(valid) and len(single) == 1
    valid[:n] = True
    if n > 1:
        nodes[:n], edges[:n, :n] = describe_pool(case, ordinary, False)
    return {"ordinary": [(dict(boxes=ordinary, equivalent=original, single=single, route=route,
                             counts=counts), (nodes,edges,valid))]}


def self_attention_factory():
    from torch import nn
    from verifier import HEADS, WIDTH
    from extent_core import ExtentRanker

    class SelfAttention(ExtentRanker):
        def __init__(self):
            super().__init__()
            del self.layers[0].edge_bias
            del self.layers[0].edge_value

        def forward(self, nodes, edges, valid):
            layer = self.layers[0]
            x = self.embedding(nodes)
            n, k, _ = x.shape
            q, key, v = [t.reshape(n, k, HEADS, WIDTH//HEADS).transpose(1, 2)
                         for t in layer.qkv(layer.norm(x)).chunk(3, dim=-1)]
            logits = q @ key.transpose(-1, -2) * (WIDTH//HEADS)**-.5
            weights = layer.dropout(logits.masked_fill(~valid[:, None, None, :], -1.e4).softmax(-1))
            update = (weights @ v).transpose(1, 2).reshape(n, k, WIDTH)
            x = x + layer.dropout(layer.out(update))
            x = x + layer.dropout(layer.ff(x))
            return self.rank(self.final(x.masked_fill(~valid[..., None], 0.))).squeeze(-1)
    return SelfAttention


def model_factories():
    from extent_core import ExtentRanker

    return dict(ordinary_rel=ExtentRanker, equivalent_mlp=IndependentRanker,
                ordinary_mlp=IndependentRanker, equivalent_self=self_attention_factory())
