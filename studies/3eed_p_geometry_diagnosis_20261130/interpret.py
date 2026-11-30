"""Extract the top-anchor mechanism and equal-yaw support contrasts from sealed rows."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from face_groups import CACHE
from run_p_diagnosis import BASE, HERE, PLATFORMS, RUN


def trace(rows, scored, followup):
    output = []
    for r, s, a in zip(rows, scored, followup, strict=True):
        assert r["uid"] == s["uid"] == a["uid"]
        if "no top anchor" not in a["edited"]:
            continue
        assert 5 in r["rows"] and r["supported"]
        box, changed = (source["boxes"][name] for source, name in ((r, "P"), (a, "no top anchor")))
        upper = box[2] + box[5] / 2.
        gt_upper = upper - s["errors"]["P"]["face"][5]
        output.append((r["point_span"][2][1] - gt_upper, upper - gt_upper,
                       changed[2] + changed[5] / 2. - gt_upper))
    return output


def describe(group):
    a = np.asarray(group)
    return dict(n=len(a), median_signed_m=np.median(a, axis=0).tolist(),
                median_absolute_m=np.median(abs(a), axis=0).tolist(),
                raw_top_more_than_5cm_below=int(np.count_nonzero(a[:, 0] < -.05)))


def support_yaw_contrasts(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["recording"]].append(i)
    blocks = list(groups.values())
    counts = np.asarray([len(b) for b in blocks])
    samples = np.random.default_rng(20261130).integers(len(blocks), size=(5000, len(blocks)))
    actual, old_yaw, new_support, old_p, p = (np.asarray([r["oriented"][k] for r in rows])
        for k in ("Lite-B", "old-support Lite-B", "same-support Lite-B", "old-support P", "P"))
    out = {}
    for name, delta in {
        "Lite yaw recovery": actual - old_yaw,
        "Lite old minus new support": old_yaw - new_support,
        "P old minus new support": old_p - p,
        "support and backend interaction": (old_yaw - new_support) - (old_p - p),
    }.items():
        totals = np.asarray([delta[b].sum() for b in blocks])
        distribution = totals[samples].sum(1) / counts[samples].sum(1)
        out[name] = dict(pp=100 * float(delta.mean()), ci95=(100 * np.quantile(distribution, [.025, .975])).tolist())
    return out


def main():
    base = BASE.read(RUN / "seal.json")
    follow = BASE.read(CACHE / "seal.json")
    assert not base["labels_read"] and not follow["labels_read"]
    values = {}
    for panel in base["panels"]:
        name = f"{panel}.predictions.json"
        assert base["panels"][panel]["payload"] == BASE.digest(RUN / name)
        assert follow["panels"][panel] == BASE.digest(CACHE / name)
        values[panel] = trace(BASE.read(RUN / name), BASE.read(RUN / f"{panel}.scored.json"), BASE.read(CACHE / name))
    values["3EED"] = [v for panel in PLATFORMS for v in values[panel]]
    values["Mono3DRefer"] = values["mono-test"] + values["mono-train"]
    BASE.write(HERE / "geometry-trace.json", dict(code=BASE.digest(Path(__file__)),
        source=BASE.digest(RUN / "seal.json"), followup=BASE.digest(CACHE / "seal.json"),
        top_trace_columns=["raw top anchor", "P top face", "no-top fitted face"],
        top_rows={p: describe(v) for p, v in values.items()},
        kitti_contrasts=support_yaw_contrasts(BASE.read(RUN / "kitti.scored.json"))))


if __name__ == "__main__":
    main()
