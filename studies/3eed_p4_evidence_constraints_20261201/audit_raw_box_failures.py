"""Count raw-box failures and render representative real 3EED frames locally."""
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

import numpy as np

from diagnose_minmax import BASE, HERE, OUT as DIAGNOSIS, PARENT, PLATFORMS, QP, archived, read_inputs, support_frame
from panels import install_scoring_geometry, targets

CANDIDATE = BASE.WORK / "runs/3eed-p4-pure-minmax-20261201"
OUT = BASE.WORK / "runs/3eed-p4-raw-box-failures-20261201"
DISPLAY = {"waymo": "Vehicle", "drone": "Drone", "quad": "Quadruped"}
SHIFT = .50
SMALL = .50
CASE_TYPES = ("偏了", "小了", "又偏又小")


def collect():
    root = HERE.parents[1]
    read = BASE.read
    registry = read(root / "QWEN_P4_CANDIDATE.json")
    reference = read(root / registry["previous_p4"]["file"])
    archived_digest = BASE.digest(root / registry["previous_p4"]["file"])
    assert archived_digest == registry["previous_p4"]["sha256"]
    assert BASE.digest(root / registry["evidence"]["ablation_results"]["file"]) == registry["evidence"]["ablation_results"]["sha256"]
    seals = {run: read(run / "seal.json") for run in (PARENT, DIAGNOSIS, CANDIDATE)}
    assert all(not seal["labels_read"] for seal in seals.values())
    assert seals[PARENT]["protocol"]["p4_registry"] == archived_digest
    assert seals[CANDIDATE]["protocol"]["frozen_p4"] == seals[DIAGNOSIS]["protocol"]["p4"] == archived_digest
    assert all(seals[run]["protocol"]["parent"] == BASE.digest(PARENT / "seal.json") for run in (DIAGNOSIS, CANDIDATE))
    assert reference["qwen_revision"] == registry["qwen_revision"]
    inputs, pins = read_inputs()
    assert seals[PARENT]["inputs"] == {p: pins[p] for p in PLATFORMS}
    install_scoring_geometry()
    rows = []
    for p in PLATFORMS:
        pred = f"{p}.predictions.json"
        assert all(BASE.digest(run / pred) == seal["payloads"][p] for run, seal in seals.items())
        src = archived(QP, pred, "predictions.seal.json", "payload")
        gt = targets(p, inputs[p])
        raw, new = read(PARENT / pred), read(CANDIDATE / pred)
        old_scores, new_scores = read(PARENT / f"{p}.scored.json"), read(CANDIDATE / f"{p}.scored.json")
        purity = read(DIAGNOSIS / f"{p}.scored.json")
        for item, u, v, a, b, q, support in zip(inputs[p], raw, new, old_scores, new_scores, purity, src, strict=True):
            uid = item["uid"]
            assert all(t["uid"] == uid for t in (u, v, a, b, q, support))
            if not u["fitted"]["raw_point_box"]:
                continue
            target = gt[uid]
            truth = np.array(target["box"][:7])
            raw_box = np.array(u["boxes"]["raw_point_box"])
            pred_box = v["boxes"]["pure_minmax"]
            diag = q["support_diagnostic"]
            assert u["support"] == support["support"] and diag is not None and (truth[3:6] > 0).all()

            def error(box):
                if box is None:
                    return None, None
                return float(np.linalg.norm(box[:3] - truth[:3])), float(np.prod(box[3:6] / truth[3:6]))

            delta, ratio = error(raw_box)
            p4_delta, p4_ratio = error(np.array(pred_box) if pred_box is not None else None)
            rows.append(dict(key=uid, platform=p, item=item, source=support, label=truth, raw=raw_box, p4=pred_box,
                center=delta, volume=ratio, p4_center=p4_delta, p4_volume=p4_ratio, recording=target["recording"],
                category=target["category"], points=u["support"], high_purity="ratios" in diag,
                purity=diag["fraction"], p4_oriented=b["oriented"]["pure_minmax"], raw_oriented=a["oriented"]["raw_point_box"]))
    assert len(rows) == 9447 and len({r["key"] for r in rows}) == len(rows)
    return rows, {run.name: BASE.digest(run / "seal.json") for run in seals}


def describe(rows):
    center = np.array([r["center"] for r in rows])
    volume = np.array([r["volume"] for r in rows])
    shifted, small = center > SHIFT, volume < SMALL
    return dict(n=len(rows), recordings=len({(r["platform"], r["recording"]) for r in rows}),
        center_gt_half_m=int(shifted.sum()), center_gt_one_m=int((center > 1.).sum()),
        volume_lt_half=int(small.sum()), volume_lt_three_quarters=int((volume < .75).sum()),
        both=int((shifted & small).sum()), either=int((shifted | small).sum()),
        median_center_m=float(np.median(center)), median_volume_ratio=float(np.median(volume)))


def alternatives(rows, kind):
    for r in rows:
        if (not r["high_purity"] or r["category"] != "car" or r["p4_center"] is None
                or r["p4_oriented"] - r["raw_oriented"] < .10):
            continue
        d, v, new_d, new_v = r["center"], r["volume"], r["p4_center"], r["p4_volume"]
        if kind == "偏了" and SHIFT < d and .75 <= v <= 1.30 and new_d < min(.65 * d, .65):
            fixed_yaw = abs(np.sin(r["raw"][-1] - r["p4"][-1])) < 1e-8
            close_to_label = abs(np.sin(r["raw"][-1] - r["label"][-1])) < np.sin(np.pi / 12)
            if fixed_yaw and close_to_label:
                yield r, abs(d - .65) + abs(np.log(v)) + new_d
        if kind == "小了" and d <= .40 and v < .35 and .65 <= new_v <= 1.35 and new_d < .50:
            yield r, d + v + abs(np.log(new_v))
        if kind == "又偏又小" and d > 1 and v < .50 and new_d < .6 * d and .45 <= new_v <= 1.55:
            yield r, abs(d - 1.35) + v + new_d


def select(rows):
    candidates = {k: sorted(alternatives(rows, k), key=lambda x: (x[1], sha256(x[0]["key"].encode()).digest()))
                  for k in CASE_TYPES}
    selected = []
    for platforms in permutations(PLATFORMS):
        pool = [[(r, v) for r, v in candidates[k] if r["platform"] == p][:8]
                for k, p in zip(CASE_TYPES, platforms, strict=True)]
        for combination in product(*pool):
            selected.append((sum(v for _, v in combination), [r for r, _ in combination]))
    if not selected:
        selected = [(sum(v for _, v in combo), [r for r, _ in combo])
                    for combo in product(*(v[:10] for v in candidates.values()))
                    if len({r["item"]["frame"]["rgb"] for r, _ in combo}) == len(CASE_TYPES)]
    assert selected, {k: len(v) for k, v in candidates.items()}
    return dict(zip(CASE_TYPES, min(selected, key=lambda x: x[0])[1], strict=True)), {k: len(v) for k, v in candidates.items()}


def render(sample):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from PIL import Image
    from scipy.spatial import ConvexHull
    from metrics import box_geometry
    from run_p3 import init_worker

    init_worker()
    regular = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    ink, border = "#143047", "#D9E2E9"
    points_color, raw_color, new_color = "#008578", "#DB4F28", "#2867B1"
    fig, grid = plt.subplots(len(sample), 3, figsize=(14.8, 10.1), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=.055, right=.985, bottom=.08, top=.86, hspace=.53, wspace=.28)
    fig.text(.055, .955, "激光只扫到一部分，直接圈点会怎样？", fontproperties=bold, fontsize=25, color=ink)
    fig.text(.055, .916, "3EED Val 真实查询  ·  每行同一物体  ·  右侧两图同一比例尺  ·  体积以标注框为 100%",
             fontproperties=regular, fontsize=12, color="#466478")

    def polygon(ax, points, color, dashed=False, fill=False):
        hull = points[ConvexHull(points).vertices]
        loop = np.vstack([hull, hull[0]])
        if fill:
            ax.fill(hull[:, 0], hull[:, 1], color=color, alpha=.08)
        ax.plot(*loop.T, color=color, lw=2.15, ls="--" if dashed else "-", zorder=4)

    for idx, (kind, r) in enumerate(sample.items()):
        frame = r["item"]["frame"]
        scene, world, ids = support_frame(r["item"], r["source"])
        center, _, axes, target = box_geometry(r["label"])
        raw = box_geometry(r["raw"])[3]
        complete = box_geometry(r["p4"])[3]
        support = (world[ids] - center) @ axes
        target, raw, complete = ((box - center) @ axes for box in (target, raw, complete))
        raw_d = (r["raw"][:3] - center) @ axes
        if kind == "偏了":
            dim = int(np.argmax(abs(raw_d)))
            other = 1 - dim if dim < 2 else int(np.argmax(r["label"][3:5]))
        else:
            span_ratio = np.ptp(raw, axis=0) / np.ptp(target, axis=0)
            dim = int(np.argmin(span_ratio))
            other = 1 - dim if dim < 2 else int(np.argmax(r["label"][3:5]))
            if kind == "又偏又小":
                remaining = np.where(np.arange(3) == dim, -1., abs(raw_d))
                other = int(np.argmax(remaining))
        dim, other = sorted((dim, other))
        coords = [dim, other]
        long = int(np.argmax(r["label"][3:5]))
        labels = {long: "沿车身", 1 - long: "车身横向", 2: "高度"}
        ax = grid[idx, 0]
        with Image.open(frame["rgb"]) as photo:
            rgb = np.array(photo.convert("RGB"))
        l, t, ri, b = scene.window
        x, y = (l + ri) / 2, (t + b) / 2
        w, h = max(ri - l, 24) * 1.85, max(b - t, 24) * 1.85
        w, h = max(w, 1.65 * h), max(h, w / 1.65)
        w, h = min(w, rgb.shape[1]), min(h, rgb.shape[0])
        left, top = int(np.clip(x - w / 2, 0, rgb.shape[1] - w)), int(np.clip(y - h / 2, 0, rgb.shape[0] - h))
        right, bottom = int(left + w), int(top + h)
        ax.imshow(rgb[top:bottom, left:right], extent=(left, right, bottom, top))
        ax.plot([l, ri, ri, l, l], [t, t, b, b, t], lw=1., color="#F5FFFB", alpha=.75, linestyle="--")
        pixel = scene.uv[ids]
        ax.scatter(*pixel.T, s=2.0, color="#41EAD0", alpha=.78, edgecolors="none")
        ax.set(xlim=(left,right), ylim=(bottom,top))
        ax.axis("off")
        ax.set_title(f"{kind}  ·  {DISPLAY[r['platform']]}", fontproperties=bold, loc="left", fontsize=13, color=ink, pad=7)
        panel_data = np.vstack((target, raw, complete, support))[:,coords]
        lo, hi = panel_data.min(0), panel_data.max(0)
        pad = np.maximum((hi - lo) * .12, .15)
        for j, (box, color, heading, center_dist, size_ratio) in enumerate(
                [(raw, raw_color, "直接圈住激光点", r["center"], r["volume"]),
                 (complete, new_color, "P4 补全后", r["p4_center"], r["p4_volume"])], start=1):
            ax = grid[idx, j]
            polygon(ax, box[:, coords], color, fill=True)
            polygon(ax, target[:, coords], ink, dashed=True)
            ax.scatter(*support[:,coords].T, s=4, color=points_color, alpha=.53, edgecolors="none", zorder=3)
            ax.scatter(*box[:,coords].mean(0), color=color, marker="+", s=45, linewidths=1.4, zorder=5)
            ax.scatter(0, 0, color=ink, marker="+", s=45, linewidths=1.4, zorder=5)
            ax.set(xlim=(lo[0]-pad[0], hi[0]+pad[0]), ylim=(lo[1]-pad[1], hi[1]+pad[1]), aspect="equal")
            ax.set_xlabel(labels[dim]+" (m)", fontproperties=regular, fontsize=9, color="#466478")
            ax.set_ylabel(labels[other]+" (m)", fontproperties=regular, fontsize=9, color="#466478")
            ax.tick_params(labelsize=8, colors="#466478", length=2)
            ax.grid(color=border, alpha=.7, lw=.6)
            for side in ax.spines.values():
                side.set_color(border)
            ax.set_title(f"{heading}  ·  偏 {center_dist:.2f} m  ·  体积 {size_ratio:.0%}",
                         fontproperties=bold, fontsize=11, color=ink, pad=9)
    legend = [Line2D([0], [0], ls="--", color=ink, lw=2, label="标注框"),
              Line2D([0], [0], color=raw_color, lw=2, label="原始点云框"),
              Line2D([0], [0], color=new_color, lw=2, label="P4 框"),
              Line2D([0], [0], color=points_color, ls="", marker="o", label="选中激光回波")]
    fig.legend(handles=legend, prop=regular, loc="lower center", ncol=4, bbox_to_anchor=(.52, .021), frameon=False)
    path = OUT / "real-3eed-raw-box-failures.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, seals = collect()
    by_platform = {p: describe([r for r in rows if r["platform"] == p]) for p in PLATFORMS}
    all_cases = describe(rows)
    clean = describe([r for r in rows if r["high_purity"]])
    print("All", all_cases, "High-purity", clean, flush=True)
    samples, counts = select(rows)
    fig = render(samples)
    cases = {label: {k: r[k] for k in ("platform", "points", "purity", "center", "volume", "p4_center", "p4_volume",
                                             "raw_oriented", "p4_oriented")}
             | {"query_sha256": sha256(r["key"].encode()).hexdigest()}
             for label, r in samples.items()}
    print("Cases", cases, flush=True)
    BASE.write(HERE / "raw-box-failure-counts.json", dict(seals=seals, thresholds={"shift_m": SHIFT, "max_small_volume_ratio": SMALL},
        all=all_cases, high_purity=clean, by_platform=by_platform, case_pool=counts, samples=cases,
        image_sha256=BASE.digest(fig)))


if __name__ == "__main__":
    main()
