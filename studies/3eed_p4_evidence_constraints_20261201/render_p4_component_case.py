"""Render the actual Drone case with both soft terms removed one at a time."""
from hashlib import sha256

import numpy as np

from audit_raw_box_failures import BASE, HERE, OUT, collect, support_frame
from constraint_variants import P4_ARMS, bounded, box_from_faces, fit, objectives, stack
from p4_minmax_predict import minmax_problem
from run_p3 import init_worker


def case_boxes():
    chosen = BASE.read(HERE / "raw-box-failure-counts.json")["samples"]["又偏又小"]
    rows, _ = collect()
    case, = [r for r in rows if sha256(r["key"].encode()).hexdigest() == chosen["query_sha256"]]
    init_worker()
    scene, world, ids = support_frame(case["item"], case["source"])
    assert case["platform"] == "drone" and len(ids) == chosen["points"]
    yaw = case["p4"][-1]
    problem = minmax_problem(scene, world[ids], scene.rays[ids], yaw)
    terms = objectives(problem, scene.prior)
    lo, hi = problem[4:6]

    def solve(selected):
        a, b = stack(selected)
        faces = bounded(a, b, lo, hi)
        assert faces is not None and np.all(faces >= lo - 1e-8) and np.all(faces <= hi + 1e-8)
        box = box_from_faces(faces, problem)
        assert box is not None
        return box

    result, _ = fit(problem, scene.prior, P4_ARMS["joint_two"])
    assert result[0].tolist() == case["p4"]
    boxes = {
        "直接圈住激光点": box_from_faces(problem[3].T.ravel(), problem),
        "包住点 ＋ 看照片": solve((terms["center"], terms["image"])),
        "包住点 ＋ 用尺寸": solve((terms["size"], terms["center"])),
        "P4 · 两种线索一起用": case["p4"],
    }
    assert all(box is not None and box[-1] == yaw for box in boxes.values())
    return case, scene, world[ids], scene.uv[ids], boxes


def render():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as effects
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from PIL import Image
    from scipy.spatial import ConvexHull

    case, scene, points, pixels, boxes = case_boxes()
    from metrics import box_geometry
    regular = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    with Image.open(case["item"]["frame"]["rgb"]) as source:
        rgb = np.array(source.convert("RGB"))
    camera, _, distortion, _ = scene.spec.validated()
    assert not np.any(distortion)
    _, _, _, truth_corners = box_geometry(case["label"])
    origin, half, axes, _ = box_geometry(case["label"])
    horizontal = int(np.argmax(half[:2]))
    dims = [horizontal, 1 - horizontal]
    corners = {name: box_geometry(box)[3] for name, box in boxes.items()}

    def image_rect(vertices):
        cam = vertices @ scene.transform[:3, :3].T + scene.transform[:3, 3]
        assert np.min(cam[:, 2]) > 0
        pixels = cam @ camera.T
        uv = pixels[:, :2] / pixels[:, 2:3]
        return np.r_[uv.min(0), uv.max(0)]

    image_rects = {name: image_rect(v) for name, v in corners.items()}
    roi = scene.window
    all_rects = np.vstack((roi, *image_rects.values()))
    lo = all_rects[:, :2].min(0)
    hi = all_rects[:, 2:].max(0)
    size = hi - lo
    center = (lo + hi) / 2
    w, h = max(size[0] * 1.22, size[1] * 1.28 * 1.42), max(size[1] * 1.28, size[0] * 1.22 / 1.42)
    w, h = min(w, rgb.shape[1]), min(h, rgb.shape[0])
    x1, y1 = (int(v) for v in np.clip(center - np.array([w, h]) / 2, 0, [rgb.shape[1] - w, rgb.shape[0] - h]))
    x2, y2 = int(x1 + w), int(y1 + h)

    def overhead(x):
        return ((x - origin) @ axes)[..., dims]

    local_points = overhead(points)
    local_truth = overhead(truth_corners)
    local_boxes = {name: overhead(v) for name, v in corners.items()}
    all_xy = np.vstack((local_points, local_truth, *local_boxes.values()))
    low, high = all_xy.min(0) - .23, all_xy.max(0) + .23
    navy, muted, green, pale = "#153249", "#456275", "#007A72", "#DBE6ED"
    colors = ("#C84426", "#8053B9", "#B06212", "#2167B2")
    captions = ("只围住扫到的那一小块", "照片里贴得近，三维框仍小", "大小接近了，位置仍偏", "同时利用位置和大小线索")
    fig, grid = plt.subplots(2, 4, figsize=(15.2, 7.3), dpi=155, gridspec_kw={"height_ratios": (1, 1)})
    fig.subplots_adjust(left=.07, right=.98, top=.755, bottom=.15, hspace=.29, wspace=.16)
    fig.patch.set_facecolor("white")
    fig.text(.07, .944, "同一辆车，四种画框方式", fontproperties=bold, fontsize=27, color=navy)
    fig.text(.07, .895, "3EED 无人机实拍  ·  四列共用 67 个激光点和同一个朝向  ·  体积以标注框为 100%",
             fontproperties=regular, fontsize=12, color=muted)
    fig.text(.029, .665, "投回照片", rotation=90, va="center", fontproperties=bold, fontsize=12, color=navy)
    fig.text(.029, .305, "俯视 · 横向（米）", rotation=90, va="center", fontproperties=bold, fontsize=11, color=navy)

    def draw_rect(ax, rect, color, dashed):
        l, t, r, b = rect
        line, = ax.plot([l, r, r, l, l], [t, t, b, b, t], lw=1.95, ls="--" if dashed else "-", color=color)
        line.set_path_effects([effects.Stroke(linewidth=3.4, foreground="#152635", alpha=.8), effects.Normal()])

    def draw_hull(ax, vertices, color, dashed):
        hull = vertices[ConvexHull(vertices).vertices]
        if not dashed:
            ax.fill(*hull.T, color=color, alpha=.085, zorder=1)
        loop = np.vstack((hull, hull[0]))
        ax.plot(*loop.T, color=color, lw=1.8, ls="--" if dashed else "-", zorder=3)

    metrics = {}
    for i, ((name, box), color, subtitle) in enumerate(zip(boxes.items(), colors, captions, strict=True)):
        delta = float(np.linalg.norm(np.subtract(box[:3], origin)))
        volume = float(np.prod(np.asarray(box[3:6]) / (2 * half)))
        metrics[name] = dict(center_m=delta, volume_ratio=volume, projected_rect=image_rects[name].tolist())
        ax = grid[0, i]
        ax.imshow(rgb[y1:y2, x1:x2], extent=(x1, x2, y2, y1))
        draw_rect(ax, roi, "white", True)
        draw_rect(ax, image_rects[name], color, False)
        ax.scatter(*pixels.T, s=8, color="#45E6C7", edgecolors="none", alpha=.84)
        ax.set(xlim=(x1, x2), ylim=(y2, y1))
        ax.axis("off")
        ax.set_title(name, fontproperties=bold, fontsize=13, color=color, pad=16)
        ax = grid[1, i]
        draw_hull(ax, local_truth, navy, True)
        draw_hull(ax, local_boxes[name], color, False)
        ax.scatter(*local_points.T, s=8, color=green, edgecolors="none", alpha=.68, zorder=4)
        actual_center = overhead(box[:3])
        ax.plot([0, actual_center[0]], [0, actual_center[1]], ls=":", color=muted, lw=1.1, zorder=4)
        ax.scatter(0, 0, color=navy, marker="+", s=75, linewidths=1.8, zorder=5)
        ax.scatter(*actual_center, color=color, marker="x", s=43, linewidths=1.6, zorder=5)
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
        ax.grid(color=pale, lw=.6)
        ax.tick_params(labelsize=8, colors=muted, length=2)
        for spine in ax.spines.values():
            spine.set_color(pale)
        ax.set_xlabel("沿车身（米）", fontproperties=regular, color=muted, fontsize=9)
        ax.set_title(f"中心偏 {delta:.2f} 米  ·  体积 {volume:.0%}", fontproperties=bold, fontsize=11, color=navy, pad=8)
        ax.text(.5, -.37, subtitle, transform=ax.transAxes, ha="center", fontproperties=regular, fontsize=10, color=navy)
    legend = [Line2D([0], [0], color=navy, lw=2, ls="--", label="俯视图虚线为标注框"),
              Line2D([0], [0], color=green, ls="", marker="o", label="激光点"),
              Line2D([0], [0], color=navy, ls="", marker="+", label="标注中心"),
              Line2D([0], [0], color=muted, ls="", marker="x", label="预测中心")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.535, .029), frameon=False, ncol=4, prop=regular)
    fig.text(.07, .826, "照片中的白色虚线为固定的二维目标框，彩色实线为当前三维框投回照片后的外框。",
             fontproperties=regular, fontsize=10, color=muted)
    out = OUT / "p4-drone-four-ways.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    BASE.write(OUT / "p4-drone-four-ways.json", dict(query_sha256=sha256(case["key"].encode()).hexdigest(),
        selected_returns=len(points), yaw=boxes["P4 · 两种线索一起用"][-1], metrics=metrics, image_sha256=BASE.digest(out)))
    print(out)
    print({name: (m["center_m"], m["volume_ratio"]) for name, m in metrics.items()})


if __name__ == "__main__":
    render()
