"""Export the aggregate paired comparison and the public reproducibility receipts."""
from math import fsum
from pathlib import Path

from run import RUN, analysis_pin, base, locked, vision_cache

HERE = Path(__file__).resolve().parent
NAMES = dict(waymo="Vehicle", drone="Drone", quad="Quadruped")
METRICS = ("acc25", "acc50", "miou")


def fmt(row):
    return " / ".join(f"{row[m]:.2f}" for m in METRICS)


def ci(baseline, tested, values):
    return " / ".join(f"{(tested[m] - baseline[m]):+.2f} [{values[m][0]:+.2f}, {values[m][1]:+.2f}]"
                      for m in METRICS)


def performance(result):
    out = []
    for kind, title in (("official", "官方 3EED"), ("oriented", "有向三维 IoU")):
        r = result["metrics"][kind]
        out += [f"### {title}", "",
                "| 平台 | 查询数 | D2 | D3 | D3 − D2（百分点，95% CI） |",
                "| --- | ---: | ---: | ---: | --- |"]
        for p, n in result["n"].items():
            baseline, tested = (r["platform"][a][p] for a in ("D2", "D3"))
            out.append(f"| {NAMES[p]} | {n:,} | {fmt(baseline)} | {fmt(tested)} | {ci(baseline, tested, r['paired']['platform'][p])} |")
        for key, name in (("pooled", "查询加权"), ("macro", "平台等权")):
            out.append(f"| {name} | {sum(result['n'].values()):,} | {fmt(r[key]['D2'])} | "
                       f"{fmt(r[key]['D3'])} | {ci(r[key]['D2'], r[key]['D3'], r['paired'][key])} |")
        out.append("")
    return out


def audit_table(result):
    out = ["| 平台 | 有效图像 | 平均 Patch 掩码面积 | 删除的窗内回波 | 至少删除一个回波的查询 | 深度窗成功 D2 → D3 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for p, row in result["counts"].items():
        a = row["d2_routes"].get("depth_only", 0)
        b = row["routes"].get("depth_only", 0)
        out.append(f"| {NAMES[p]} | {row['unique_images']:,} | {row['mean_patch_fraction']:.2%} | "
                   f"{row['removed']:,}/{row['checked']:,} ({row['removed']/row['checked']:.2%}) | "
                   f"{row['queries_removed']:,} | {a:,} → {b:,} |")
    return out


def export():
    plan = locked()
    _, vision = vision_cache(plan)
    result = base.read(RUN / "results.json")
    seal = base.read(RUN / "release-seal.json")
    assert seal["result"] == base.digest(RUN / "results.json")
    assert seal["plan"] == base.digest(RUN / "plan.json") and seal["vision"] == vision
    assert seal["analysis"] == analysis_pin(vision)
    summary = result["metrics"]["official"]["paired"]["pooled"]["miou"]
    official = result["metrics"]["official"]
    delta = official["pooled"]["D3"]["miou"] - official["pooled"]["D2"]["miou"]
    drone = result["metrics"]["official"]["platform"]
    statuses = ", ".join(f"`{s}` {n:,}" for s, n in sorted(result["responses"].items()))
    header = [
        "# D3 · Qwen 多边形地面过滤",
        "",
        f"在相同的 9,694 条可用 3EED Val 查询上，D3 的官方 mIoU 较 D2 变化 **{delta:+.2f} pp**"
        f"（录制级配对 95% CI [{summary[0]:+.2f}, {summary[1]:+.2f}] pp）。"
        f"Drone 的官方 mIoU 为 **{drone['D3']['drone']['miou']:.2f}%**，"
        f"D2 为 **{drone['D2']['drone']['miou']:.2f}%**。",
        "",
        "## 协议",
        "",
        "D3 在冻结的 Qwen3-VL-4B-Instruct 上新增每张 RGB 一次图像级地面多边形读出。"
        "目标二维框、三维先验和原生视觉网格来自已封存缓存。多边形取并集，以原生 Patch 中心栅格化，"
        "删除目标二维窗内投影落在标记 Patch 的回波。空掩码保留全部有效回波。"
        "D3 统一使用选定支持点的最低可见高度作为底面，沿用 D2 的单深度窗、双姿态、解析尺寸投影与射线选择。",
        "",
        "D2 使用局部高度进行过滤，也在高度可用时辅助确定底面。D3 同时改变这两个位置的地面证据用法，"
        "所以配对差反映整个 D3 处理方案。二维掩码的像素或逐点地面识别准确率需要相应标注。",
        "",
        "## 三维定位结果",
        "",
        "各单元格顺序为 Acc@25 / Acc@50 / mIoU。指标以百分数表示。 "
        "配对区间按录制重采样，Vehicle、Drone、Quadruped 的录制数分别为 "
        + "、".join(str(result["recording_counts"][p]) for p in NAMES) + "。 "
        "预测失败计入分母。",
        "",
    ]
    lines = header + performance(result)
    lines += ["## 语义过滤使用情况", "",
              f"{result['unique_images']:,} 张不同 RGB 的回复状态为 {statuses}。"
              f"其中 {result['layout_recovered']:,} 张通过兼容扁平坐标对或单多边形简写恢复了有效的坐标。"
              "这一步复用了封存原始回复，在读取 Val 标签前完成。", ""]
    lines += audit_table(result)
    folder = RUN / "predictions"
    drone_rows = base.read(folder / "drone.json")
    drone_scores = base.read(folder / "drone.scores.json")
    losses = []
    for row, score in zip(drone_rows, drone_scores, strict=True):
        assert row["uid"] == score["uid"]
        if row["D2"]["readout"] == "depth_only" and row["D3"]["readout"] == "qwen_fallback":
            losses.append(score["official"]["D3"] - score["official"]["D2"])
    lines += ["",
              f"Drone 有 {len(losses):,} 条查询从 D2 的深度窗构框转为 D3 的 Qwen 原生框回退。"
              f"这组查询对 Drone 整体 mIoU 差值的贡献为 {100*fsum(losses)/len(drone_rows):+.2f} pp。"
              "这个分组记录了回退和分数下降发生在同一批查询。地面掩码是否误删目标点仍需逐点标注验证。",
              "",
              "窗内回波数以 D2/D3 共同进入深度窗前的回波为分母。"
              "这里的删除率衡量掩码实际影响的物理回波，D2 的局部地面高度覆盖率衡量高度估计的可用程度。",
              "",
              "Val 已用于历史研发。Drone 和 Quadruped 的录制数有限，区间主要反映当前录制内的配对表现。",
              "",
              "## 复现",
              "",
              "精确 Prompt、模型版本、生成预算及依赖哈希见 `run-lock.json`。"
              "执行顺序及本地缓存位置见 [README](README.md)。预测封存后，使用官方评估器读取标签。",
              ""]
    (HERE / "REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    for name in ("results.json", "release-seal.json"):
        (HERE / name).write_bytes((RUN / name).read_bytes())
    base.write(HERE / "run-lock.json", dict(analysis=base.read(RUN / "analysis-lock.json"),
                                             acquisition=plan["pins"], queries=plan["n"],
                                             images=len(plan["images"]), plan=seal["plan"]))


if __name__ == "__main__":
    export()
