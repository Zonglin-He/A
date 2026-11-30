"""Export the four-arm summary, paired intervals, and verified run receipts."""
from pathlib import Path

from compare import ARMS, METRICS, RUN, base, lock

HERE = Path(__file__).resolve().parent
NAMES = dict(waymo="Vehicle", drone="Drone", quad="Quadruped")


def scores(row):
    return " / ".join(f"{row[k]:.2f}" for k in METRICS)


def table(result, kind):
    metrics = result["metrics"][kind]
    out = ["| 平台 | 查询数 | D2 | D3 | D4 | D5 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for p, n in result["counts"].items():
        out.append(f"| {NAMES[p]} | {n:,} | " + " | ".join(scores(metrics["platform"][a][p]) for a in ARMS) + " |")
    for key, name in (("pooled", "查询加权"), ("macro", "平台等权")):
        out.append(f"| {name} | {sum(result['counts'].values()):,} | "
                   + " | ".join(scores(metrics[key][a]) for a in ARMS) + " |")
    return out


def interval_cells(metrics, contrast, group, p=None):
    a, b = contrast.split("-")
    result = metrics[group] if p is None else {arm: v[p] for arm, v in metrics[group].items()}
    all_intervals = metrics["paired"][contrast][group]
    intervals = all_intervals if p is None else all_intervals[p]
    values = []
    for key in METRICS:
        low, high = intervals[key]
        values.append(f"{result[a][key]-result[b][key]:+.2f} [{low:+.2f}, {high:+.2f}]")
    return " | ".join(values)


def export():
    lock()
    path = RUN / "results.json"
    release = base.read(RUN / "release-seal.json")
    assert release["result"] == base.digest(path)
    assert release["lock"] == base.digest(RUN / "lock.json")
    for p, stamp in release["predictions"].items():
        f = RUN / "predictions" / f"{p}.seal.json"
        assert base.digest(f) == stamp
        assert base.read(f)["payload"] == base.digest(f.with_name(f"{p}.json"))
    result = base.read(path)
    official = result["metrics"]["official"]
    header = [
        "# D4 / D5 · 地面证据消融",
        "",
        f"全量 9,694 条 3EED Val 上，D4 的官方 mIoU 为 **{official['pooled']['D4']['miou']:.2f}%**，"
        f"D5 为 **{official['pooled']['D5']['miou']:.2f}%**。D4 与 D5 均恢复了硬掩码使其回退的 "
        f"**{result['audit']['drone']['recovered_d3_fallbacks']:,} 条 Drone 查询**。",
        "",
        "## 协议",
        "",
        "- D2 使用局部地面高度过滤，并在有可靠局部高度时辅助确定底面。",
        "- D3 使用 Qwen 多边形硬过滤。D3、D4 和 D5 都将最低可见点用作框底面。",
        "- D4 对全部有效回波等权计数。D5 只在窗口排序时将落在地面 Patch 的回波权重设为 0.5，其余为 1。",
        "- D4 和 D5 的窗口宽度均为 Qwen 先验沿光轴跨度的 0.8 倍，候选窗至少包含 5 个实际回波。"
        "得分相同取最浅的窗口。拟合阶段使用获胜窗口中的全部回波，沿用双姿态和解析投影。",
        "- 缓存复用覆盖全部图像和查询。D2、D3 的官方和有向 IoU 均逐查询精确重现。D4、D5 的新增模型调用和训练步数均为 0。",
        "",
        "## 定位指标",
        "",
        "单元格依次为 Acc@25 / Acc@50 / mIoU，单位为百分比。失败预测计入分母。",
        "",
        "### 官方 3EED",
        "",
    ]
    lines = header + table(result, "official")
    lines += ["", "### 有向 3D IoU", ""] + table(result, "oriented")
    lines += [
        "", "## 官方指标的配对差值", "",
        "差值及 95% 区间的单位为百分点，按录制重采样。Vehicle、Drone、Quadruped 的录制数分别为 "
        + "、".join(str(result["recordings"][p]) for p in NAMES) + "。",
        "",
        "| 比较 | 口径 | Acc@25 | Acc@50 | mIoU |",
        "| --- | --- | --- | --- | --- |",
    ]
    for contrast in official["paired"]:
        lines.append(f"| {contrast} | 查询加权 | {interval_cells(official, contrast, 'pooled')} |")
    for p, name in NAMES.items():
        lines.append(f"| D5−D4 | {name} | {interval_cells(official, 'D5-D4', 'platform', p)} |")
    lines += [
        "", "## 深度窗的实际变化", "",
        "| 平台 | D3 成功构框 | D4 / D5 成功构框 | 从 D3 回退恢复 | D5 改变窗口 | D5 改变最终框 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p, audit in result["audit"].items():
        lines.append(f"| {NAMES[p]} | {audit['routes']['D3']['depth_only']:,} | "
                     f"{audit['routes']['D4']['depth_only']:,} | {audit['recovered_d3_fallbacks']:,} | "
                     f"{audit['changed_windows']:,} | {audit['changed_boxes']:,} |")
    n = sum(result["counts"].values())
    hits = round(n * (official["pooled"]["D5"]["acc50"] - official["pooled"]["D4"]["acc50"]) / 100)
    replay = base.read(HERE / "standalone-replay.json")
    assert replay["release"] == base.digest(RUN / "release-seal.json") and replay["exact"]
    assert replay["queries"] == result["counts"]
    assert all(base.digest(HERE / f) == h for f, h in replay["code"].items())
    lines += [
        "",
        f"在相同底面和拟合规则下，D4 恢复了 D3 丢失的物理构框覆盖。D5 相对 D4 净增加 {hits} 条 Acc@50 命中，"
        "mIoU 的配对区间跨零。当前结果支持采用 D4 作为精简的深度窗方案，并将软地面语义留作受控对照。",
        "",
        "对比 D2，D4 的官方 mIoU 基本持平。有向评价下，D4 的 Acc@50 和 mIoU 分别低 0.48 和 0.15 个百分点。",
        "",
        "D4 的独立入口只接收目标回复、校准和 LiDAR。独立入口在 9,694 条查询上逐框复现封存的 D4 预测，"
        "回放过程未读地面提示或 Patch 内容。",
        "",
        "Val 已参与研发。Drone 和 Quadruped 的独立录制数量较少。",
        "",
        "## 复现",
        "",
        "详见 [协议](PROTOCOL.json)、[运行命令](README.md) 和 [聚合指标](results.json)。",
        "",
    ]
    (HERE / "REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    for file in ("results.json", "lock.json", "release-seal.json"):
        (HERE / file).write_bytes((RUN / file).read_bytes())


if __name__ == "__main__":
    export()
