"""Write the paper ablation tables from the sealed experiment outputs."""
from core_run import HERE, PLATFORMS, RUN, SETTINGS, digest, read
from score_core import COMPARISONS, MODELS

SOURCE = dict(waymo="Vehicle-only", drone="Drone-only", quad="Quadruped-only", union="Union")
TARGET = dict(waymo="Vehicle", drone="Drone", quad="Quadruped")
LABEL = {
    "equivalent_attention": "等价多候选 + Attention",
    "ordinary_attention": "倍率多候选 + Attention",
    "equivalent_mlp": "等价多候选 + 独立 MLP",
    "single": "单候选",
    "equivalent": "等价多候选",
    "ordinary": "倍率多候选",
}
COMPARISON_LABEL = {
    "equivalent_vs_perturbation": "等价 − 倍率",
    "multiple_vs_single": "多候选 − 单候选",
    "attention_vs_mlp": "Attention − MLP",
}


def fmt(c):
    return " / ".join(f"{c[k]:.2f}" for k in ("acc25", "acc50", "miou"))


def metric_table(title, sheet):
    rows = [f"## {title}", "", "每格为 Acc@25 / Acc@50 / mIoU（%）。", "",
            "| 设置 | 方法 | Vehicle | Drone | Quadruped | 全部查询合并 |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for setting in SETTINGS:
        for model in MODELS[:-1]:
            r = sheet["scored"][model][setting]
            rows.append(f"| {SOURCE[setting]} | {LABEL[model]} | " +
                        " | ".join(fmt(r["per_platform"][p]) for p in PLATFORMS) + f" | {fmt(r['pooled'])} |")
    r = sheet["scored"]["single"]["union"]
    rows.append("| 共用单候选 | 单候选 | "+" | ".join(fmt(r["per_platform"][p]) for p in PLATFORMS) + f" | {fmt(r['pooled'])} |")
    rows += ["", "| 方法 | 六个纯跨平台方向等权平均 |", "| --- | ---: |"]
    rows.extend(f"| {LABEL[m]} | {fmt(sheet['six_cross_macro'][m])} |" for m in MODELS)
    return rows


def pairing(sheet):
    rows = ["## 官方配对差值", "", "按平台分层、录制成组的 5,000 次配对重采样。破折号两侧方法以左减右计。单位为百分点。", "",
            "| 对照 | 源域 | ΔAcc@50 [95% CI] | ΔmIoU [95% CI] | 恢复 / 丢失达标条数 |",
            "| --- | --- | ---: | ---: | ---: |"]
    for tag, (a,b) in COMPARISONS.items():
        for setting in SETTINGS:
            row = sheet["paired"][tag][setting]
            x,y = [sheet["scored"][m][setting]["pooled"] for m in (a,b)]
            values = [f"{x[k]-y[k]:+.2f} [{row[k+'_ci'][0]:+.2f}, {row[k+'_ci'][1]:+.2f}]" for k in ("acc50","miou")]
            rows.append(f"| {COMPARISON_LABEL[tag]} | {SOURCE[setting]} | {' | '.join(values)} | {row['rescued']} / {row['lost']} |")
    return rows


def oracle(metrics):
    lines = ["| 评价 | 方法 | Vehicle | Drone | Quadruped | 全部查询合并 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, cn in (("official", "官方"), ("oriented", "有向")):
        for arm, r in metrics[name]["oracle"].items():
            lines.append(f"| {cn} | {LABEL[arm]} | " + " | ".join(fmt(r["per_platform"][p]) for p in PLATFORMS) + f" | {fmt(r['pooled'])} |")
    return lines


def main():
    d = read(RUN / "results.json")
    stamp = read(RUN / "release-seal.json")
    assert d["labels_after_freeze"] and stamp["results"] == digest(RUN/"results.json")
    m = d["metrics"]
    official = m["official"]
    pool = d["diagnostics"]["pooled"]
    table = ["| 平台 | 查询 | 每条平均候选 | 非参考候选数 | Selection 一致率 等价 / 倍率 | Audit 一致率 等价 / 倍率 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for p in (*PLATFORMS, "pooled"):
        r = d["diagnostics"][p]
        scores = [" / ".join(f"{100*(1-r[f'{s}_{a}_changes']/r[f'{s}_rays']):.3f}%" for a in ("equivalent","ordinary"))
                  for s in ("selection", "audit")]
        table.append(f"| {TARGET.get(p, '合并')} | {r['queries']:,} | {r['mean_candidates']:.2f} | {r['perturbed_slots']:,} | {' | '.join(scores)} |")
    delta_oracle = official["oracle"]["equivalent"]["pooled"]["miou"] - official["oracle"]["ordinary"]["pooled"]["miou"]
    union = {a:official["scored"][a]["union"]["pooled"] for a in MODELS}
    delta = {k: {metric: union[a][metric]-union[b][metric] for metric in ("acc50", "miou")}
             for k,(a,b) in COMPARISONS.items()}
    gap_equiv = official["oracle"]["equivalent"]["pooled"]["miou"] - union["equivalent_attention"]["miou"]
    gap_fixed = official["oracle"]["ordinary"]["pooled"]["miou"] - union["ordinary_attention"]["miou"]
    cross = official["six_cross_macro"]
    lines = ["# Lean Shared Extent · 三项论文对照", "",
             "## 冻结配置", "",
             "参考框继续取 Qwen 的直立尺寸上限。投影只沿指定锚定面收缩。深度窗系数 0.8、最少 5 点、离地阈值 0.20 m 和软标签温度 0.025 统一用于四种源域配置。"
             "既往按源域设定的离地阈值作为历史消融。统一设置没有使用目标域标签或新一轮超参数搜索。",
             "在官方 Train 上复用录制分离，五视图、1,536 步、每步 96 视图，以相同有向 IoU 软标签训练，按源域校准 mIoU 选择检查点。"
             "Union 每平台贡献 49,152 次视图呈现。其它优化器与采样设置见[既有训练配置](../3eed_table2_extent_20261129/PROTOCOL.json)。"
             "完全匹配的等价 Attention Quad-only 与 Union 权重复用。另训练 10 个匹配模型。所有 Val 预测先封存，随后评分。"
             "Val 共 9,694 条，分母为 Vehicle 3,782、Drone 2,984、Quadruped 2,928。公开包缺少 Vehicle Val 清单中的 4 段录制。"
             "可用 Val 存在既往曝光。", "",
             "1. **同预算普通扰动**。保留共同参考框，将等价候选的非参考位置改成同区域、同朝向、同符号锚点的 0.85 或 1.15 倍尺寸候选。逐查询唯一候选数一致。"
             "该对照复用等价生成器给出的可用槽位，隔离的是尺寸构造规则。",
             "2. **单候选**。最密深度窗与 Qwen 朝向，使用同一先验投影、首交复核和常规回退。此对照测量扩大候选池并排序带来的总收益。",
             "3. **独立 MLP**。相同候选、相同 14 维节点特征、相同训练预算和 160,705 个参数。Attention 使用的 8 维关系特征仅在关系对照中可用。"
             "这个对照测量关系核验器整体的增量。", "",
             *metric_table("官方 3EED 结果",official), "",
             *pairing(official), "", "## 候选预算与首交相对等价", "", *table, "",
             f"两个多候选版本逐查询共有 {pool['total_candidates']:,} 个候选槽位。"
             f"已有 {pool['single_candidate_rows']:,} 条查询原池中仅有一个候选。"
             f"非参考槽位中出现 {pool.get('collision_fallbacks',0):,} 次扰动去重回退。"
             "首交一致率只统计非参考槽位相对于自身参考框的命中状态和深度，Audit 与构框射线独立。", "",
             "候选 Oracle 指池内可达到的上限，读取真值仅在离线评分时进行。每格为 Acc@25 / Acc@50 / mIoU（%）。", "",
             *oracle(m), "", *metric_table("补充有向 IoU",m["oriented"]), "",
             "## 论文中的结论边界", "",
             f"固定预算下，观测等价相对普通扰动的官方候选 Oracle mIoU 差为 {delta_oracle:+.2f} pp，"
             f"Union 最终 mIoU 差为 {delta['equivalent_vs_perturbation']['miou']:+.2f} pp。"
             f"多候选相对单候选的 Union mIoU 差为 {delta['multiple_vs_single']['miou']:+.2f} pp。"
             f"匹配参数量后，Attention 相对独立 MLP 的 Union mIoU 差为 {delta['attention_vs_mlp']['miou']:+.2f} pp。"
             "置信区间与其他训练源见配对表。", "",
             f"倍率候选的 Oracle mIoU 较高。使用匹配训练的 Attention 后，等价候选在四种源域设置的合并 mIoU 均更高，"
             f"Union 的 Oracle 至最终 mIoU 差距由倍率版的 {gap_fixed:.2f} pp 缩小为 {gap_equiv:.2f} pp。"
             "该结果支持等价候选与当前核验器的搭配，候选质量上限的结论仍以 Oracle 为准。", "",
             f"六个纯跨平台方向上，单候选的等权 mIoU 为 {cross['single']['miou']:.2f}%，"
             f"等价多候选 + Attention 为 {cross['equivalent_attention']['miou']:.2f}%。"
             "多候选的候选覆盖优势在单源迁移中存在排序兑现不足。Attention 在 Union 和 Quadruped-only 的合并 mIoU 超过独立 MLP，"
             "Drone-only 未显示相同的优势。Union 三组 Acc@50 差的 95% 区间均包含零。", "",
             "支持包络实验的 79.82% → 100.00% 来自 2,461 条官方 Train 校准查询，统计选定支持点覆盖率。"
             "同一校准面板中，Oracle mIoU 从 36.01% 降到 35.08%。独立于这项覆盖率统计，9,694 条 Val 查询上的 Union 最终 mIoU 从 33.31% 降到 32.57%。"
             "两项结果共同说明强制纳入更多回波可能降低完整框质量。Quad-only 有局部收益，Union 有向 mIoU 的正向变化区间包含零。"
             "缺少逐点标签，窗口污染的因果贡献尚未量化。Qwen 尺寸先验作为参考上限，严重低估时，该候选族无法外扩。"
             "[支持包络对照](../3eed_support_enclosing_20261129/REPORT_ZH.md)", "",
             "Direct Search 的 Oracle 与实际分数差距衡量的是该搜索方案的选择损失。R4 的受控证据针对特定代理损失和数据，不支持把射线一致性与真实 IoU 概括为无相关。"
             "观测等价只保证对指定射线、相对参考框的首交关系。", "",
             "## 复现", "", "```bash", "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
             "study=studies/3eed_lean_core_ablation_20261129",
             "for phase in train-banks train val-banks predict; do",
             "    ../.venv/bin/python -u \"$study/core_run.py\" \"$phase\"", "done",
             "../.venv/bin/python -u \"$study/score_core.py\"", "../.venv/bin/python -u \"$study/report.py\"", "```", "",
             "[实验协议](PROTOCOL.json) · [全部聚合结果](results.json) · [封存哈希](release-seal.json)"]
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
