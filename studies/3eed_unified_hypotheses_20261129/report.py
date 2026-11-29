"""Export the paired study tables and the reproducibility receipt."""
from build import CONFIG, HERE, PLATFORMS, RUN, TABLE, digest, read, write

NAMES={
    "official":"冻结 ExtentAttention1",
    "unified":"统一构框 + 参考保护",
    "tree_frozen":"层次绑定 + 原权重",
    "tree_protected":"层次绑定 + 匹配训练 + 参考保护",
    "four_direct":"四尺度绑定 + 直接排序",
    "tree_direct":"层次绑定 + 直接排序",
}
PLATFORM=dict(waymo="Vehicle",drone="Drone",quad="Quadruped")


def compact(m):
    return " / ".join(f"{m[k]:.2f}" for k in ("acc25","acc50","miou"))


def result_table(data):
    rows=["| 版本 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm,name in NAMES.items():
        columns=[data["per_platform"][arm][p] for p in PLATFORMS]+[data["pooled"][arm],data["macro"][arm]]
        rows.append(f"| {name} | "+" | ".join(compact(m) for m in columns)+" |")
    return rows


def signed(v):
    return f"{v:+.2f}"


def intervals(v):
    return "["+", ".join(signed(x) for x in v)+"]"


def main():
    path=RUN/"results.json"
    data=read(path)
    assert data["label_access_after_all_predictions"] and data["protocol_sha256"]==digest(CONFIG)
    assert sum(r["ordered_pool_exact"] for r in data["banks"].values())==9694
    assert sum(r["exact_feature_queries"] for r in data["banks"].values())==9694
    timing_file=RUN/"timing.json"
    timing=read(timing_file)
    assert timing["protocol"]==digest(CONFIG)
    pooled=data["metrics"]["official"]["pooled"]
    tree=data["paired_official"]["quad"]["tree_direct"]
    quad=data["paired_tree_decision"]["quad"]
    rays_before=sum(x["official"]["counts"]["ray_casts"] for x in timing["by_platform"].values())
    rays_after=sum(x["unified"]["counts"]["ray_casts"] for x in timing["by_platform"].values())
    no_prerank=all(data["diagnostics"][p]["arms"][k]["counters"]["pose_rank"]==0
                   for p in PLATFORMS for k in ("four_direct","tree_direct"))
    assert no_prerank
    lines=[
        "# 3EED 层次绑定与统一候选选择",
        "",
        "以已冻结的 ExtentAttention1 Vehicle-only 为对照，在公开 3EED 的 9,694 条 Val 上做配对比较。Vehicle、Drone、Quadruped 分别为 3,782、2,984、2,928 条。数据已参与项目评估，本报告属于开发消融。",
        "",
        f"统一构框逐查询复现正式输出，120 条固定回放的射线求交调用由 {rays_before:,} 次降到 {rays_after:,} 次。层次绑定匹配训练后的全量 mIoU 变化为 {signed(pooled['tree_protected']['miou']-pooled['official']['miou'])} pp。层次直接排序的全量 mIoU 变化为 {signed(pooled['tree_direct']['miou']-pooled['official']['miou'])} pp，其 Quad Acc@50 相对正式对照变化为 {signed(tree['delta_acc50'])} pp，相对层次参考保护变化为 {signed(quad['delta_acc50'])} pp。两种直接排序在完整面板的独立姿态预排序调用均为零。",
        "",
        "## 统一构框的等价性",
        "",
        "四尺度与参考保护的等价版本在 9,694 / 9,694 条查询中逐项复现候选顺序、框坐标、路由、节点特征、边特征及最后的三维框，官方与有向 IoU 的逐查询数组也完全一致。",
        "",
        "每个区域和姿态的几何锚、首交深度与轴区间由同一候选生成器构造。默认 PCA 和 Qwen 朝向的计算供投影候选、参考框决策及区间端点复用。端点使用 Selection 与 Audit 的并集计算区间。这组 Audit 属于该端点的构造证据。H/A 生成基础候选，缺少有效三维读出时保留空预测。",
        "",
        "## 官方 Table 2 评分",
        "",
        "各格依次为 Acc@25 / Acc@50 / mIoU（%）。",
        "",
        *result_table(data["metrics"]["official"]),
        "",
        "## 补充有向 3D IoU",
        "",
        *result_table(data["metrics"]["oriented"]),
        "",
        "## 配对变化",
        "",
        "各差值单位为百分点。区间按平台录制分组重采样 2,000 次。Drone Val 有 2 段录制，Quadruped Val 有 3 段。",
        "",
        "| 版本 | 平台 | ΔmIoU [95% 区间] | ΔAcc@50 [95% 区间] | 新增 / 丢失 Acc@50 命中 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name in tuple(NAMES)[2:]:
        for p in PLATFORMS:
            x=data["paired_official"][p][name]
            lines.append(f"| {NAMES[name]} | {PLATFORM[p]} | {signed(x['delta_miou'])} {intervals(x['miou_ci'])} | "
                         f"{signed(x['delta_acc50'])} {intervals(x['acc50_ci'])} | {x['acc50_wins']} / {x['acc50_losses']} |")
    for p in PLATFORMS:
        x=data["paired_tree_decision"][p]
        lines.append(f"| 层次直接排序相对于层次参考保护 | {PLATFORM[p]} | {signed(x['delta_miou'])} {intervals(x['miou_ci'])} | "
                     f"{signed(x['delta_acc50'])} {intervals(x['acc50_ci'])} | {x['acc50_wins']} / {x['acc50_losses']} |")

    lines.extend(["", "## 规模与计算量", "",
                  "候选集合一致性使用冻结版本的框去重键，忽略列表顺序。", "",
                  "| 平台 | 移除独立选择后相同的候选集（四尺度 / 层次） | 四尺度候选均值 | 层次候选均值 |",
                  "| --- | ---: | ---: | ---: |"])
    for p in PLATFORMS:
        d=data["diagnostics"][p]
        n=data["metrics"]["official"]["per_platform"]["official"][p]["n"]
        a=d["arms"]["unified"]["counters"]["n"]/n
        b=d["arms"]["tree_protected"]["counters"]["n"]/n
        four,tree=(d["candidate_set_unchanged"][k] for k in ("four","tree"))
        lines.append(f"| {PLATFORM[p]} | {four:,}/{n:,} / {tree:,}/{n:,} | {a:.2f} | {b:.2f} |")
    lines.extend(["", "120 条固定查询的单进程 CPU 几何回放。轮换各版本的执行顺序。计时范围包括读入本地几何输入，覆盖候选生成，不计 Qwen、Verifier 或批量训练。", "",
                  "| 平台 | 候选生成 | P50 / P90（ms） | 射线求交调用 | 姿态锚定调用 | 预排序 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for p, versions in timing["by_platform"].items():
        for name,item in versions.items():
            c=item["counts"]
            lines.append(f"| {PLATFORM[p]} | {NAMES[name]} | {item['p50_ms']:.2f} / {item['p90_ms']:.2f} | "
                         f"{c.get('ray_casts',0)} | {c.get('pose_builds',0)} | {c.get('pose_rank',0)} |")

    lines.extend([
        "",
        "## 协议和实现",
        "",
        "层次绑定保留原前景过滤、8 近邻、第四近邻局部尺度及边权。用最小生成森林保留各个切分位置的连通结构。同权边合并后再给新分量打分，分量诞生边权用作该区域的回波关联半径。沿用原入选门槛和 h²/e 分数，直接取三组。相邻层级允许产生不同大小的嵌套区域。",
        "",
        "直接排序沿用 160,705 参数的单层关系 Attention 与同一节点和边特征。去除独立二维姿态排序、风险惩罚与相对阈值，对候选的 IoU softmax 使用 KL 并对有效候选取 argmax。受保护的层次版本保留原风险损失和阈值策略，分别比较原权重和源域重训权重。",
        "",
        "三个新增核验器均使用正式 Vehicle-only 的录制划分，2,924 条训练、758 条校准。沿用五视图、相同随机种子、1,536 步和原有优化器配置。校准在源域内完成，三个 Val 预测封存后才读标签。所有 Qwen 回复来自已验证的正式实验缓存。冻结登记、正式权重与结果保留原版本。",
        "",
        "## 复现",
        "",
        "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_unified_hypotheses_20261129",
        "../.venv/bin/python -u $study/build.py waymo-val drone-val quad-val waymo-train --workers 14",
        "../.venv/bin/python -u $study/train.py tree_protected four_direct tree_direct",
        "../.venv/bin/python -u $study/evaluate.py predict",
        "../.venv/bin/python -u $study/evaluate.py score",
        "../.venv/bin/python -u $study/measure.py",
        "../.venv/bin/python -u $study/report.py",
        "```",
        "",
        "[原正式实验](../3eed_table2_extent_20261129/REPORT_ZH.md) · [实验协议](PROTOCOL.json) · [逐平台聚合结果](results.json) · [计算量](timing.json) · [校验回执](release-seal.json)",
    ])
    report=RUN/"REPORT_ZH.md"
    report.write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(protocol=digest(CONFIG),
          outputs={p.name:digest(p) for p in (path,timing_file,report)},
          scripts={p.name:digest(p) for p in HERE.glob("*.py")},
          official_table=digest(TABLE/"release-seal.json"),
          predictions={p:digest(RUN/"predictions"/f"{p}.seal.json") for p in PLATFORMS}))


if __name__=="__main__":
    main()
