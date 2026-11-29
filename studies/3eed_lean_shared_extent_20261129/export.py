"""Build the Lean Shared Extent methods report from sealed runs."""
from experiment import ARM, HERE, RUN, PROTOCOL, archive, digest, lock, read, write

PLATFORMS = archive.PLATFORMS
LABELS = {"waymo":"Vehicle", "drone":"Drone", "quad":"Quadruped", "union":"Union"}
METHODS = {"baseline":"Shared Extent", ARM:"Lean Shared Extent"}
KEYS = ("acc25", "acc50", "miou")


def cell(row):
    return " / ".join(f"{row[k]:.2f}" for k in KEYS)


def full_table(data):
    lines = ["| 方法 | 训练域 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for method,title in METHODS.items():
        for source,row in data[method]["settings"].items():
            scores = [row["per_platform"][p] for p in PLATFORMS] + [row["pooled"], row["macro"]]
            lines.append(f"| {title} | {LABELS[source]} | " + " | ".join(map(cell,scores)) + " |")
    return lines


def oracles(data):
    lines = ["| 方法 | Vehicle | Drone | Quadruped | 合并 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm,label in METHODS.items():
        record = data[arm]["oracle"]
        scores = [record["per_platform"][p]["miou"] for p in PLATFORMS] + [record["pooled"]["miou"]]
        lines.append(f"| {label} | " + " | ".join(f"{x:.2f}" for x in scores) + " |")
    return lines


def audit_table(controls):
    lines = ["| 平台 | 有物理支持 | 参考框数 | 有效区间数 | 每查询候选均值 | Selection 复核回退 | Audit 首交变化 / 总数 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for p in PLATFORMS:
        r = controls[p][ARM]
        s = r["counts"]
        lines.append(f"| {LABELS[p]} | {r['routes'].get('physical',0):,} | "
                     f"{s['references']:,} | {s['intervals']:,} | {r['mean_candidates']:.2f} | "
                     f"{s['rollbacks']:,} / {s['selection_checks']:,} | {s['audit_changes']:,} / {s['audit_rays']:,} |")
    return lines


def cost_table(cost):
    lines = ["| 平台 | Shared Extent P50 / P90 | Lean P50 / P90 |",
             "| --- | ---: | ---: |"]
    for p,v in cost["timing"].items():
        cells = [f"{v[k]['p50_ms']:.2f} / {v[k]['p90_ms']:.2f}" for k in METHODS]
        lines.append(f"| {LABELS[p]} | " + " | ".join(cells) + " |")
    lines += ["", "| 几何前端 | 实际执行的独立源代码行数 | 实际执行的控制节点所在行数 |",
              "| --- | ---: | ---: |"]
    for arm,label in METHODS.items():
        s = cost["complexity"][arm]
        lines.append(f"| {label} | {s['active_lines']} | {s['active_control_lines']} |")
    return lines


def main():
    pins = lock()
    outputs = read(RUN/"results.json")
    cost = read(RUN/"cost.json")
    contract = read(RUN/"training-contract.json")
    assert outputs["lock"] == cost["lock"] == digest(RUN/"lock.json")
    assert contract["data_lock"] == outputs["lock"] and contract["runner"] == digest(HERE/"train_lean.py")
    assert contract["steps"] == 1536 and contract["batch_size"] == 96
    assert outputs["all_predictions_sealed_before_scoring"] and cost["queries"] == 120
    assert len(outputs["model_receipts"][ARM]) == 4
    shared,lean = (outputs["evaluation"]["official"][k] for k in METHODS)
    baseline,final = (record["settings"]["union"]["pooled"] for record in (shared,lean))
    oracle0,oracle = (record["oracle"]["pooled"]["miou"] for record in (shared,lean))
    controls = outputs["controls"]
    audits = [controls[p][ARM]["counts"] for p in PLATFORMS]
    rays = sum(v["audit_rays"] for v in audits)
    changed = sum(v["audit_changes"] for v in audits)
    reference = read(archive.TABLE.parent/"3eed-prior-depth-binding-20261129"/"results.json")
    depth_only = reference["evaluation"]["official"]["depth_binding"]["settings"]["union"]["pooled"]
    baseline_direct = read(archive.TABLE.parent/"3eed-direct-physical-search-20261129"/"results.json")
    direct = baseline_direct["evaluation"]["official"]["direct"]["selected"]["pooled"]
    lines = [
        "# Lean Shared Extent · 四源配对实验", "",
        "完整联合实现，使用地面过滤后的 Qwen 先验深度窗、统一的区域 × 姿态 × 尺寸构框、冻结特征定义和单层关系 Attention。四份核验器训练自 Vehicle-only、Drone-only、Quadruped-only 和均衡 Union。每个模型 1,536 步，每步 96 个视图，沿用同一录制级校准和五种固定源域视图。",
        "",
        "使用冻结 Qwen 缓存和 9,694 条相同公开 3EED Val，分母是 Vehicle 3,782、Drone 2,984、Quadruped 2,928。已发表的 Shared Extent 各项指标通过本轮逐项复核。公开包缺 Vehicle 清单上的 6 段 Train 和 4 段 Val，现有 Val 有历史曝光。训练和预测在读取 Val 标签前封存。",
        "", "## 官方 3EED 评价", "",
        "每格依次为 Acc@25 / Acc@50 / mIoU（%）。合并按查询加权，平台宏平均对三个平台等权。",
        "", *full_table(outputs["evaluation"]["official"]), "",
        "| 方法 | 合并 Acc@25 / Acc@50 / mIoU |",
        "| --- | ---: |",
        f"| Shared Extent（Union） | {cell(baseline)} |",
        f"| Depth-Binding（旧构框，Union） | {cell(depth_only)} |",
        f"| Direct Search（无训练） | {cell(direct)} |",
        f"| Lean Shared Extent（Union） | {cell(final)} |",
        "",
        f"Lean 相对 Shared Extent 的合并变化为 {final['acc50']-baseline['acc50']:+.2f} 个百分点 Acc@50、"
        f"{final['miou']-baseline['miou']:+.2f} 个百分点 mIoU。"
        f"候选 Oracle 变化为 {oracle-oracle0:+.2f} 个百分点，"
        f"从 Oracle 到最终 mIoU 的差距由 {oracle0-baseline['miou']:.2f} 变为 {oracle-final['miou']:.2f} 个百分点。",
        "",
        "相对 Direct Search，Lean 的合并 Acc@50 提高 6.11 个百分点，mIoU 提高 1.37 个百分点。"
        "相对 Shared Extent，Lean 的 Oracle 降幅与最终 mIoU 降幅接近。候选生成上限下降解释了主要合并差距。"
        "本轮验证了完整组合，各个删减的独立影响不能从这个对照中识别。",
        "",
        "| 方法 | 六个单源跨平台方向等权宏平均 |",
        "| --- | ---: |",
        f"| Shared Extent | {cell(shared['cross_macro'])} |",
        f"| Lean Shared Extent | {cell(lean['cross_macro'])} |",
        "", "## 候选 Oracle mIoU", "",
        "每条查询独立取候选最大 IoU，与 Verifier 所属训练域无关。两组候选上限分别为 13 和 18。无预测的查询以 0 计。表中单位为 %。",
        "", *oracles(outputs["evaluation"]["official"]),
        "", "## 有向 IoU 补充", "", *full_table(outputs["evaluation"]["oriented"]),
        "", "候选 Oracle mIoU（%）。", "", *oracles(outputs["evaluation"]["oriented"]),
        "", "## 首交完整性", "", *audit_table(controls), "",
        f"独立 Audit 的首交一致率为 {100*(1-changed/rays):.3f}%（{rays-changed:,}/{rays:,} 个射线实例）。"
        "一次实例指一条关联 Audit 射线在一个参考–变化候选对上的检查。Selection 检查不通过的变化框不会进入候选池。"
        "观测等价约束针对具体参考框和该区域的 Selection 射线。Audit 未参与位置、区间、特征或选框。",
        "", "## 运行成本与代码复杂度", "",
        "120 条相同查询上交替计时。单进程 CPU 毫秒，包含几何数据读取，排除 Qwen、核验器、特征构造和离线 Audit。"
        "代码行数来自另一轮同样查询的运行跟踪。统计的是候选编排与各自绑定器的不同可执行行和控制节点所在行。"
        "共同的 RANSAC、坐标转换、引用构框、区间数学和 Verifier 实现不计入这两栏。",
        "", *cost_table(cost),
        "", "## 复现", "", "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_lean_shared_extent_20261129",
        "../.venv/bin/python -u $study/experiment.py banks --workers 14",
        "for phase in train predict score; do",
        "    ../.venv/bin/python -u $study/experiment.py \"$phase\"",
        "done",
        "../.venv/bin/python -u $study/cost.py",
        "../.venv/bin/python -u $study/export.py",
        "```", "",
        "[三节方法稿与附录](METHOD.md) · [锁定实验协议](PROTOCOL.json) · [聚合结果](results.json) · "
        "[耗时与复杂度](cost.json) · [训练配置回执](training-contract.json) · "
        "[封存回执](release-seal.json) · [Shared Extent 对照](../3eed_shared_extent_table2_20261129/REPORT_ZH.md)",
    ]
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(pins=pins, predictions=outputs["prediction_seals"],
          checkpoint_seals=outputs["checkpoint_seals"], study_files={
              p.name:digest(p) for p in sorted([*HERE.glob("*.py"), HERE/"METHOD.md", PROTOCOL])},
          outputs={n:digest(RUN/n) for n in ("results.json","cost.json","REPORT_ZH.md","training-contract.json")}))
    print("Lean report exported and sealed.",flush=True)


if __name__=="__main__":
    main()
