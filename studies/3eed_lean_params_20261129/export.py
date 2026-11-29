"""Export the geometry grid, temperature sweep and held-back Val readout."""
from param_calibration import DEFAULT, GRID, HERE, PLATFORMS, RUN, SETTINGS, TAUS, digest, lock, read, write

LABELS={"waymo":"Vehicle","drone":"Drone","quad":"Quadruped","union":"Union"}
KEYS=("acc25","acc50","miou")


def triple(data):
    return " / ".join(f"{data[k]:.2f}" for k in KEYS)


def geometry_table(source):
    lines=["| 最少支持点 | 离地阈值（m） | Vehicle | Drone | Quadruped | Union 宏平均 |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,(count,height) in GRID.items():
        cells=[]
        for s in SETTINGS:
            v=source["scores"][s][key]
            cell=" / ".join(f"{v[k]:.2f}" for k in ("acc50","miou","fallback_rate"))
            cells.append("**"+cell+"**" if source["choices"][s]==key else cell)
        lines.append(f"| {count} | {height:.2f} | " + " | ".join(cells) + " |")
    return lines


def temperature_table(fit):
    lines=["| τ | Vehicle | Drone | Quadruped | Union 宏平均 |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for key,tau in TAUS.items():
        cells=[]
        for s in SETTINGS:
            v=fit["calibration"][s][key]["macro"]
            cell=f"{v['acc50']:.2f} / {v['miou']:.2f}"
            cells.append("**"+cell+"**" if fit["temperature"][s]==key else cell)
        lines.append(f"| {tau:g} | " + " | ".join(cells) + " |")
    return lines


def validation(data):
    lines=["| 训练设置 | 配置 | Vehicle | Drone | Quadruped | 合并 |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for s in SETTINGS:
        for method in ("original","tuned"):
            setting="仅宽度" if method=="original" else "追加调参"
            row=data[s][method]
            cells=[row["per_platform"][p] for p in PLATFORMS]+[row["pooled"]]
            lines.append(f"| {LABELS[s]} | {setting} | "+" | ".join(map(triple,cells))+" |")
    return lines


def differences(sheet):
    lines=["| 训练设置 | ΔAcc@50［95% 区间］ | ΔmIoU［95% 区间］ | 救回 / 退化 | Oracle Acc@50 变化 |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for setting in SETTINGS:
        row=sheet[setting]
        columns=[]
        for k in ("acc50","miou"):
            delta=row["tuned"]["pooled"][k]-row["original"]["pooled"][k]
            lo,hi=row[k+"_ci"]
            columns.append(f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        oracle=row["oracle"]["pooled"]["acc50"]-row["original_oracle"]["pooled"]["acc50"]
        lines.append(f"| {LABELS[setting]} | {' | '.join(columns)} | {row['rescued']} / {row['lost']} | {oracle:+.2f} |")
    return lines


def main():
    pins=lock()
    stage1=read(RUN/"geometry-choice.json")
    selected=read(RUN/"final-choice.json")
    results=read(RUN/"results.json")
    assert not stage1["val_labels_read"] and not selected["val_labels_read"] and results["labels_after_freeze"]
    assert results["chosen"]["sha"]==digest(RUN/"final-choice.json")
    assert selected["lock"]["geometry"]==digest(RUN/"geometry-choice.json")
    assert selected["lock"]["driver"]==digest(HERE/"sweep.py")
    assert set(selected["trials"])==set(SETTINGS) and all(set(v)==set(TAUS) for v in selected["trials"].values())

    lines=[
        "# Lean Shared Extent · 支持点、离地阈值与温度校准", "",
        "在上一轮 0.8 倍深度窗上追加三个超参数。以官方 Train 中按录制隔离的校准集选参数，"
        "Vehicle 758 条、Drone 922 条、Quadruped 781 条。单源只看本平台校准，Union 用三平台等权宏平均。"
        "复用冻结 Qwen 缓存、候选构造、特征、Attention、训练损失形式和匹配预算。",
        "",
        "## 几何网格", "",
        "9 个组合。各格为候选 Oracle Acc@50 / Oracle mIoU / Qwen 回退率（%）。加粗为预定规则选出的值。"
        "离地阈值控制候选支持提取，RANSAC 自己的内点阈值保持历史值。",
        "", *geometry_table(stage1), "",
        "## Verifier 温度", "",
        "固定各源选定的几何后，比较三个温度。每个完整模型有 1,536 次更新、每步 96 个视图。"
        "各格为干净源校准上的最终 Acc@50 / mIoU（%）。温度择优看实际选中的框。",
        "", *temperature_table(selected), "",
        "| 训练设置 | 宽度倍数 | 最少支持点 | 离地阈值（m） | τ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for s in SETTINGS:
        count,height=GRID[selected["geometry"][s]]
        lines.append(f"| {LABELS[s]} | 0.8 | {count} | {height:.2f} | {TAUS[selected['temperature'][s]]:g} |")
    lines.extend([
        "", "## 官方 3EED 验证", "",
        "最终配置和权重先封存，再对同一批 9,694 条公开 Val 查询评分。各格依次为 Acc@25 / Acc@50 / mIoU（%）。",
        "", *validation(results["metrics"]["official"]), "",
        "差值与区间均为百分点。区间按平台分层、录制成组重采样。救回或退化指严格 IoU > 0.50 状态变化。",
        "", *differences(results["metrics"]["official"]), "",
        "Union 的候选 Oracle Acc@50 增加 0.65 个百分点，最终 Acc@50 净少 6 条，百分点区间跨零。"
        "Union 的 mIoU 提高 0.57 个百分点。Drone-only 与 Quadruped-only 的合并 Acc@50 分别下降 1.64 和 1.68 个百分点。"
        "当前数据支持 Union 平均 IoU 的小幅收益。Acc@50 的配对证据不足以支持整体改进。",
        "",
        "## 有向 IoU 补充", "", *validation(results["metrics"]["oriented"]), "",
        *differences(results["metrics"]["oriented"]), "",
        "公开 Val 此前有项目曝光，Drone 与 Quadruped 录制数有限。所报对照是追加调参的组合效果。"
        "表中的温度横向比较来自固定几何的源域校准，Val 未用于再选温度或几何参数。",
        "", "## 复现", "", "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_lean_params_20261129",
        "../.venv/bin/python -u $study/param_calibration.py predict",
        "../.venv/bin/python -u $study/param_calibration.py choose",
        "../.venv/bin/python -u $study/sweep.py train-banks",
        "../.venv/bin/python -u $study/sweep.py train",
        "../.venv/bin/python -u $study/sweep.py val-banks",
        "../.venv/bin/python -u $study/evaluate_params.py predict",
        "../.venv/bin/python -u $study/evaluate_params.py score",
        "../.venv/bin/python -u $study/export.py",
        "```", "",
        "[固定协议](PROTOCOL.json) · [几何选择](geometry-choice.json) · [最终选择](final-choice.json) · "
        "[聚合结果](results.json) · [仅调宽度基线](../3eed_lean_width_20261129/REPORT_ZH.md)",
    ])
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(pins=pins,
          files={p.name:digest(p) for p in sorted([*HERE.glob("*.py"),HERE/"PROTOCOL.json"])},
          outputs={f:digest(RUN/f) for f in ("geometry-choice.json","final-choice.json","results.json","REPORT_ZH.md")},
          checkpoints=results["checkpoints"],predictions=results["predictions"]))
    print("Report and release seal saved",flush=True)


if __name__=="__main__":
    main()
