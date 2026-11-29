"""Export the locked width selection and paired validation evidence."""
from calibrate import ARMS, HERE, PLATFORMS, RUN, SETTINGS, digest, lock, read, write

LABELS={"waymo":"Vehicle","drone":"Drone","quad":"Quadruped","union":"Union"}
METRICS=("acc25","acc50","miou")


def cell(row):
    return " / ".join(f"{row[m]:.2f}" for m in METRICS)


def full(sheet, choices):
    lines=["| 训练设置 | α | 版本 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |",
           "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in SETTINGS:
        for k in ("original","tuned"):
            row=sheet[s][k]
            label="原窗口" if k=="original" else "校准窗口"
            alpha=1. if k=="original" else ARMS[choices[s]]
            cells=[row["per_platform"][p] for p in PLATFORMS]+[row["pooled"],row["macro"]]
            lines.append(f"| {LABELS[s]} | {alpha:.1f} | {label} | "+" | ".join(map(cell,cells))+" |")
    return lines


def oracle_table(sheet, reference):
    row=["| 设置 | 原 Oracle Acc@50 / mIoU | 选定 Oracle Acc@50 / mIoU | 救回 / 退化 |",
         "| --- | ---: | ---: | ---: |"]
    for s in SETTINGS:
        data=sheet[s]
        start,end=reference["pooled"],data["oracle"]["pooled"]
        row.append(f"| {LABELS[s]} | {start['acc50']:.2f} / {start['miou']:.2f} | "
                   f"{end['acc50']:.2f} / {end['miou']:.2f} | {data['rescued']} / {data['regressed']} |")
    return row


def main():
    pins=lock()
    results=read(RUN/"results.json")
    assert results["val_scored_after_freeze"]
    assert results["fit_lock"]["calibration"]==digest(RUN/"choice.json")
    assert results["fit_lock"]["runner"]==digest(HERE/"locked_width.py")
    source=results["source_choice"]
    assert not source["val_labels_read"]
    choices=source["choices"]
    official,oriented=(results["metrics"][k] for k in ("official","oriented"))
    before,after=(official["union"][k]["pooled"] for k in ("original","tuned"))
    lo,hi=official["union"]["acc50_ci"]
    mlo,mhi=official["union"]["miou_ci"]
    lines=[
        "# Lean Shared Extent · 深度窗口宽度校准","",
        "只替换先验深度窗的长度，令 $L'_z=\\alpha L_z$。比较 $\\alpha\\in\\{0.8,1.0,1.2\\}$。"
        "候选定义、Fit/Selection/Audit 划分、18 槽特征、Verifier 与损失均来自上一轮封存。没有新的 Qwen 调用。",
        "", "## 校准决策", "",
        "使用官方 Train 按录制分开的干净校准查询。Vehicle 758 条、Drone 922 条、Quadruped 781 条。"
        "单源模型只能使用本平台校准，Union 对三平台等权。先最大化候选 Oracle Acc@50，按 Oracle mIoU、"
        "Qwen 回退率、距原宽度的距离和 α 顺序破平。决策在读取 Val 标注或评分前封存。",
        "",
        "| 校准设置 | α | Oracle Acc@50 | Oracle mIoU | Qwen 回退率 | 选择 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in SETTINGS:
        for width,value in ARMS.items():
            d=source["calibration"][s][width]
            lines.append(f"| {LABELS[s]} | {value:.1f} | {d['acc50']:.2f} | {d['miou']:.2f} | "
                         f"{d['fallback_rate']:.2f} | {'是' if choices[s]==width else '—'} |")
    lines.extend([
        "", "## 官方 3EED Val", "",
        "只评估每个设置已经选定的宽度。需要重训的设置使用原预算，每个模型 1,536 步、每步 96 个视图。"
        "三平台共 9,694 条相同公开 Val 查询。每格为 Acc@25 / Acc@50 / mIoU（%）。",
        "", *full(official,choices), "",
        f"Union 的 Acc@50 为 {before['acc50']:.2f}% → {after['acc50']:.2f}%"
        f"（{after['acc50']-before['acc50']:+.2f} 个百分点，95% 区间 [{lo:+.2f}, {hi:+.2f}]）。"
        f"mIoU 为 {before['miou']:.2f}% → {after['miou']:.2f}%"
        f"（{after['miou']-before['miou']:+.2f} 个百分点，95% 区间 [{mlo:+.2f}, {mhi:+.2f}]）。",
        "",
        "Oracle 每条查询取其候选池最大真实 IoU。救回与退化按严格 IoU > 0.50 的状态变化计数。",
        "", *oracle_table(official,results["archive_oracle"]["official"]), "",
        "四种训练设置的合并 Acc@50 与 mIoU 点估计均有改善。Drone-only 的合并配对区间跨零。"
        "Union 净增加 122 条过线查询。其候选 Oracle Acc@50 增加 1.75 个百分点，最终 Acc@50 增加 1.26 个百分点。"
        "相对历史 Shared Extent 的 33.73%，调参后的 Acc@50 仍差 5.90 个百分点。",
        "",
        "置信区间按平台分层、录制成组重采样 5,000 次。公开 Val 有历史曝光，Drone 和 Quad 的独立录制数少。"
        "公开数据缺少 Vehicle 官方清单中的 4 段 Val。",
        "", "## 有向 IoU 补充", "", *full(oriented,choices), "", *oracle_table(oriented,results["archive_oracle"]["oriented"]),
        "", "## 复现", "", "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_lean_width_20261129",
        "for phase in predict choose; do",
        "    ../.venv/bin/python -u $study/calibrate.py \"$phase\"",
        "done",
        "for phase in train-banks train val-banks predict score; do",
        "    ../.venv/bin/python -u $study/tune.py \"$phase\"",
        "done",
        "../.venv/bin/python -u $study/export.py",
        "```", "",
        "[实验协议](PROTOCOL.json) · [封存宽度决策](choice.json) · [聚合结果](results.json) · "
        "[Lean 基线](../3eed_lean_shared_extent_20261129/REPORT_ZH.md)",
    ])
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(pins=pins, fit_lock=results["fit_lock"],
          outputs={n:digest(RUN/n) for n in ("REPORT_ZH.md","choice.json","results.json")},
          sources={p.name:digest(p) for p in sorted(HERE.glob("*.py"))},
          prediction_seals=results["prediction_seals"],checkpoints=results["checkpoints"]))
    print("Report and release seal saved.",flush=True)


if __name__=="__main__":
    main()
