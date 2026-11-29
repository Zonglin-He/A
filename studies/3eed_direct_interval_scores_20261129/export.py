"""Export the same-pool Acc@50 diagnosis and fixed-score comparison."""
from experiment import HERE, RUN, digest, lock, read, study, write

LABELS = dict(first_hit="首交点", interval="完整区间", half_interval="首交点与区间各半")
PLATFORM = dict(waymo="Vehicle", drone="Drone", quad="Quadruped")
METRICS = ("acc25", "acc50", "miou")


def main():
    state = lock()
    results = read(RUN / "results.json")
    assert results["lock"] == digest(RUN / "lock.json") and results["query_total"] == 9694
    assert results["nominated_before_val_scores"]
    archive = read(study.RUN / "results.json")["evaluation"]["official"]
    original = archive["direct"]
    count = lambda row: round(row["acc50"] * row["n"] / 100)
    n_hit, n_oracle = (count(original[name]["pooled"]) for name in ("selected", "oracle"))

    lines = [
        "# Direct Search 的 Acc@50 诊断与射线区间对照", "",
        f"在 9,694 条相同的公开 3EED Val 查询上，原始评分选出 {n_hit:,} 个超过 0.50 的框。"
        f"同一候选池有 {n_oracle:,} 条查询至少存在一个能过线的框，其中 {n_oracle-n_hit:,} 条被选框丢失。"
        "该差距由候选池上限和实际 Argmax 计算得到。",
        "", "| 平台 | 原始评分成功 | 同池 Oracle 成功 | 选框丢失 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for p, display in PLATFORM.items():
        a, b = (count(original[name]["per_platform"][p]) for name in ("selected", "oracle"))
        lines.append(f"| {display} | {a:,} | {b:,} | {b-a:,} |")

    lines += [
        "", "## 同候选池替换射线残差", "",
        "用框在射线上的可见首交 $t_-$ 与末交 $t_+$。原残差为 $|z-t_-|$，区间残差为 "
        "$\\max(t_- - z,z-t_+,0)$。折中版将两项取算术平均。三组用同一个二维 IoU、射线集合、"
        "0.30 m 指数尺度，以及同一个候选池和并列规则。未训练模型，没有新增 Qwen 调用。",
        "",
        "在 758 条 Vehicle Train 录制分离校准查询上，首交点、完整区间和折中的 Acc@50 分别为 "
        "28.76%、38.65%、31.93%。按预定规则，完整区间在读取 Val 标签前被提名。"
        "折中版本的 Val 结果是同轮预设诊断，尚未在独立数据上确认。",
    ]
    for kind, title in (("official", "官方 3EED"), ("oriented", "有向 IoU 补充")):
        table = results["metrics"][kind]
        lines += [
            "", f"## {title}", "",
            "各平台与合并列为 Acc@25 / Acc@50 / mIoU（%）。最后两列为相对首交点的合并配对 95% 区间，单位为百分点。",
            "",
            "| 残差 | Vehicle | Drone | Quadruped | 合并 | ΔAcc@50 区间 | ΔmIoU 区间 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, result in table.items():
            values = [result["by_platform"][p] for p in PLATFORM] + [result["pooled"]]
            cells = [" / ".join(f"{v[k]:.2f}" for k in METRICS) for v in values]
            limits = [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in (result["acc50_ci"], result["miou_ci"])]
            lines.append("| " + " | ".join([LABELS[arm], *cells, *limits]) + " |")

    lines += [
        "", "## 结论", "",
        "- 完整区间把合并 Acc@50 提至 22.01%，但 Drone 的 Acc@50 从 10.69% 降至 5.53%。有向合并 Acc@50 也下降。",
        "- 折中版合并 Acc@50 为 21.84%，净增加 133 条成功查询（199 条救回，66 条退化），mIoU 为 31.65%。三个平台的官方和有向 Acc@50 均有提升。与 Shared Extent 的 Acc@50 仍差 11.89 个百分点。",
        "- 区间允许真实回波落在框的内部，首交项保留对可见近表面的约束。这轮结果支持放宽首交深度的方式能影响阈值表现。它没有充分解释原来全部排序缺口。",
        "",
        "两种区间残差均用于开发对照。Val 此前有项目曝光。置信区间按平台分层、录制成组进行重采样；Drone 与 Quadruped 的独立录制少。论文登记仍采用封存的首交评分。",
        "", "## 复现", "", "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_direct_interval_scores_20261129",
        "../.venv/bin/python -u $study/experiment.py predict --workers 14",
        "../.venv/bin/python -u $study/experiment.py score",
        "../.venv/bin/python -u $study/export.py",
        "```", "",
        "[固定协议](PROTOCOL.json) · [聚合结果](results.json) · "
        "[原始 Direct Search 与 Oracle](../3eed_direct_physical_search_20261129/REPORT_ZH.md)",
    ]
    (RUN / "REPORT_ZH.md").write_text("\n".join(lines) + "\n")
    write(RUN / "release-seal.json", dict(pins=state,
          source_decision=digest(RUN / "source-decision.json"), selections=results["selection_seals"],
          code={f.name:digest(f) for f in sorted(HERE.glob("*.py"))},
          outputs={n:digest(RUN/n) for n in ("REPORT_ZH.md","results.json")}))
    print("Report and release seal saved.", flush=True)


if __name__ == "__main__":
    main()
