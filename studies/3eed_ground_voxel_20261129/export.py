"""Summarize the independent geometry replacements and seal the report."""
from importlib.metadata import version
import platform
from pathlib import Path

from depth_data import ALL_ARMS, ARMS, PLATFORMS, PROTOCOL, RUN, SETTINGS, digest, lock, read, write
from score_table import NICE

HERE = Path(__file__).resolve().parent
LABELS = dict(baseline="Shared Extent", quantile_ground="Quantile Ground", voxel_binding="Voxel Binding")


def delta_table(official):
    ref = official["baseline"]
    ref_final = ref["settings"]["union"]["pooled"]
    ref_oracle = ref["oracle"]["pooled"]["miou"]
    lines = ["| 方法 | ΔAcc@50 | ΔmIoU | ΔOracle | Δ(Oracle − 最终) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        row = official[arm]
        final = row["settings"]["union"]["pooled"]
        oracle = row["oracle"]["pooled"]["miou"]
        d_acc = final["acc50"] - ref_final["acc50"]
        d_miou = final["miou"] - ref_final["miou"]
        d_oracle = oracle - ref_oracle
        lines.append(f"| {LABELS[arm]} | {d_acc:+.2f} | {d_miou:+.2f} | {d_oracle:+.2f} | {d_oracle-d_miou:+.2f} |")
    return lines


def diagnostic_tables(timing, controls):
    lines = ["| 平台 | 方法 | P50 / P90（ms） | P50 相对基线加速比 | 平均候选数 | C_ray / H / A |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for p in PLATFORMS:
        perf = timing["measurements"][p]
        for a in ALL_ARMS:
            t, c = perf[a], controls[p][a]
            routes = " / ".join(str(c["routes"].get(k, 0)) for k in ("C_ray", "H", "A"))
            speed = perf["baseline"]["p50_ms"] / t["p50_ms"]
            lines.append(f"| {NICE[p]} | {LABELS[a]} | {t['p50_ms']:.2f} / {t['p90_ms']:.2f} "
                         f"| {speed:.2f}× | {c['mean_candidates']:.2f} | {routes} |")
    lines.extend(["", "以下是 Union 核验器在共同有效查询上的垂直中心绝对误差中位数，单位为米。",
                  "", "| 方法 | Vehicle | Drone | Quadruped |", "| --- | ---: | ---: | ---: |"])
    for a in ALL_ARMS:
        cells = [f"{controls[p][a]['z_abs_error_union_median']:.3f}" for p in PLATFORMS]
        lines.append(f"| {LABELS[a]} | " + " | ".join(cells) + " |")
    return lines


def report(tables):
    provenance = lock()
    results, timing = (read(RUN / name) for name in ("results.json", "timing.json"))
    assert results["all_predictions_sealed_before_scoring"]
    assert results["lock"] == timing["lock"] == digest(RUN / "lock.json")
    assert set(results["model_receipts"]) == set(ARMS)
    assert all(set(rows) == set(SETTINGS) for rows in results["model_receipts"].values())
    assert timing["queries"] == 120
    official, oriented = (results["evaluation"][k] for k in ("official", "oriented"))
    tables.LABELS = LABELS
    lines = [
        "# Quantile Ground 与 Voxel Binding 的配对消融", "",
        "两组实验分别替换地面估计器和三维绑定器。对照为论文冻结的 Shared Extent。每组在 Vehicle-only、Drone-only、Quadruped-only 和平台均衡 Union 上分别训练，得到八个核验器。每个训练 1,536 步，每步 96 个视图，沿用同一录制级源域校准、候选构框、单层 Attention、软标签交叉熵与 Argmax。",
        "",
        "三个方法共用冻结 Qwen 的两次读出缓存。验证覆盖 9,694 条已曝光公开 Val 查询，其中 Vehicle 3,782、Drone 2,984、Quadruped 2,928。公开数据包缺少 Vehicle 官方清单中的 6 段 Train 和 4 段 Val。所有模型与预测先封存，再评估 Val。缺失预测按同一官方分母计零。",
        "", "## 官方 3EED 合并结果", "",
        "使用 Union 训练的核验器。Oracle 对每条查询取该方法候选池中的最高真实 IoU，属于离线诊断。表格使用百分数，差值使用百分点。",
        "", *tables.main_table(official), "", *delta_table(official),
        "", "候选 Oracle 反映候选生成的上限。Oracle 与最终分数的差距同时受候选分布及 Verifier 排序影响。",
        "", "两种替代的合并 Oracle 分别下降 1.74 和 4.02 个百分点，排序差距分别缩小 0.28 和 0.12 个百分点。两组的合并退化主要伴随候选上限下降。",
        "", "Quantile Ground 的 Drone mIoU 基本持平。Quad 的 mIoU 下降 2.53 个百分点，垂直中心绝对误差中位数从 0.169 m 增至 0.252 m，A 回退从 547 条增至 854 条。三平台的几何候选生成 P50 均未降低。",
        "", "Voxel Binding 将三平台几何候选生成 P50 降至基线的约 44%–74%。它在 Drone 上的 mIoU 提高 0.41 个百分点，但在 Vehicle 和 Quad 上分别下降 7.40 和 3.75 个百分点。Drone 的 P90 高于基线。这些点估计支持继续使用冻结的 Shared Extent。",
        "", "## 候选 Oracle", "", *tables.oracle_table(official),
        "", "## 四种训练设置", "",
        "各格依次为 Acc@25 / Acc@50 / mIoU（%）。", "", *tables.detail(official),
        "", "| 方法 | 六个跨平台方向等权宏平均 |", "| --- | ---: |",
        *(f"| {LABELS[a]} | {tables.compact(official[a]['cross_macro'])} |" for a in ALL_ARMS),
        "", "## 有向 3D IoU 补充", "", *tables.main_table(oriented),
        "", "各平台的有向候选 Oracle mIoU（%）。", "", *tables.oracle_table(oriented),
        "", *tables.detail(oriented),
        "", "## 几何成本与回退", "",
        "在与上轮相同的 120 条固定查询上交替执行三个版本。单进程 CPU 时间包含本地扫描读取、投影和候选构框。Qwen 与 Verifier 用时未计入。路径计数及候选均值取全量验证集。",
        "", *diagnostic_tables(timing, results["controls"]),
        "", "## 实现与复现", "",
        "- Quantile Ground 沿用每个 1 m 水平网格内的最低回波，以固定 0.20 分位拟合平面。对居中后的设计矩阵求分位数回归对偶线性规划。保留 25° 坡度有效性、0.20 m 前景阈值及底面锚定。已在 30 组合成数据上核对原始与对偶的最优损失。",
        "- Voxel Binding 使用固定 0.40 m 体素和 26 邻接。传回像素观测时使用同一体素归属。保留原地面估计、前景阈值、中央回波准入和 Top 3 区域得分。隔离路径中的 Selection 和 Audit 仅查询已建成的组件。已在 30 组合成数据上用全点对连通结果核对组件与回波查找。",
        "- 分位数与体素尺寸均在验证评分前锁定。三平台的 36 条源域预检查询用于核查构框可运行。不同分位数、体素宽度和邻接方式没有纳入本轮实验。",
        "", "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_ground_voxel_20261129",
        "../.venv/bin/python -u $study/experiment.py banks --workers 14",
        "for phase in train predict score timing report; do",
        "    ../.venv/bin/python -u $study/experiment.py \"$phase\"",
        "done", "```", "",
        "[实验协议](PROTOCOL.json) · [冻结基线](../3eed_shared_extent_table2_20261129/REPORT_ZH.md) · "
        "[官方数据成员清单](../3eed_table2_extent_20261129/DATA_MEMBERSHIP.csv.gz) · "
        "[聚合结果](results.json) · [计时](timing.json) · [封存回执](release-seal.json)"
    ]
    (RUN / "REPORT_ZH.md").write_text("\n".join(lines) + "\n")
    write(RUN / "release-seal.json", dict(lock=digest(RUN / "lock.json"), protocol=digest(PROTOCOL),
          baseline=provenance["baseline"], harness=provenance["harness"],
          code={f.name: digest(f) for f in sorted(HERE.glob("*.py"))},
          outputs={name: digest(RUN / name) for name in ("results.json", "timing.json", "REPORT_ZH.md")},
          software={"python": platform.python_version(), **{n: version(n) for n in ("numpy", "scipy", "torch")}},
          predictions=results["prediction_seals"], checkpoints=results["checkpoint_seals"]))
    print("Report exported and sealed", flush=True)
