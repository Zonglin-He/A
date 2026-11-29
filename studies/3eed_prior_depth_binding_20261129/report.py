"""Export the matched 2x2 ablation with Oracle attribution and geometry timing."""
from depth_data import ALL_ARMS, ARMS, BASE, HERE, PLATFORMS, PROTOCOL, RUN, SETTINGS, digest, lock, read, write
from score_table import NICE, compact

LABELS=dict(baseline="冻结 Shared Extent",ground_free="Ground-Free",
            depth_binding="Depth-Binding",joint_simple="Joint-Simple")


def main_table(evaluation):
    out=["| 版本 | Acc@25 | Acc@50 | mIoU | Oracle mIoU | Oracle − 最终 |",
         "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for a in ALL_ARMS:
        row=evaluation[a]["settings"]["union"]["pooled"]
        oracle=evaluation[a]["oracle"]["pooled"]["miou"]
        out.append(f"| {LABELS[a]} | {row['acc25']:.2f} | {row['acc50']:.2f} | {row['miou']:.2f} | "
                   f"{oracle:.2f} | {oracle-row['miou']:.2f} |")
    return out


def detail(evaluation):
    out=["| 版本 | 训练域 | Vehicle Val | Drone Val | Quadruped Val | 合并 Val | 平台等权宏平均 |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for a in ALL_ARMS:
        for source,row in evaluation[a]["settings"].items():
            cells=[row["per_platform"][t] for t in PLATFORMS]+[row["pooled"],row["macro"]]
            out.append(f"| {LABELS[a]} | {NICE[source]} | "+" | ".join(compact(v) for v in cells)+" |")
    return out


def oracle_table(evaluation):
    lines=["| 版本 | Vehicle | Drone | Quadruped | 合并 |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for a in ALL_ARMS:
        m=evaluation[a]["oracle"]
        v=[m["per_platform"][p]["miou"] for p in PLATFORMS]+[m["pooled"]["miou"]]
        lines.append(f"| {LABELS[a]} | "+" | ".join(f"{x:.2f}" for x in v)+" |")
    return lines


def main():
    provenance=lock()
    results=read(RUN/"results.json")
    assert results["lock"]==digest(RUN/"lock.json") and results["all_predictions_sealed_before_scoring"]
    timing=read(RUN/"timing.json")
    assert timing["lock"]==results["lock"] and timing["queries"]==120
    official,oriented=(results["evaluation"][k] for k in ("official","oriented"))
    ref=official["baseline"]
    m0=ref["settings"]["union"]["pooled"]["miou"]
    o0=ref["oracle"]["pooled"]["miou"]
    lines=[
        "# 先验引导深度绑定 · 3EED 配对消融",
        "",
        "冻结 Shared Extent 作 2×2 对照，分别移除地面估计与过滤、改用 Qwen 尺寸给定宽度的光轴深度窗，以及同时应用两者。三种变体各自在 Vehicle-only、Drone-only、Quadruped-only 和均衡 Union 上训练，使用同一 Qwen 缓存、构框器、核验器、软标签交叉熵和录制划分。12 个核验器均训练 1,536 步，每步 96 个视图。Union 每步从三个平台各取 32 个视图。评估覆盖 9,694 条已曝光公开 Val 查询，分母为 Vehicle 3,782、Drone 2,984、Quadruped 2,928。公开数据包缺少 Vehicle 官方清单中的 6 段 Train 和 4 段 Val。",
        "",
        "## 官方 3EED 合并指标",
        "",
        "最终结果取 Union 训练的核验器。Oracle 对每条查询取该方法的候选最高 IoU，与核验器来源无关。缺少预测的查询以 0 计入。表内单位为 %，差距单位为百分点。",
        "",
        *main_table(official),
        "",
        "| 版本 | Δ最终 mIoU | ΔOracle mIoU | Δ(Oracle − 最终) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for a in ARMS:
        m=official[a]["settings"]["union"]["pooled"]["miou"]
        o=official[a]["oracle"]["pooled"]["miou"]
        lines.append(f"| {LABELS[a]} | {m-m0:+.2f} | {o-o0:+.2f} | {(o-m)-(o0-m0):+.2f} |")
    lines.extend(["","上表把最终分数的变化拆成候选池上界的变化和距离上界的变化。两项受候选分布和训练共同影响。",
                  "", "Ground-Free 的合并 Oracle 下滑 5.73 个百分点，解释了大部分退化。Depth-Binding 的 Oracle 下降 1.43 个百分点，距 Oracle 的差距扩大 1.06 个百分点。Joint-Simple 的 Oracle 下降 3.00 个百分点，距 Oracle 的差距扩大 1.41 个百分点。",
                  "", "Joint-Simple 在 Quadruped 上的 Oracle 从 35.08% 升至 35.66%，Union 核验器的最终 mIoU 从 30.01% 降至 29.24%。这一子集仍有较好的候选，但现有排序未兑现候选上限。三种变体在四个训练设置下的合并 mIoU 和 Acc@50 均低于 Shared Extent。",
                  "","## 各平台的候选 Oracle mIoU","",*oracle_table(official),
                  "","## 四种训练设置",
                  "", "各格为 Acc@25 / Acc@50 / mIoU（%）。","",*detail(official),
                  "","| 版本 | 六个单源跨平台方向等权宏平均 |",
                  "| --- | ---: |"])
    for a in ALL_ARMS:
        lines.append(f"| {LABELS[a]} | {compact(official[a]['cross_macro'])} |")
    lines.extend(["","## 有向 3D IoU 补充","",*main_table(oriented),
                  "","各平台的有向候选 Oracle mIoU（%）。","",*oracle_table(oriented),
                  "",*detail(oriented),"","## 证据路径","",
                  "各格依次为 C_ray / H / A 查询数。其余查询走原生 Qwen 或缺少有效输入。",
                  "","| 版本 | Vehicle | Drone | Quadruped |",
                  "| --- | ---: | ---: | ---: |"])
    for a in ALL_ARMS:
        routes=[results["controls"][p][a]["routes"] for p in PLATFORMS]
        counts=[" / ".join(str(row.get(r,0)) for r in ("C_ray","H","A")) for row in routes]
        lines.append(f"| {LABELS[a]} | "+" | ".join(counts)+" |")
    lines.extend(["","## 几何构建成本","",
                  "120 条固定查询依次交替各实现。单进程 CPU 候选生成包含本地读取与投影，不计 Qwen、核验器或训练。P50 与 P90 的单位为 ms。",
                  "","| 平台 | 版本 | P50 / P90 | 全量有效候选均值 |",
                  "| --- | --- | ---: | ---: |"])
    for p,arms in timing["measurements"].items():
        for a,t in arms.items():
            n=results["controls"][p][a]["mean_candidates"]
            lines.append(f"| {NICE[p]} | {LABELS[a]} | {t['p50_ms']:.2f} / {t['p90_ms']:.2f} | {n:.2f} |")
    lines.extend(["","## 垂直中心偏差","",
                  "以各方法均有有效预测的配对查询统计。每个格中第一个数是预测中心减 GT 中心的有符号中位数，第二个是绝对误差中位数，单位为米。使用 Union 权重。这项结果覆盖全部有效查询，未按实际可见物体高度分层。",
                  "","| 版本 | Vehicle | Drone | Quadruped |",
                  "| --- | ---: | ---: | ---: |"])
    for a in ALL_ARMS:
        c=[results["controls"][p][a] for p in PLATFORMS]
        cells=[f"{v['z_error_union_median']:+.2f} / {v['z_abs_error_union_median']:.2f}" for v in c]
        lines.append(f"| {LABELS[a]} | "+" | ".join(cells)+" |")
    lines.extend([
        "", "## 实现与复现", "",
        "深度跨度使用 Qwen 原始三维尺寸乘以相机旋转的光轴绝对投影。对每个二维窗的 Fit 像素栅格回波按深度排序，双指针找最大计数闭区间。平局使用较近的起始深度，删除已分配回波后继续搜索。维持原五中央回波准入和每个物理支持至少八点。保留地面的版本先按原 0.20 m 前景阈值筛除回波。无地面版本沿用最低实测竖直坐标作为构框底面。",
        "",
        "联合版本在真实查询的预检中通过禁止地面估计、模型采样和层次聚类函数的测试。实验保留原车辆准入、证据路由、候选构框及 Selection 保护。历史 Shared Extent 的最终分数在本轮评分逐平台复核。所有模型和预测封存后才评估 Val 真值与 Oracle。",
        "",
        "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_prior_depth_binding_20261129",
        "../.venv/bin/python -u $study/depth_data.py waymo-train drone-train quad-train waymo-val drone-val quad-val --workers 14",
        "../.venv/bin/python -u $study/run.py train",
        "../.venv/bin/python -u $study/run.py predict",
        "../.venv/bin/python -u $study/run.py score",
        "../.venv/bin/python -u $study/measure.py",
        "../.venv/bin/python -u $study/report.py",
        "```", "",
        "[实验协议](PROTOCOL.json) · [正式冻结基线](../3eed_shared_extent_table2_20261129/REPORT_ZH.md) · [官方数据成员清单](../3eed_table2_extent_20261129/DATA_MEMBERSHIP.csv.gz) · [聚合结果](results.json) · [计时](timing.json) · [封存回执](release-seal.json)"])
    path=RUN/"REPORT_ZH.md"
    path.write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(lock=digest(RUN/"lock.json"),protocol=digest(PROTOCOL),
          baseline=provenance["baseline"],outputs={f:digest(RUN/f) for f in ("REPORT_ZH.md","results.json","timing.json")},
          code={f.name:digest(f) for f in HERE.glob("*.py")},predictions=results["prediction_seals"],
          checkpoints={a:{k:v["checkpoint"] for k,v in p.items()} for a,p in results["model_receipts"].items()}))
    print("Report written",flush=True)


if __name__=="__main__":
    main()
