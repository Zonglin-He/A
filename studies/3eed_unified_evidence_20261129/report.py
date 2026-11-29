"""Write the two-arm geometry study report and its provenance receipt."""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

from banks import ARMS, HERE, PLATFORMS, PROTOCOL, RUN, TABLE, digest, read, write
from score_table import compact

NAME=dict(frozen="冻结 Tree-Direct",extent="Unified Extent",evidence="Unified Evidence")
DISPLAY=dict(waymo="Vehicle",drone="Drone",quad="Quadruped")
METHODS=tuple(NAME)


def table(details):
    result=["| 方法 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in METHODS:
        by_platform=details["by_platform"][method]
        metrics=[compact(by_platform[p]) if p in by_platform else "—" for p in PLATFORMS]
        metrics.extend(compact(details[k][method]) for k in ("pooled","macro"))
        result.append("| "+NAME[method]+" | "+" | ".join(metrics)+" |")
    return result


def totals(data, arm, key):
    return sum(v[arm]["counts"].get(key,0) for v in data["counters"].values())


def score_with_taxonomy():
    sys.path.insert(0,str(HERE))
    import evaluate

    assert Path(evaluate.__file__).resolve()==HERE/"evaluate.py"
    motor=evaluate.MOTOR | {"othervehicle"}
    with patch.object(evaluate,"MOTOR",motor):
        evaluate.score()
    path=RUN/"results.json"
    write(path,dict(read(path),motor_gt_classes=sorted(motor)))


def main():
    data=read(RUN/"results.json")
    assert data["all_predictions_sealed_before_val_labels"] and data["protocol"]==digest(PROTOCOL)
    assert "othervehicle" in data["motor_gt_classes"]
    official=data["metrics"]["official"]
    b=official["pooled"]["frozen"]
    lines=["# 3EED · 共享观测区间与统一证据恢复","",
           "在公开 3EED 的 9,694 条 Val 上，用冻结 Tree-Direct 作配对对照。只比较 Unified Extent 与 Unified Evidence 两种几何改动。每个变体使用相同 Vehicle-only 官方源域、录制划分、五视图和 1,536 步预算。两次 Qwen 读出、层次绑定、90° 姿态、14 维节点特征、8 维关系特征、单层 Attention 和直接排序沿用冻结配置。",
           ""]
    for a in ARMS:
        x=official["pooled"][a]
        lines.append(f"- **{NAME[a]}** 的合并 mIoU 为 {x['miou']:.2f}%，相对冻结对照 {x['miou']-b['miou']:+.2f} pp。Acc@50 变化 {x['acc50']-b['acc50']:+.2f} pp。")
    lines.extend(["","## 官方 3EED 评分","",
                  "各格为 Acc@25 / Acc@50 / mIoU（%）。",
                  "",*table(official),"","## 补充有向 IoU","",*table(data["metrics"]["oriented"]),
                  "","## GT 类别分层","",
                  "类别只在预测封存后用于分析。Waymo 的 othervehicle 按机动车统计。公开标注中的类别分布如下。"])
    for p,c in data["categories"].items():
        lines.extend(["",f"- {DISPLAY[p]} "+ "，".join(f"{name} {count:,}" for name,count in sorted(c.items()))])
    for group,title in (("motor","机动车"),("nonmotor","非机动车")):
        scope=data["groups"]["official"][group]
        counts=scope["by_platform"]["frozen"]
        n=scope["pooled"]["frozen"]["n"]
        lines.extend(["",f"### {title} · {n:,} 条","",
                      "各平台分母为 "+"、".join(f"{DISPLAY[p]} {counts[p]['n']:,}" for p in PLATFORMS if p in counts)+"。",
                      "",*table(scope)])
        rows=data["groups"]["oriented"][group]["pooled"]
        lines.extend(["", "有向 IoU 的合并结果为 "+"，".join(f"{NAME[k]} {compact(rows[k])}" for k in METHODS)+"。"])

    lines.extend(["","## 区间和射线审计","",
                  "保留 13 个候选的上限。主区域的 PCA 与 Qwen 原始方向各取先验投影、区间下界和参考上界。两个 90° 假设各取先验投影。替代区域给出两个姿态候选，Unified Evidence 可用每个替代区域自己的 Selection 投影。",
                  "",
                  "Unified Extent 沿用原证据路径。Unified Evidence 对各类别使用同一个 Fit-only 树，有物理区域时构框，存在首交观测时增加投影。无区域时根据可用中央深度生成基础候选，低于已有五回波门槛时保留 Qwen。",
                  "",
                  "| 方法 | 推理求交调用 | 有效区间 | 查询有可审计的框对 | 独立审计中变化的射线实例 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for k in METHODS:
        i,a,c=(totals(data,k,m) for m in ("intervals","audit_rays","audit_changes"))
        query_count=totals(data,k,"audit_queries")
        lines.append(f"| {NAME[k]} | {totals(data,k,'ray_casts'):,} | {f'{i:,}' if k!='frozen' else '—'} | "
                     f"{f'{query_count:,}' if a else '—'} | {f'{c:,} / {a:,}' if a else '—'} |")
    lines.extend(["",
                  "审计仅比较实际发生几何调整的候选与其参考框。各次投影共享 Selection 来构造区间，并在该组射线上核对首交。Audit 单独比较命中状态与深度，统计不反馈给候选、核验器或最终选择。Unified Extent 的 H/A 延续原整样本回退，因此独立 Audit 的分母只计其隔离式拟合路径。两种变体的 Selection 首交验证均可在数值检查失败时回退。审计同一条射线可用于多个框对，记录的是射线实例。",
                  "",
                  "## 损失等价与复现","",
                  "批量软标签交叉熵等于原风险系数为零的 KL 加目标熵。用两组各 96 个真实源域训练视图核对，logits 梯度的最大绝对误差均为 0。",
                  "",
                  "本轮评测沿用已曝光的公开 Val。正式 Tree-Direct 的配置、权重和预测保留封存版本。3EED 官方评分和有向补充评分复用了同一适配器。", "",
                  "```bash","export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
                  "study=studies/3eed_unified_evidence_20261129",
                  "../.venv/bin/python -u $study/banks.py waymo-train waymo-val drone-val quad-val --workers 14",
                  "../.venv/bin/python -u $study/evaluate.py train",
                  "../.venv/bin/python -u $study/evaluate.py predict",
                  "../.venv/bin/python -u $study/report.py --score",
                  "```","",
                  "[冻结 Tree-Direct 四源评估](../3eed_tree_direct_table2_20261129/REPORT_ZH.md) · [实验协议](PROTOCOL.json) · [聚合结果](results.json) · [校验回执](release-seal.json)"])
    output=RUN/"REPORT_ZH.md"
    output.write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(protocol=digest(PROTOCOL),bank_lock=digest(RUN/"lock.json"),
          outputs={f:digest(RUN/f) for f in ("results.json","REPORT_ZH.md")},
          code={p.name:digest(p) for p in HERE.glob("*.py")},baseline=digest(TABLE/"release-seal.json"),
          predictions={p:digest(RUN/"predictions"/f"{p}.seal.json") for p in PLATFORMS}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--score",action="store_true")
    if parser.parse_args().score:
        score_with_taxonomy()
    main()
