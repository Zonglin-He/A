"""Write the frozen main table, reproducibility report, and initial paper sections."""
from prepare import HERE, LOCK, PLATFORMS, PROTOCOL, RUN, SETTINGS, TABLE, digest, locked, read, write
from score_table import NICE, compact, table


METHODS=("frozen_qwen",*SETTINGS)
ENGLISH_NAMES={"frozen_qwen":"Frozen Qwen",**{p:f"Shared Extent ({NICE[p]}-only)" for p in PLATFORMS},
               "union":"Shared Extent (Union)"}

METHOD=r"""# Shared Extent for Cross-Platform 3D Visual Grounding

## Method

Given an image, a calibrated LiDAR scan and a referring expression, we generate a small set of physical box hypotheses and rank them jointly. Two independent reads of frozen Qwen3-VL-4B-Instruct provide the 2D grounding window and the 3D prior. The 3D prior supplies the dimensions and a heading hypothesis. The verifier is the only trained component.

### Physical hypothesis generation

We bind the 2D window to the scan by scoring regions in a hierarchy built on the foreground 8-nearest-neighbor graph. The cost of an edge is $w_{ij}=\max(\|p_i-p_j\|_2,\sigma_i,\sigma_j)$, with $\sigma_i$ the fourth-neighbor distance. A minimum spanning forest preserves the connected components across edge thresholds. We merge equal-cost edges before scoring each new component. The score balances the number of fit returns inside the 2D window, $h_R$, against the total associated fit returns, $e_R$.

$$
\mathcal R=\operatorname{Top3}_{R\in\mathcal T_{\mathrm{valid}}}\frac{h_R^2}{e_R}.
$$

A region, heading and extent define a box through $\mathcal A(R,\theta,D)$. In the local axes of a reference box, the anchor $a_j$ and mode $\eta_j\in\{-1,0,1\}$ fix a face or the axis center. Changing the extent to $D_j$ places its center at

$$
c_j=a_j+\frac{\eta_jD_j}{2}.
$$

For each natural heading of the primary region, PCA or Qwen, we build one interval $\mathcal I_\theta=[D_{\min},D^0]$ from the reference box, contained support returns and first intersections on the Selection rays. Its representative extents are the lower endpoint, the Qwen prior projected into the interval, and the reference extent.

$$
D\in\left\{D_{\min},\operatorname{clip}(D^Q,\mathcal I_\theta),D^0\right\}.
$$

The two heading hypotheses rotated by $90^\circ$ contribute their prior projections. The second and third physical regions contribute anchored heading alternatives, and the low-evidence path can contribute a base candidate. We deduplicate geometric hypotheses and retain at most 13. We verify first-hit consistency on the Selection rays for each changed projection. The evidence paths retain motor-vehicle admission to the isolated fitting route, region-based recovery when that route is unavailable, and depth or prior recovery when region evidence is insufficient.

### Relational hypothesis reasoning

We represent each candidate by 14 features describing its point support, ray consistency, image projection and agreement with the Qwen prior. The eight features of each ordered pair encode oriented IoU, normalized relative center, log extent ratios and axial heading agreement. A single multihead relation attention block adds the pair features to the attention logits and the values. Suppressing the head index, the update is

$$
\alpha_{ij}=\operatorname{softmax}_{j}\left(\frac{q_i^\top k_j}{\sqrt{d_h}}+W_b e_{ij}\right),\qquad
z_i=\sum_j\alpha_{ij}(v_j+W_v e_{ij}).
$$

A scalar head produces $s_i$. We train the 160,705-parameter verifier with cross entropy against an IoU-derived distribution over valid candidates. The training IoU uses oriented candidate and ground-truth geometry.

$$
p_i=\operatorname{softmax}_i\!\left(\operatorname{IoU}_{3D}(B_i,B_{\mathrm{GT}})/0.05\right),\qquad
\mathcal L=-\sum_i p_i\log \operatorname{softmax}_i(s).
$$

At inference we select the valid candidate with the highest score, $B^*=B_{\arg\max_i s_i}$.
"""


def english_table(sheet):
    cols=("Vehicle Val","Drone Val","Quadruped Val","Pooled Val","Platform macro")
    result=["| Training setting | "+" | ".join(cols)+" |",
            "| --- | "+" | ".join(["---:"]*len(cols))+" |"]
    for k in METHODS:
        cells=[sheet["platforms"][k][p] for p in PLATFORMS]
        cells.extend(sheet[p][k] for p in ("union_pooled","platform_macro"))
        result.append(f"| {ENGLISH_NAMES[k]} | "+" | ".join(compact(v) for v in cells)+" |")
    return "\n".join(result)


def directions(sheet):
    rows=["| 迁移方向 | Frozen Qwen | Shared Extent |","| --- | ---: | ---: |"]
    for direction,score in sheet["transfers"].items():
        s,t=direction.split("_to_")
        rows.append(f"| {NICE[s]} → {NICE[t]} | {compact(score['frozen_qwen'])} | {compact(score['ours'])} |")
    return "\n".join(rows)


def write_paper(payload):
    official=payload["evaluation"]["official"]
    oriented=payload["evaluation"]["oriented"]
    base,ours=(official["cross_macro"][k] for k in ("frozen_qwen","ours"))
    union=official["union_pooled"]["union"]
    transfers=official["transfers"]
    derived_gain=ours["miou"]-base["miou"]
    dominates=all(v["ours"]["miou"]>v["frozen_qwen"]["miou"] for v in transfers.values())
    gap_vehicle=transfers["drone_to_waymo"]["ours"]["miou"]-transfers["quad_to_waymo"]["ours"]["miou"]
    gap_drone=transfers["waymo_to_drone"]["ours"]["miou"]-transfers["quad_to_drone"]["ours"]["miou"]
    paragraphs=[
        METHOD.rstrip(),
        "## Experiments",
        "We follow the single-object protocol in 3EED Table 2. We train four verifiers on Vehicle-only, Drone-only, Quadruped-only and Union. Each uses 1,536 optimizer steps with batch size 96. Union samples 32 views per platform per step. Checkpoint selection uses oriented mIoU on a recording-disjoint calibration split drawn from the official Train split. The Qwen weights and candidate generator are fixed across all settings. We score all available official Val examples after sealing predictions. We reused the existing Shared Extent Vehicle-only checkpoint and verified all 9,694 validation predictions against its archive. [3EED paper](https://project-3eed.github.io/static/images/paper.pdf)",
        "The released validation set contains 3,782 Vehicle, 2,984 Drone and 2,928 Quadruped queries. The public archive is missing six listed Vehicle training recordings and four validation recordings. Each cell below reports Acc@25 / Acc@50 / mIoU in percent under the official protocol. Pooled Val weights queries equally and Platform macro weights platforms equally. Both methods supply their predicted boxes to the same official scoring adapter. For the supplementary oriented metric we retain each prediction's orientation and use the loader's seven-field ground-truth geometry.",
        english_table(official),
        "## Results",
        f"The equal-weight average over the six single-source transfer directions is {compact(ours)} for Shared Extent and {compact(base)} for Frozen Qwen. Mean IoU improves by {derived_gain:.2f} percentage points."
        + (" Shared Extent improves mIoU in each of the six directions." if dominates else ""),
        f"The Union verifier reaches {union['miou']:.2f}% mIoU and {union['acc50']:.2f}% Acc@50 on the pooled set. In the supplementary oriented evaluation it reaches {oriented['union_pooled']['union']['miou']:.2f}% mIoU. Holding the target platform fixed, Quadruped-only scores {gap_vehicle:.2f} points below Drone-only on Vehicle Val and {gap_drone:.2f} points below Vehicle-only on Drone Val. The shared-target comparisons account for the different difficulty of the available transfer destinations.",
        "In the paired Vehicle-only geometry ablation, sharing the Selection interval reduced ray-intersection calls from 112,356 to 89,847. In the isolated fitting path, 99.75% of the audited ray instances retained the same first-hit state and depth. This measured consistency is restricted to audited reference–candidate pairs. [Geometry ablation](../3eed_unified_evidence_20261129/REPORT_ZH.md)",
        "Earlier development used the released Val recordings. The comparison against native Frozen Qwen measures the effect of the full framework, including LiDAR and the learned verifier."
    ]
    (RUN/"PAPER_METHOD_RESULTS.md").write_text("\n\n".join(paragraphs)+"\n")


def main():
    contract=locked()
    results=RUN/"results.json"
    r=read(results)
    assert r["freeze"]==digest(LOCK) and r["all_target_predictions_sealed"] and r["vehicle_prediction_matches"]==9694
    official,oriented=(r["evaluation"][k] for k in ("official","oriented"))
    for sheet in (official,oriented):
        assert len(sheet["transfers"])==6 and all(m["n"]==9694 for m in sheet["union_pooled"].values())
    main_table=RUN/"MAIN_TABLE_ZH.md"
    main_table.write_text("# Shared Extent · 3EED 正式主表\n\n各格为 Acc@25 / Acc@50 / mIoU（%）。\n\n"
                          +table(official)+"\n"+directions(official)+"\n")
    lines=[
        "# 冻结 Shared Extent · 3EED Table 2",
        "",
        "最终方法为冻结双读出的 Qwen、层次绑定、共享观测区间、原证据路径和单层 Attention 直接排序。四个设置以同一架构、损失和预算训练。Vehicle-only 权重与既有共享区间试验一致，全部 9,694 条 Val 预测逐框复核。Drone-only、Quadruped-only 和 Union 使用各自官方 Train 与固定录制校准。Union 每步从三个平台各采样 32 个视图。",
        "",
        "各格依次为 Acc@25 / Acc@50 / mIoU（%）。",
        "",
        "## 官方 Table 2",
        "",
        table(official),
        directions(official),
        "",
        "## 补充有向 3D IoU",
        "",
        table(oriented),
        directions(oriented),
        "",
        "## 训练封存",
        "",
        "| 训练设置 | 选定轮次 | 更新步数 | 视图呈现 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for p,model in r["models"].items():
        lines.append(f"| {NICE[p]} | {model['selected']['epoch']} | {model['steps']:,} | {sum(model['presentations'].values()):,} |")
    lines.extend([
        "",
        "评估覆盖 Vehicle 3,782 条、Drone 2,984 条及 Quadruped 2,928 条公开 Val 查询。公开包缺少 Vehicle 官方录制清单中的 6 段 Train 和 4 段 Val。该 Val 已用于项目开发。预测先封存，再使用官方标注评分。原 Tree-Direct 四源表保留存档。",
        "",
        "## 复现",
        "",
        "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "study=studies/3eed_shared_extent_table2_20261129",
        "../.venv/bin/python -u $study/prepare.py freeze",
        "../.venv/bin/python -u $study/prepare.py build",
        "../.venv/bin/python -u $study/run.py train waymo drone quad union",
        "../.venv/bin/python -u $study/run.py predict",
        "../.venv/bin/python -u $study/run.py score",
        "../.venv/bin/python -u $study/export.py",
        "```",
        "",
        "[论文主表](MAIN_TABLE_ZH.md) · [英文 Method 与 Results](PAPER_METHOD_RESULTS.md) · [正式冻结登记](METHOD_LOCK.json) · [训练配置](PROTOCOL.json) · [聚合结果](results.json) · [官方数据清单](../3eed_table2_extent_20261129/DATA_MEMBERSHIP.csv.gz)",
    ])
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
    write_paper(r)
    outputs=("REPORT_ZH.md","MAIN_TABLE_ZH.md","PAPER_METHOD_RESULTS.md","results.json")
    write(RUN/"release-seal.json",dict(lock=digest(LOCK),training=digest(PROTOCOL),table2=contract["table2"],
          outputs={n:digest(RUN/n) for n in outputs},scripts={f.name:digest(f) for f in HERE.glob("*.py")},
          predictions=r["prediction_seals"],checkpoints={p:m["checkpoint"] for p,m in r["models"].items()}))
    print("Shared Extent paper artifacts exported",flush=True)


if __name__=="__main__":
    main()
