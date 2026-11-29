"""Export the standalone paper comparison and experimental sections."""
import gzip
import json
from pathlib import Path

import numpy as np

from verifier_trials import HERE, RUN, PLATFORMS, P0, P1, P2, base, read, write, digest

NAMES=dict(waymo="Vehicle",drone="Drone",quad="Quad",union="Union",pooled="合并")
METRIC=("acc25","acc50","miou")
PAPER = {
    "BUTD-DETR": ((63.41,40.88),(44.20,8.28),(43.14,20.94),(51.41,24.80)),
    "EDA": ((65.50,41.80),(46.00,8.60),(44.00,21.50),(52.46,25.02)),
    "WildRefer": ((51.51,10.12),(50.27,9.85),(45.36,20.29),(49.27,13.11)),
    "3EED": ((80.86,50.11),(53.45,9.75),(53.31,24.08),(63.84,29.66)),
}


def triple(v):
    return " / ".join(f"{v[k]:.2f}" for k in METRIC)


def markdown(path, lines):
    (HERE/path).write_text("\n".join(lines)+"\n")


def main_table(core,external,upstream):
    rows=["# 4.2 Comparison with Existing Methods", "",
          "以下只列公开方法、冻结基础模型和 Lean Shared Extent。分开报告论文引用行与基于发布预测的逐条重评。所有指标为百分比。", "",
          "## Union 训练主表", "", "每个分数格为 Acc@25 / Acc@50 / mIoU。SGV 独立标注推理期验证和目标域适应。",
          "", "| 方法 | 视觉输入 | 3EED 源域监督 | 目标域适应 | 任务新增可训练参数 | 分母 | Vehicle | Drone | Quad | 合并 | 来源 |",
          "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |"]
    for m,scores in PAPER.items():
        inputs="点云与点色配置" if m=="3EED" else ("原方法 RGB + LiDAR，转接输入未公布" if m=="WildRefer" else "LiDAR，彩图配置未公布")
        cells=" | ".join(f"{a:.2f} / {b:.2f} / —" for a,b in scores)
        rows.append(f"| {m} | {inputs} | 已监督 | 无目标域自训练 | 未核实 | 原文未给逐查询分母 | {cells} | [3EED Table 2](https://project-3eed.github.io/static/images/paper.pdf) |")
    rows += ["| SGV-I | RGB 语义验证 + LiDAR 度量假设 | 源域模型 | 推理验证 | 未核实 | 未核实 | — | — | — | — | [BMVC 2026](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01138.html) |",
             "| SGV-I + ST3D++ + SGV-T | RGB + LiDAR | 源域模型 | **目标域伪标签自训练** | 未核实 | 未核实 | — | — | — | — | [BMVC 2026](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01138.html) |"]
    for m,input_,supervised,params,values,combined in (
        ("Frozen Qwen3-VL-4B","RGB","无任务监督","0",upstream["platforms"]["frozen_qwen"],upstream["union_pooled"]["frozen_qwen"]),
        ("**Ours**","RGB + LiDAR","源域仅训练 Verifier","160,705",core["scored"]["equivalent_attention"]["union"]["per_platform"],core["scored"]["equivalent_attention"]["union"]["pooled"])):
        cells=[triple(values[p]) for p in PLATFORMS]
        rows.append(f"| {m} | {input_} | {supervised} | 无 | {params} | 9,694 | " + " | ".join(cells) + f" | {triple(combined)} | 当前官方评分器 |")
    rows += ["", "公开 Val 的可用分母为 3,782 / 2,984 / 2,928。Vehicle 清单中四段录制未随公开包发布。原论文 Table 2 只刊出单目标 Acc@25 / Acc@50。"
             "原文的 platform-aware preprocessing 与目标域伪标签自训练分开标注。原文表格的训练设置、模态、分母及聚合方法与本地不全相同。",
             "SGV 的可验证公开摘要给出相对增量，缺少可核对到当前分母的绝对指标或权重。留空等待原论文结果或逐例资产。", "",
             "## 原作者 3EED 的同查询配对重评", "",
             "匹配键为平台、录制、帧和规范化指代文本。发布器每帧只保留一个预测，Vehicle 另有 1,078 个不同文本的本地查询，未纳入配对子集。"
             "发布框为官方评分坐标下的轴对齐框。按官方 rotated-vs-aligned 评价器重评。", "",
             "| 平台 | 匹配数 / 本地分母 | 3EED 作者发布预测 | Ours |", "| --- | ---: | ---: | ---: |"]
    for p in (*PLATFORMS,"pooled"):
        e=external["matches"][p]
        total=e.get("total",9694)
        rows.append(f"| {NAMES[p]} | {e['ours']['n']:,} / {total:,} | {triple(e['original_3eed'])} | {triple(e['ours'])} |")
    pair=external["paired"]
    rows += ["", f"Ours − 3EED 在配对子集的 mIoU 95% CI 为 [{pair['miou_ci'][0]:+.2f}, {pair['miou_ci'][1]:+.2f}] pp。"
              f"Acc@50 区间为 [{pair['acc50_ci'][0]:+.2f}, {pair['acc50_ci'][1]:+.2f}] pp。按平台分层、录制成组。"
              "对照采用发布的权重推理结果，复算与其归档 IoU 的最大逐例差小于 0.00004。",
              "[官方发布预测](https://huggingface.co/datasets/RRRong/3EED/blob/main/baseline_ckpt_pred.zip) · [配对结果](external_3eed.json)","",
              "[四源矩阵、机制、消融与复现](PAPER_EXPERIMENTS_ZH.md) · [实验清单](CHECKLIST_ZH.md)"]
    markdown("MAIN_TABLE_ZH.md",rows)


def matrix(kind,core,old):
    rows=[f"### {kind}", "", "| Ours 训练源 | Vehicle | Drone | Quad | 查询加权 | 平台等权 |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    native=old["platforms"]["frozen_qwen"]
    n=[native[p] for p in PLATFORMS]+[old["union_pooled"]["frozen_qwen"],old["platform_macro"]["frozen_qwen"]]
    rows.append("| Frozen Qwen | "+" | ".join(map(triple,n))+" |")
    for p, v in core["scored"]["equivalent_attention"].items():
        cells=[v["per_platform"][t] for t in PLATFORMS]+[v["pooled"],v["macro"]]
        rows.append(f"| {NAMES[p]} | "+" | ".join(map(triple,cells))+" |")
    rows.append("")
    rows.append(f"六个纯跨平台方向等权平均为 **{triple(core['six_cross_macro']['equivalent_attention'])}**。单候选诊断为 {triple(core['six_cross_macro']['single'])}。")
    return rows


def report(core, old, analysis, stress, additional, mono, efficiency, transfer):
    q=analysis["pooled"]
    official=q["by_kind"]["official"]
    a=official["ambiguity"]
    t=official["trials"]
    lines=["# 4. Lean Shared Extent 论文实验", "", "## 4.1 Experimental Setup", "",
           "本文的 Ours 使用冻结 Qwen3-VL-4B 的两次独立 RGB 读出与校准的单帧 LiDAR。地面阈值统一 0.20 m，深度窗用先验跨度的 0.8 倍，至少 5 个支持点，最多 18 个候选，软标签温度 0.025。"
           "原参考框的尺寸上限是 Qwen 直立化尺寸。保留观测见证的候选只能在该框内收缩。严重低估时，该候选族不能向外恢复。"
           "源域按录制分割训练和校准，Union 每步均分三个平台。每个匹配模型 1,536 次更新，每步 96 个视图。所有推理用固定权重。",
           "Val 使用 3EED 发布的单目标评分器。Vehicle / Drone / Quad 分母为 3,782 / 2,984 / 2,928，含所有有效标注查询。未输出记零。"
           "公开包缺 4 段 Vehicle Val 录制，当前可用 Val 已有项目曝光。正式外部归纳结论仍待独立数据。", "",
           "## 4.2 Comparison with Existing Methods", "", "正式论文主表及 8,616 条的同查询重评分开呈现。每格为 Acc@25 / Acc@50 / mIoU。 [公开方法主表](MAIN_TABLE_ZH.md)", "",
           *matrix("官方 3EED",core["official"],old["official"]),"",*matrix("有向 3D IoU",core["oriented"],old["oriented"]),"",
           "## 4.3 Analysis of Observation Ambiguity", "",
           "### 可见射线误差与完整框 IoU", "", "每条查询用所有实际区域独立 Audit 回波的去重并集公平评分。误差为实测深度与预测首交深度的差，0.5 m 截断，未命中记 0.5 m。"
           "只有两个向量均非常数时才计算查询内相关。最低误差并列以候选平均计算。", "",
           "| 平台 | 有效相关 n | 平均 Spearman | 平均 Pearson | 较候选 Oracle 的 mIoU 损失 |","| --- | ---: | ---: | ---: | ---: |"]
    for p in (*PLATFORMS,"pooled"):
        s=analysis[p]["by_kind"]["official"]["ray_relationship"]["equivalent"]
        lines.append(f"| {NAMES[p]} | {s['spearman']['n']:,} | {s['spearman']['mean']:.3f} | {s['pearson']['mean']:.3f} | {100*s['regret']['mean']:.2f} pp |")
    lines += ["", "射线误差具有定位信号，最低射线误差决策仍有明显选择损失。", "", "### 同一参考框内的歧义", "",
              f"{q['multi_equiv_queries']:,}/{q['n']:,} 条查询至少有一个包含多个不同框的候选族，{q['three_equiv_queries']:,} 条有三个不同框的候选族。"
              f"同族平均 IoU 极差为 {100*a['family_gap']['mean']:.2f} pp，按查询取最大极差后的均值为 {100*a['query_max_gap']['mean']:.2f} pp。", "",
              "| 平台 | 候选族分母 | >0.1 | >0.2 | >0.3 | 查询内最大差均值 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for p in (*PLATFORMS,"pooled"):
        v=analysis[p]["by_kind"]["official"]["ambiguity"]
        n=v["family_gap"]["n"]
        vals=" | ".join(f"{100*s/n:.2f}%" for s in v["above"].values())
        lines.append(f"| {NAMES[p]} | {n:,} | {vals} | {100*v['query_max_gap']['mean']:.2f} pp |")
    w=a["representative_wins_excluding_all_iou_ties"]
    lines += ["", f"在 {w['n']:,} 个三种代表点均有效且 IoU 有差异的候选族中，先验投影、最小框、参考框分别取得 {100*w['prior']/w['n']:.2f}%、"
              f"{100*w['minimum']/w['n']:.2f}% 和 {100*w['reference']/w['n']:.2f}% 胜率。并列按份额计。", "",
              "### 歧义体积分层", "", "每个参考框计算 A = 1 − Vol(Bmin)/Vol(B0)。查询层取有效参考中的最大 A。A 衡量这一候选族的尺寸自由度。", "",
              "| A | n | Ours mIoU | 倍率 mIoU | 差值 |", "| --- | ---: | ---: | ---: | ---: |"]
    for k,name in (("0","[0, 0.25)"),("1","[0.25, 0.55)"),("2","[0.55, 1]"),("no_interval","无有效区间")):
        v=analysis["strata"]["severity"][k]
        lines.append(f"| {name} | {v['all']['n']:,} | {v['all']['miou']:.2f}% | {v['scale']['miou']:.2f}% | {v['all']['miou']-v['scale']['miou']:+.2f} pp |")
    lines += ["", "中间区间的观测等价增量最大。最高自由度组占绝大多数，当前数据未显示增量随 A 单调上升。", "",
              "### 候选上限与选择质量", "", "| 候选规则 | Oracle | Top-1 | Top-2 Oracle | Top-3 Oracle | 选择损失 P90 | 平均 Spearman | 平均 NDCG |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,label in (("full","观测等价"),("scale","相同槽位的倍率扰动")):
        v=t[name]
        lines.append(f"| {label} | {100*v['oracle']['mean']:.2f} | {v['scores']['miou']:.2f} | {100*v['top2']['mean']:.2f} | "
                     f"{100*v['top3']['mean']:.2f} | {100*v['regret']['p90']:.2f} | {v['spearman']['mean']:.3f} | {v['ndcg']['mean']:.3f} |")
    audit=q["audits"]["audit"]
    enc=additional["pooled"]["enclosure"]
    lines += ["", f"Audit 有 {audit['queries']:,} 条具备候选和射线的查询。其中 {audit['queries_pass']:,} 条的**所有**相关候选对保持一致。"
              f"候选对通过 {audit['comparisons_pass']:,}/{audit['comparisons']:,}。射线实例通过率为 {100*(1-(audit['hit_switch']+audit['depth_changed'])/audit['rays']):.2f}%。"
              "射线实例级通过率和查询级通过率衡量不同事件。", "",
              "### 物理支持包络", "", f"Train 校准集的支持覆盖率从 79.82% 到 100%，同一 Train 面板的 Oracle mIoU 从 36.01% 到 35.08%。"
              f"该面板最大参考框体积增幅与 Oracle 差的 Spearman 为 {enc['spearman']:.3f}（{enc['n']:,} 条有参考框）。"
              "Val 上 Union 最终 mIoU 从 33.31% 到 32.57%。逐点实例标签不可用，背景的因果占比未知。 [支持包络报告](../3eed_support_enclosing_20261129/REPORT_ZH.md)", "",
              "## 4.4 Ablation Studies", "", "等价/倍率使用同区域、同姿态、同锚点及同候选数量。独立 MLP 与关系 Attention 参数量匹配。普通 Self-Attention 屏蔽几何边，保留候选交互。"
              "无训练物理分数为二维 IoU 与 Selection 射线命中率加权深度似然的乘积。", "",
              "| 组件变体 | Acc@25 / Acc@50 / mIoU | 完整方法 − 变体 mIoU 95% CI |", "| --- | ---: | ---: |"]
    for name,label in (("full","Full"),("scale","w/o Observation Equivalence"),("mlp","w/o Relational Reasoning"),("scale_mlp","w/o Both"),
                       ("single","w/o Multiple Hypotheses"),("self_attention","Standard Self-Attention"),("physical","Training-free Physical Score")):
        v=official[name] if name in ("single","physical") else t[name]["scores"]
        interval=analysis["paired"].get(name,{}).get("miou_ci")
        text=f"[{interval[0]:+.2f}, {interval[1]:+.2f}] pp" if interval else "—"
        lines.append(f"| {label} | {triple(v)} | {text} |")
    lines += ["", "核心 2×2 的三随机种子合并 mIoU，均值 ± 样本标准差。", ""]
    for name in ("full","scale","mlp","scale_mlp"):
        vals=[t[k]["scores"]["miou"] for k in (name,f"{name}_seed1",f"{name}_seed2")]
        lines.append(f"- {name}，{np.mean(vals):.2f} ± {np.std(vals,ddof=1):.2f}。")
    lines += ["", "特征消融、损失与容量的单变量训练结果如下。所有结果保留原配置的条目，便于同口径比较。", "",
              "| 实验 | 变体 | Acc@25 / Acc@50 / mIoU |", "| --- | --- | ---: |"]
    for label,names in (("特征",[n for n in P1 if n.startswith("no_")]),("损失",[n for n in P1 if n.startswith("loss_")]),("容量",P2)):
        lines.extend(f"| {label} | {n} | {triple(t[n]['scores'])} |" for n in names)
    lines += ["", "物理支持、见证、尺寸代表点与固定中心另做 288 条的同查询固定权重对照，见附录。", "",
              "## 4.5 Generalization", "", "### Leave-One-Platform-Out", "",
              "两源训练每平台每步 48 个视图，留出平台完全不参与该折的训练、内部校准或模型选择。", "",
              "| 训练平台 | 留出平台 | 留出结果 | Union（参照，训练见过该平台） | 单候选 |", "| --- | --- | ---: | ---: | ---: |"]
    for p in PLATFORMS:
        src=" + ".join(NAMES[r] for r in PLATFORMS if r!=p)
        y=analysis[p]["by_kind"]["official"]
        lines.append(f"| {src} | {NAMES[p]} | {triple(y['trials']['lopo_'+p]['scores'])} | {triple(y['trials']['full']['scores'])} | {triple(y['single'])} |")
    lines += ["", "### 单源模型的排序迁移", "",
              "每个源域用干净的录制隔离校准查询和两个目标平台。选择损失为 Oracle − Top-1。不同切分保留各自候选上限。", "",
              "| 训练源 | 查询切分 | n | Oracle mIoU | Top-1 mIoU | 选择损失 | Spearman |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for src in PLATFORMS:
        for key,v in sorted(transfer[src].items()):
            split,target=key.split("_")
            name= ("源域校准" if split=="source" else "目标 Val")+" · "+NAMES[target]
            lines.append(f"| {NAMES[src]} | {name} | {v['metrics']['n']:,} | {100*v['oracle']['mean']:.2f} | "
                         f"{v['metrics']['miou']:.2f} | {100*v['regret']['mean']:.2f} pp | {v['spearman']['mean']:.3f} |")
    lines += ["", "对每个单源模型，两种目标平台的平均选择损失均大于其源域校准。该比较同时存在候选质量和场景分布差异。"]
    m=mono["scores"]
    lines += ["", "### 跨数据集与数据效率", "", f"在已曝光的 Mono3DRefer Test + 官方 KITTI Velodyne 配对子集上，{mono['n']} 条查询来自 {mono['recordings']} 段录制。"
              f"Frozen Qwen 与冻结 3EED Union 模型的有向结果分别为 {triple(m['native'])} 和 {triple(m['ours'])}。"
              "外部面板未参与此次源域训练。由于项目曝光，它只作为迁移复测。两个独立数据集评估与跨 VLM 实验仍待完成。",
              "WildRefer 的 Hugging Face 下载页返回 401，作者的公开 Drive 镜像列出数据包，尚未完成独立传感器和标定核验。Talk2Car 完整 LiDAR 依赖完整 nuScenes 发布。当前已有的 mini 样本来自项目复测历史。"
              "[WildRefer 官方](https://github.com/4DVLab/WildRefer) · [Talk2Car 官方](https://github.com/talk2car/Talk2Car)", "",
              "按平台的训练录制哈希排序取前 1/5/10/25/50/100%，校准集完整、固定更新预算。百分比按录制向上取整。", "",
              "| 录制比例 | 实际可训练录制（Vehicle / Drone / Quad） | Acc@25 / Acc@50 / mIoU |", "| ---: | --- | ---: |"]
    for name in [n for n in P1 if n.startswith("fraction_")]+["full"]:
        card=read(RUN/"models"/name/"seal.json") if name!="full" else None
        recordings=" / ".join(str(card["fit_recordings"][p]) for p in PLATFORMS) if card else "全部训练录制"
        lines.append(f"| {100 if name=='full' else int(name[-2:])}% | {recordings} | {triple(t[name]['scores'])} |")
    rows=stress["results"]["pooled"]
    lines += ["", "## 4.6 Robustness Analysis", "", "每平台预先按查询哈希选 96 条，固定原 Qwen 回复、Union 核验器和默认参数。相同回波排序种子，三个平台合并。"
              "丢线扰动采用仰角分桶代理。3D yaw 绕 LiDAR 的竖轴扰动。所有强度和平台结果保存在聚合文件。", "",
              "| 扰动 | Acc@25 / Acc@50 / mIoU | Oracle mIoU |", "| --- | ---: | ---: |"]
    for n in ("full","lidar_keep_75","lidar_keep_50","lidar_keep_25","lidar_keep_10","qwen_size_0.7","qwen_size_1.3","qwen_yaw_45"):
        v=rows[n]
        lines.append(f"| {n} | {triple(v['selected'])} | {v['oracle']['miou']:.2f}% |")
    lines += ["", "## 4.7 Efficiency Analysis", "", f"Qwen 总参数 {efficiency['params']['qwen']:,}，Ours 额外 {efficiency['params']['extra']:,}。"
              "RTX 5090，BF16 Qwen，batch=1，每平台 12 条热启动实测，每种方法 1 条预热。Frozen Qwen 做一次 3D 读出，Ours 含完整两次读出。"
              "表中为各项中位数，吞吐是同一组顺序测量的查询数除以总耗时。", "",
              "| 平台 | Frozen 端到端 ms | Ours 端到端 ms | Ours Qwen 3D / 2D ms | 构框 / 特征 / 排序 ms | Ours 查询/秒 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for p,v in efficiency["predictions"].items():
        b=v["ours"]
        lines.append(f"| {NAMES[p]} | {v['frozen']['e2e_ms']['median']:.1f} | {b['e2e_ms']['median']:.1f} | "
                     f"{b['qwen_3d_ms']['median']:.1f} / {b['qwen_2d_ms']['median']:.1f} | "
                     f"{b['geometry_ms']['median']:.2f} / {b['feature_ms']['median']:.2f} / {b['rank_ms']['median']:.2f} | {1000/b['e2e_ms']['mean']:.2f} |")
    union=efficiency["training_seconds"]["equivalent_attention/union"]
    lines += ["", f"Union 核验器原始训练用时 {union:.2f} s，包含源域每轮校准。推理进程最大 RSS 为 {efficiency['rss_peak_kib']/2**20:.2f} GiB（包含模型加载和校验）。"
              "显存分平台的已分配统计见 [efficiency.json](efficiency.json)。已发布的 3EED 等外部方法没有同硬件计时。", "",
              "## 4.8 Qualitative Results", "", "已生成真实三平台的成功与候选排序失败样例。图中以作者发布的逐条 3EED 结果为公开比较对象。另生成三平台严格首交一致的参考、最小和先验框实例，标注射线损失、IoU 和核验器分数。真实 RGB 和逐例 LiDAR 图稿保留在本机。"
              "公开聚合图展示观测等价歧义、查询内相关和选择损失。[聚合图](observation_ambiguity.pdf)", "",
              "## Appendix · 细粒度、灵敏度与复现", "",
              "细粒度类名通过元标注与指代文本匹配。水平距离阈值为 15 m 与 30 m，真实体积阈值为 1 与 10 m³。"
              "点密度按 GT 框内原始回波数量分组，只用于离线诊断。遮挡文字是标注中的代理，未作为逐例真实可见性。", "",
              "| 类别 | n | Acc@25 / Acc@50 / mIoU |", "| --- | ---: | ---: |"]
    lines.extend(f"| {k} | {v['all']['n']:,} | {triple(v['all'])} |" for k,v in sorted(analysis["strata"]["category"].items()))
    geo=q["geometry_error"]
    lines += ["", f"中心总误差、水平误差、竖直误差的中位数分别为 {geo['center']['median']:.2f} m、{geo['horizontal']['median']:.2f} m 与 {geo['vertical']['median']:.2f} m。"
              f"对数尺寸误差中位数 {geo['dimensions']['median']:.2f}，长轴对称 yaw 误差中位数 {geo['yaw_deg']['median']:.2f}°。", "",
              "| GT 只替换已选框参数 | Acc@25 / Acc@50 / mIoU |", "| --- | ---: |"]
    lines.extend(f"| {k} | {triple(v)} |" for k,v in additional["pooled"]["ground_truth_substitution"]["official"].items())
    lines += ["", "下表是冻结 Union 核验器的机制诊断。构框变体尚未匹配重训。候选预算采用已存围界，固定中心只改变收缩时是否移动中心。", "",
              "| 变体 | 最终 mIoU | Oracle mIoU | 平均候选数 | 构框中位数 ms |", "| --- | ---: | ---: | ---: | ---: |"]
    for n in ("full","fixed_width","no_ground_filter","one_support","two_supports","one_heading","point_witness","ray_witness","fixed_center","size_m","size_p","size_r","size_mp","size_mr","size_pr"):
        v=rows[n]
        lines.append(f"| {n} | {v['selected']['miou']:.2f} | {v['oracle']['miou']:.2f} | {v['mean_candidates']:.2f} | {v['geometry_ms_median']:.2f} |")
    lines += ["", "### 复跑方式", "", "在上一轮冻结候选库和 Qwen 缓存可用时，从仓库根目录运行。", "", "```bash",
              "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
              "study=studies/3eed_lean_paper_20261129", "for phase in p0 p1 p2; do", 
              "  ../.venv/bin/python -u $study/verifier_trials.py train $phase", "  ../.venv/bin/python -u $study/verifier_trials.py predict $phase", "done",
              "../.venv/bin/python -u $study/evidence.py", "../.venv/bin/python -u $study/analyze.py",
              "../.venv/bin/python -u $study/external_3eed.py", "../.venv/bin/python -u $study/offline_diagnostics.py",
              "../.venv/bin/python -u $study/geometry_controls.py predict", "../.venv/bin/python -u $study/geometry_controls.py score",
              "../.venv/bin/python -u $study/efficiency.py", "../.venv/bin/python -u $study/mono_transfer.py predict",
              "../.venv/bin/python -u $study/mono_transfer.py score", "../.venv/bin/python -u $study/transfer_ranking.py predict",
              "../.venv/bin/python -u $study/transfer_ranking.py score", "../.venv/bin/python -u $study/figures.py",
              "../.venv/bin/python -u $study/paper_tables.py", "```", "",
              "[运行清单](CHECKLIST_ZH.md) · [权重和配置锁](METHOD_LOCK.json) · [聚合数据](aggregates.json.gz) · [原候选与双提示协议](../3eed_lean_core_ablation_20261129/REPORT_ZH.md)"]
    markdown("PAPER_EXPERIMENTS_ZH.md", lines)


def main():
    core=read(base.RUN/"results.json")["metrics"]
    old=read(base.TABLE/"results.json")["evaluation"]
    names=("analysis","external_3eed","stress","mono_transfer","efficiency","offline_diagnostics","transfer_rank")
    data={key:read(RUN/f"{key}.json") for key in names}
    main_table(core["official"],data["external_3eed"],old["official"])
    report(core,old,data["analysis"],data["stress"],data["offline_diagnostics"],data["mono_transfer"],data["efficiency"],data["transfer_rank"])
    files={f"{name}.json":digest(RUN/f"{name}.json") for name in names}
    trained={name:digest(RUN/"models"/name/"seal.json") for names in (P0,P1,P2) for name in names if (RUN/"models"/name/"seal.json").exists()}
    report_data=dict(base=core,by_trial=data,checkpoint_receipts=trained,output_sha256=files,
                     manifests=read(base.TABLE/"inventory.json"),
                     likelihood_scope="blind predictions, offline GT", protected_code={p.name:digest(p) for p in HERE.glob("*.py")})
    f=HERE/"aggregates.json.gz"
    f.write_bytes(gzip.compress(json.dumps(report_data,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    for key in ("efficiency","external_3eed","mono_transfer"):
        write(HERE/f"{key}.json",data[key])


if __name__=="__main__":
    main()
