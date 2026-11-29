"""Render manuscript tables from sealed aggregates and public asset provenance."""
from native import HERE, PLATFORMS, RUN, SOURCES, TABLE, WORK, digest, read, write

BASE = "https://project-3eed.github.io/static/images/paper.pdf"
SGV = "https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/01138.pdf"
P = dict(waymo="Vehicle", drone="Drone", quad="Quad")
SHORT = dict(waymo="V", drone="D", quad="Q", union="U")
SIX = [(s,t) for s in PLATFORMS for t in PLATFORMS if s!=t]
KEYS = [f"{s}_to_{t}" for s,t in SIX]
METRICS = ("acc25", "acc50", "miou")
NA = "—"
OUR = "Lean Shared Extent"
NATIVE = "3EED · Matched Reproduction"
RELEASE = "3EED · Released Checkpoint"
WAITING = ("BUTD-DETR", "EDA", "WildRefer", "SGV-I")


def fmt(values, names):
    return " / ".join(f"{values[k]:.2f}" for k in names) if values is not None else NA


def table(headers, lines):
    return ["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]+["---:"]*(len(headers)-1))+" |",
            *["| "+" | ".join(row)+" |" for row in lines], ""]


def transfers(scores, names):
    sheet = scores["cross"]
    macro = scores["six_direction_macro"]
    rows = [(name, [NA]*7) for name in WAITING[:3]]
    rows.append((NATIVE, [fmt(sheet.get("3eed_matched", {}).get(k), names) for k in KEYS] +
                         [fmt(macro.get("3eed_matched"), names)]))
    rows.append((WAITING[3], [NA]*7))
    rows.extend((name, [fmt(sheet[k][d], names) for d in KEYS]+[fmt(macro[k], names)])
                for k,name in (("frozen_qwen","Frozen Qwen3-VL-4B"),("ours",OUR)))
    return table(["方法", *[f"{SHORT[s]}→{SHORT[t]}" for s,t in SIX], "六方向宏平均"],
                 [[name,*vals] for name,vals in rows])


def supplemental(scores, names):
    matrix = scores["per_platform"]
    def vals(which):
        return [fmt(matrix.get(k, {}).get(p),names) if k else NA for p,k in which]
    def constant(k):
        return [(p,k) for p in PLATFORMS]
    return table(["方法", "V→V", "D→D", "Q→Q", "U→V", "U→D", "U→Q"], [
        *[[method,*([NA]*6)] for method in WAITING[:3]],
        [NATIVE,*vals([(p,p) for p in PLATFORMS]+constant("union"))],
        [RELEASE,*vals(constant(None)+constant("released_union"))],
        [WAITING[3],*([NA]*6)],
        ["Frozen Qwen3-VL-4B",*vals(constant("frozen_qwen")*2)],
        [OUR,*vals([(p,"ours_"+p) for p in PLATFORMS]+constant("ours_union"))],
    ])


def full_matrix(scores):
    lines = []
    for method in ("frozen_qwen", *("ours_"+s for s in SOURCES), *SOURCES, "released_union"):
        if method not in scores["per_platform"]:
            continue
        disp = ("Frozen Qwen3-VL-4B" if method=="frozen_qwen" else
                OUR+" · "+method[5:] if method.startswith("ours_") else
                RELEASE if method=="released_union" else NATIVE+" · "+method)
        lines.append([disp, *[fmt(scores["per_platform"][method][p],METRICS) for p in PLATFORMS],
                      fmt(scores["pooled"][method],METRICS), fmt(scores["platform_macro"][method],METRICS)])
    return table(["方法 / 源域", *[P[p] for p in PLATFORMS], "按查询汇总", "平台宏平均"],lines)


def efficiency():
    lean = read(WORK/"runs/3eed-lean-paper-20261129/efficiency.json")
    native = read(RUN/"latency.json")
    prep_path = RUN/"prep-cost.json"
    prep = read(prep_path) if prep_path.exists() else {}
    batched = {p:read(RUN/"predictions/released_union"/f"{p}.seal.json") for p in PLATFORMS}
    training = {}
    for s in SOURCES:
        path=RUN/"training"/s/"complete.json"
        if path.exists():
            training[s] = read(path)
    return dict(lean=lean, released_3eed=native, lean_source_preparation=prep, matched_3eed=training,
                released_3eed_batch24={p:{k:v[k] for k in ("n","seconds","gpu_peak_allocated","gpu_peak_reserved")}
                                       for p,v in batched.items()})


def training_table(cost):
    lean, native = cost["lean"], cost["released_3eed"]
    def latency(k):
        return " / ".join(f"{lean['predictions'][p][k]['e2e_ms']['median']:.1f}" for p in PLATFORMS)
    def peak(k):
        return f"{max(lean['predictions'][p][k]['gpu_allocated']['p90'] for p in PLATFORMS)/2**30:.2f}（最大平台 p90）"
    def rate(k):
        return " / ".join(f"{1000/lean['predictions'][p][k]['e2e_ms']['mean']:.2f}" for p in PLATFORMS)
    return table(["方法", "总参数", "任务可训练参数", "batch=1 中位延迟 ms（V / D / Q）", "峰值分配 GiB",
                  "batch=1 查询/s（V / D / Q）"], [
        ["Frozen Qwen3-VL-4B", f"{lean['params']['qwen']:,}", "0", latency("frozen"), peak("frozen"), rate("frozen")],
        [OUR, f"{lean['params']['qwen']+lean['params']['extra']:,}",f"{lean['params']['extra']:,}",
         latency("ours"),peak("ours"),rate("ours")],
        [RELEASE, f"{native['params']['total']:,}",f"{native['params']['trainable']:,}",
         " / ".join(f"{native['platforms'][p]['median_ms']:.1f}" for p in PLATFORMS),
         f"{max(v['peak_allocated'] for v in native['platforms'].values())/2**30:.2f}",
         " / ".join(f"{1000/native['platforms'][p]['mean_ms']:.2f}" for p in PLATFORMS)],
        *[[m,*([NA]*5)] for m in WAITING],
    ])


def preparation_table(cost):
    prep = cost["lean_source_preparation"].get("measured",{})
    lt = cost["lean"]["training_seconds"]
    rows=[]
    for p in PLATFORMS:
        item=prep.get(p)
        if item:
            qwen=item["qwen"]
            qwen_time=(f"{qwen['recorded_seconds']/3600:.3f} 单卡墙钟 h / {qwen['fresh_keys']:,} 新缓存"
                       if qwen["fresh_keys"] else "3,682 项沿用旧缓存，原计时缺失")
            worker=item["worker_seconds"]
            geo=f"{worker['geometry']:.1f} / {worker['features']:.1f}"
            cpu=f"{item['cpu_stage_wall_seconds']:.1f}"
        else:
            qwen_time=geo=cpu=NA
        rows.append([P[p],qwen_time,geo,cpu,f"{lt['equivalent_attention/'+p]:.2f}"])
    rows.append(["Union","共享上述三组缓存","共享上述三组预计算","共享上述三组预计算",
                 f"{lt['equivalent_attention/union']:.2f}"])
    return table(["Lean 源域", "Qwen 源域缓存", "几何 / 特征 worker-s", "预计算墙钟 s", "Verifier 拟合 s"], rows)


def fit_table(state, cost):
    rows=[]
    for p in PLATFORMS:
        sub=state[p]
        full=cost["matched_3eed"].get(p)
        hours=f"{sub['fit_wall_seconds']/3600:.3f}" if sub["completed_epochs"] else NA
        rows.append([P[p], f"{sub['completed_epochs']}/100", str(sub["measured_steps"]), hours,
                     f"{full['source_calibration_gpu_hours']:.3f}" if full else NA,
                     f"{sub['training_peak_gib']:.2f}" if sub["completed_epochs"] else NA])
    return table(["3EED 匹配源域", "完成轮数", "训练更新", "已计拟合 GPU h", "完整源域校准 GPU h", "训练峰值 GiB"], rows)


def cited_assets(assets):
    row = assets["SGV-I"]
    lines = []
    for method,values in (
        ("SGV-I · source-only",row["reported_only_zero_shot_acc25_acc50"]),
        ("SGV-I + ST3D++ + SGV-T · 目标域自训练",row["reported_only_target_adaptive_acc25_acc50"]),
    ):
        mean=[sum(x[i] for x in values)/len(values) for i in range(2)]
        lines.append([method,*[" / ".join(f"{x:.2f}" for x in cell) for cell in [*values,mean]]])
    return table(["论文引用 · Acc@25 / Acc@50", *[f"{SHORT[s]}→{SHORT[t]}" for s,t in SIX], "六方向宏平均"],lines)


def progress():
    state = {}
    for s in PLATFORMS:
        home=RUN/"training"/s
        p=home/"progress.json"
        receipt=home/"complete.json"
        if p.exists():
            rows=read(p)
        else:
            rows=[]
        state[s]=dict(complete=receipt.exists(), completed_epochs=len(rows), budget=100,
                      measured_steps=sum(r["steps"] for r in rows),
                      fit_wall_seconds=sum(r["fit_seconds"] for r in rows),
                      training_peak_gib=max((r["gpu_peak_allocated"] for r in rows),default=0)/2**30)
    return state


def report():
    scores=read(RUN/"scores/results.json")
    protocol=read(HERE/"PROTOCOL.json")
    assets=read(HERE/"external-assets.json")
    cost=efficiency()
    state=progress()
    output=RUN/"export"
    output.mkdir(exist_ok=True)
    published=dict(scores=scores, efficiency=cost, progress=state)
    write(output/"results.json",published)
    off,orient=scores["official"],scores["oriented"]
    complete="3eed_matched" in off["cross"]
    main=[
        "# 3EED 正式外部基线比较", "",
        "主实验采用六个单源零样本跨平台方向。Lean Shared Extent 与 Frozen Qwen3-VL-4B 的封存预测按原表达复用。"
        "同域和 Union 放入补充表。所有本地分数使用同一批 9,694 条可用 Val 表达及官方几何 IoU。", "",
        "3EED 单源匹配实验已完成评分。" if complete else
        "当前版本已完成公开 3EED Union 权重的全量重评。三个单源 100 epoch 匹配训练完成后，同一评分器将补齐六方向与同域项。"
        "破折号表示尚无符合本地协议的分数。", "",
        "## 主表 · 官方 Acc@25 / Acc@50（%）", "",
        *transfers(off,METRICS[:2]),
        "## 主表 · 官方 mIoU（%）", "",
        *transfers(off,("miou",)),
        "V、D、Q 分别对应 Vehicle、Drone、Quadruped。分母分别为 3,782、2,984、2,928。"
        "每个源域有两个迁移目的地，六方向宏平均等权计算。Frozen Qwen 无任务训练源，每个格采用对应目标平台分数。", "",
        "## 补充 · 同域与 Union", "",
        "每格依次为官方 Acc@25 / Acc@50 / mIoU（%）。", "",
        *supplemental(off,METRICS),
        "## 完整源域 × 目标平台矩阵", "",
        *full_matrix(off),
        "## 补充 · 有向 3D IoU", "",
        *transfers(orient,METRICS),
        *full_matrix(orient),
        "[完整复现报告](REPORT_ZH.md) · [聚合数值与配对置信区间](results.json) · [冻结实验协议](PROTOCOL.json)", "",
    ]
    (output/"MAIN_TABLE_ZH.md").write_text("\n".join(main),encoding="utf-8")

    released=off["pooled"]["released_union"]
    diag=off["pooled"]["released_union_given_class_span"] if scores["given_class_span_diagnostic"] else None
    ours=off["pooled"]["ours_union"]
    pair=scores["paired"]["ours_union"]["released_union"]["pooled"]
    fmt_intervals=lambda a:", ".join(f"[{a[k][0]:+.2f}, {a[k][1]:+.2f}]" for k in METRICS)
    roster=read(TABLE/"inventory.json")["platforms"]
    source_rows=[[P[p], *[str(x) for x in protocol["source_fit_and_calibration"][p]],
                  str(roster[p]["train"]["published_recordings"]), str(roster[p]["val"]["published_recordings"]),
                  str(roster[p]["val"]["official_queries"]), f"{state[p]['completed_epochs']}/100"] for p in PLATFORMS]
    released_notes=(
        f"同一公开权重的给定类别跨度诊断为 {fmt(diag,METRICS)}。该路径使用目标类别，结果作为作者协议诊断。"
        if diag else "给定类别跨度诊断尚未评分。")
    body=[
        "# 外部基线复现报告", "",
        "[六方向主表](MAIN_TABLE_ZH.md) · [冻结协议](PROTOCOL.json) · [外部资产清单](external-assets.json) · [可复现命令](README.md)", "",
        "## 数据与评分", "",
        "推理输入按平台、录制、帧和语言表达组织，同一帧的不同表达独立进入前向。按原标注槽位区分同帧表达。"
        "只有在全平台预测封存并核查哈希后才开放目标真值。官方几何评分采用旋转真值与轴对齐预测的交并比，"
        "按严格大于 0.25 和 0.50 判定成功，缺失预测计零。有向交并比另行保留。", "",
        *table(["平台","拟合查询","校准查询","可用 Train 录制","可用 Val 录制","Val 查询","本地 3EED 进度"],source_rows),
        "Vehicle 官方清单缺 6 段 Train 录制及 4 段 Val 录制。当前 Val 已有项目曝光。"
        "官方载入器另按类别同义词排除 Vehicle Val 的 12 条原始表达，9,694 条为现有公开包按该规则核查后的分母。"
        "Drone 与 Quad 的录制数分别为 2 和 3，配对置信区间应结合这个分组数量解读。", "",
        "## 3EED 发布权重", "",
        f"公开包只有 Union checkpoint。原预测资产在本地 roster 中只覆盖 8,616 个可配对表达。重新推理覆盖 9,694 个表达。"
        f"采用首次识别名词的输入内读出时，发布权重全平台合计 **{fmt(released,METRICS)}**，"
        f"Lean Union 为 **{fmt(ours,METRICS)}**，顺序为 Acc@25、Acc@50 和 mIoU。"
        f"Lean 减发布权重的 95% recording-level 配对区间依次为 {fmt_intervals(pair)} pp。", "",
        "官方实现用标注类别匹配表达中的 token span，再按该 span 选择 top-1。"
        "本次主结果的公开权重使用已固定的输入内名词规则读取末层预测，并在相同几何评分器下计算指标。"
        f"{released_notes} 发布权重训练和模型选择使用原作者环境，单独标记为 Released Checkpoint。 [官方仓库](https://github.com/worldbench/3EED) · [官方论文]({BASE})", "",
        "新单源匹配训练使用发布代码的点云装载、模型、匹配损失和优化器。每个平台从随机点云网络和通用冻结 RoBERTa 初始化。"
        "源域 Train 按 Lean 录制划分，持续 100 epoch 和全局 batch 24。只在该源域留出的录制上选模。"
        "发布脚本的提案数是 256，论文附录描述 1,024。复现固定为发布脚本和发布权重所用的 256。"
        "项目旧 R96 权重本地缺失，且其训练名单含此次拟留作校准的源录制，因此当前匹配实验重新训练。", "",
        "## SGV 与其余公开资产", "",
        "已取得 SGV 正文和补充材料。Table 4 给出纯源域 SGV-I 与目标自训练分别对应的六方向 Acc@25 / Acc@50。"
        "论文未给出当前可用 roster 对应的逐表达分母或 mIoU。"
        f"下表保留论文引用来源，主表仍只接收逐表达本地执行结果。 [SGV 论文]({SGV})", "",
        *cited_assets(assets),
        "SGV-I 使用六类目标检测监督训练的 PV-RCNN，再用 Qwen3-VL-8B-Thinking 和 SAM3 核验。"
        "BMVC 补充包含 PDF。公开材料中未找到 SGV 的 3EED 检测配置、训练成员清单、源域 PV-RCNN 权重或其推理代码。"
        "3EED 的指代目标标注与 SGV 的检测监督是不同输入协议。", "",
        "BUTD-DETR、EDA 和 WildRefer 已核查原作者仓库和当前权重入口。BUTD-DETR 与 EDA 发布的是室内数据版本，"
        "WildRefer 发布的是 STRefer 与 LifeRefer。3EED 论文的三项适配结果有正式出处，公开包缺少对应的权重与可验证的完整适配配置。"
        f"原论文表留作书目对照。 [3EED Table 2 / Appendix B]({BASE})", "",
        "## 任务训练和推理效率", "",
        "同一台 RTX 5090、同一组每平台 12 条查询、模型常驻且 batch=1。端到端路径包含输入读取及输出框。"
        "机器可读结果包含 3EED 的 batch=24 全量耗时和显存。", "",
        *training_table(cost),
        "Lean 使用 RGB、LiDAR 与语言，源域标注只用于 Verifier 及冻结配置的源域校准。Frozen Qwen 原生基线只读 RGB 和语言。"
        "发布 3EED 数据加载最终返回 LiDAR XYZ 和语言，冻结通用 RoBERTa。"
        "3EED 公开 Union 日志从记录配置到保存最后 checkpoint 的墙钟约 10 小时 51 分钟。实际 GPU 并行数与训练峰值缺少运行回执。", "",
        *preparation_table(cost),
        "几何及特征计时为冻结源域全量五视图重跑，包含原始观测与 4 种训练扰动，6 个 CPU worker。"
        "worker-s 可以并行累积，墙钟还包括源域候选标签计算。Qwen 计时来自缓存收据。"
        "旧 Vehicle 缓存原计时缺失。Verifier 秒数来自已封存训练回执。", "",
        *fit_table(state,cost),
        "## 可复现产物", "",
        "本地评分 JSONL 按平台保存每条表达的预测框、官方分数、有向分数以及录制级配对键。"
        "GitHub 保存源代码、输入指纹与聚合结果。已封存权重和逐表达缓存保留在本地研究环境。", "",
    ]
    (output/"REPORT_ZH.md").write_text("\n".join(body),encoding="utf-8")
    notebooks = ("MAIN_TABLE_ZH.md", "REPORT_ZH.md", "results.json")
    code = ("native.py", "train_native.py", "score.py", "latency.py", "prep_cost.py", "run_matched.sh", "report.py", "PROTOCOL.json", "external-assets.json")
    write(output/"RECEIPT.json", dict(base=protocol["ours_base"], journal="sealed full-roster local results",
          files={name:digest(output/name) for name in notebooks}, code={name:digest(HERE/name) for name in code}))
    print(output, flush=True)


if __name__ == "__main__":
    report()
