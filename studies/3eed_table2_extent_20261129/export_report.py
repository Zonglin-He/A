"""Export the paper table, reproducibility roster, and complete evaluation report."""
import csv
import gzip
from pathlib import Path

from common import HERE, PLATFORMS, RUN, digest, read, write
from qwen_cache import NAMES
from score_table import NICE, compact, table


def roster(inventory):
    file = RUN/"DATA_MEMBERSHIP.csv.gz"
    with gzip.GzipFile(filename=str(file),mode="wb",mtime=0) as out:
        import io
        with io.TextIOWrapper(out,encoding="utf-8",newline="") as text:
            main=csv.writer(text,lineterminator="\n")
            main.writerow(("uid","platform","split","role","recording","frame","slot","rgb_sha256","input_missing"))
            for name in NAMES:
                path=RUN/"inputs"/f"{name}.json"
                assert digest(path)==inventory["inputs"][name]
                for row in read(path):
                    main.writerow((row["uid"],row["platform"],row["split"],row["role"],row["recording"],
                                   row["frame_dir"],row["slot"],row["frame"]["rgb_sha"],",".join(row["missing"])))
    return file


def data_audit(membership):
    by_role = {(p, r):set() for p in PLATFORMS for r in ("train","calibration","target")}
    with gzip.open(membership, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["rgb_sha256"]:
                by_role[row["platform"],row["role"]].add(row["rgb_sha256"])
    source = set.union(*(by_role[p,r] for p in PLATFORMS for r in ("train", "calibration")))
    target = set.union(*(by_role[p,"target"] for p in PLATFORMS))
    return dict(train_val_rgb_hash_overlap=len(source & target),
                train_calibration_rgb_hash_overlap={p:len(by_role[p,"train"] & by_role[p,"calibration"])
                                                    for p in PLATFORMS},
                public_membership_sha=digest(membership),inventory_sha=digest(RUN/"inventory.json"))


def directions(metrics):
    lines=["| 方向 | Frozen Qwen | Ours |","| --- | ---: | ---: |"]
    for key,row in metrics["transfers"].items():
        s,t=key.split("_to_")
        lines.append(f"| {NICE[s]} → {NICE[t]} | {compact(row['frozen_qwen'])} | {compact(row['ours'])} |")
    lines.append(f"| **六方向宏平均** | {compact(metrics['cross_macro']['frozen_qwen'])} | "
                 f"{compact(metrics['cross_macro']['ours'])} |")
    return "\n".join(lines)


def main():
    payload=RUN/"results.json"
    report=read(payload)
    assert report["label_access_after_all_prediction_seals"]
    inventory=report["inventory"]
    membership=roster(inventory)
    audit=RUN/"data-audit.json"
    checks=data_audit(membership)
    assert not checks["train_val_rgb_hash_overlap"] and not any(checks["train_calibration_rgb_hash_overlap"].values())
    write(audit,checks)
    official,oriented=(report["evaluation"][k] for k in ("official","oriented"))
    env=report["environment"]
    lines=[
        "# ExtentAttention1 · 3EED Table 2 单目标指代",
        "",
        "主表使用发布代码的 top-1 单目标评估，纳入公开包中官方加载器返回的 9,694 条 Val 查询。",
        "Frozen Qwen 是两个方法共享的 RGB 冻结前端的原生 3D 预测。Ours 是同一前端、固定物理候选和各源域训练的 ExtentAttention1。各格为 Acc@25 / Acc@50 / mIoU（%）。",
        "[3EED 原论文](https://project-3eed.github.io/static/images/paper.pdf) · [官方代码](https://github.com/worldbench/3EED/tree/843a901f5367a6be5cc484b97c6ecad462961dfa) · [公开数据版本](https://huggingface.co/datasets/RRRong/3EED/tree/129fe3cc45722423c917943a4480ba454eb352bd)",
        "",
        "## 主表 · 官方协议",
        "",
        table(official, include_transfer_macro=False),
        "",
        directions(official),
        "",
        "## 补充 · 完整有向 3D IoU",
        "",
        table(oriented, include_transfer_macro=False),
        "",
        directions(oriented),
        "",
        "Union 列按全部查询合并计数。平台宏平均等权计算三个 Val 平台，六方向宏平均仅计三个单源模型的六个非对角方向。",
        "",
        "## 官方数据成员",
        "",
        "| 平台 | 官方 Train 可用 / 列出录制 | Train / 校准查询 | 官方 Val 可用 / 列出录制 | Val 分母 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for p in PLATFORMS:
        tr,va=(inventory["platforms"][p][x] for x in ("train","val"))
        lines.append(f"| {NICE[p]} | {tr['published_recordings']} / {tr['official_recordings']} | "
                     f"{tr['roles']['train']} / {tr['roles']['calibration']} | "
                     f"{va['published_recordings']} / {va['official_recordings']} | {va['official_queries']} |")
    lines.extend([
        "",
        "官方加载器从指定 Train/Val 录制读取每个目标标注，并按原类名同义词规则筛选描述。独立执行加载器的成员逻辑与本实验清单一致。公开 ZIP 缺少 Vehicle 的 6 段 Train 和 4 段 Val，加载器在目录缺失时跳过。Drone 和 Quad 的 2,984 和 2,928 条 Val 均计入，这与项目以前使用的 9,310 条面板分母不同。可见录制中入选查询的 RGB 与 LiDAR 文件齐全。Train 和 Val 的 RGB SHA-256 无重合，各平台的训练和内部校准之间也无重合。",
        "",
        "## 训练与评分",
        "",
        "从同一随机种子分别训练四个核验器。每次训练为 12 轮，每轮 128 步，每步 96 个查询视图。Union 每步从各平台取 32 个视图，三源各有 49,152 个呈现。核验器使用原风险调整 KL、原扰动生成规则和单一相对效用阈值。Qwen、候选生成和推理逻辑冻结。每个模型的轮次和阈值仅由该模型的官方 Train 内部录制校准集决定。四个模型封存后才运行全量目标预测。三个目标预测封存并校验后才读取 Val 框。",
        "",
        "| 源域 | 校准轮次 | 阈值 | 更新步数 | 训练视图呈现 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for k,m in report["source_models"].items():
        card=m["selected"]
        threshold="仅锚框" if card["threshold"] is None else f'{card["threshold"]:.10g}'
        lines.append(f"| {NICE[k]} | {card['epoch']} | {threshold} | {m['steps']:,} | {sum(m['presentations'].values()):,} |")
    lines.extend([
        "",
        "官方评分直接调用发布的旋转 GT 对轴对齐预测 IoU。两个方法的预测角点先转换到官方 loader 坐标系，再生成轴对齐外包框。Vehicle 采用发布的视角旋转，Drone 采用官方高度偏移。如果预测 OBB 与旋转 GT 的几何完全重合，预测转成 AABB 后的官方 IoU 仍可能小于 1。",
        "补充评分沿用官方单目标加载器规定的前七列 GT 几何，预测保留各自原生朝向，并在 LiDAR 坐标中计算实际三维交体体积。发布数据中 Drone 和 Quadruped 的第九列区分车辆与行人，本次按加载器的七列几何评分，以明确封存协议中所指的标注朝向。无法解析或缺少预测的查询以 IoU 0 计入。Acc@25 和 Acc@50 使用严格大于。",
        "",
        "## Qwen 缓存与预测覆盖",
        "",
        "| 平台划分 | 复用历史 | 复用同图同文本 | 新生成 | 缺失输入 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name in NAMES:
        platform,split=name.split("-")
        counts=report["qwen"]["plan"]["parts"][name]["counts"]
        values=" | ".join(f"{counts.get(k,0):,}" for k in
                         ("historical","same_release_duplicate","fresh","missing_inputs"))
        lines.append(f"| {NICE[platform]} {split.title()} | {values} |")
    lines.extend([
        "",
        "| Val 平台 | Frozen Qwen 空预测 | Vehicle-only 空预测 | Drone-only 空预测 | Quadruped-only 空预测 | Union 空预测 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for p in PLATFORMS:
        missing=report["diagnostics"][p]["invalid"]
        values=" | ".join(str(missing[k]) for k in ("frozen_qwen",*PLATFORMS,"union"))
        lines.append(f"| {NICE[p]} | {values} |")
    lines.extend([
        "",
        "模型权重散列、每个训练集和 Val 的输入与标签散列、候选预测封存、Qwen 生成环境和路由均记录在完整结果中。历史开发接触限制了独立性判断。",
        "",
        "## 复现",
        "",
        f"本次在 {env['gpu']} 上运行，使用 Python {env['python']}、PyTorch {env['torch']}、CUDA {env['cuda']} 和 Transformers {env['transformers']}。",
        "",
        "在恢复后的研究环境，从仓库根目录依次运行以下命令。源域和目标域的候选计算可跟随 Qwen 缓存并行。逐块缓存以图像 SHA-256、完整原始描述、模型版本和任务为依据。已有同协议回复按回执验证。",
        "",
        "~~~bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1",
        "study=studies/3eed_table2_extent_20261129",
        "../.venv/bin/python -u \"$study/roster.py\"",
        "../.venv/bin/python -u \"$study/qwen_cache.py\" plan",
        "../.venv/bin/python -u \"$study/qwen_cache.py\" decode waymo-train drone-train quad-train waymo-val drone-val quad-val",
        "../.venv/bin/python -u \"$study/features.py\" waymo-train drone-train quad-train waymo-val drone-val quad-val",
        "../.venv/bin/python -u \"$study/train_models.py\" waymo drone quad union",
        "../.venv/bin/python -u \"$study/predict_table.py\"",
        "../.venv/bin/python -u \"$study/score_table.py\"",
        "../.venv/bin/python -u \"$study/export_report.py\"",
        "~~~",
        "",
        "首次复现缺少旧研究缓存时，将 `qwen_cache.py plan` 一行替换为下列命令以从空缓存建立计划。所有输入继续使用同一模型版本和冻结提示词。",
        "",
        "~~~bash",
        "PYTHONPATH=\"$study\" ../.venv/bin/python -c 'import qwen_cache as q; q.reusable = lambda _: ({}, {}); q.plan()'",
        "~~~",
        "",
        "数据和配置核验文件包含公开成员清单、训练配置、评估器散列和四个模型回执。",
        "",
        f"[论文表格](MAIN_TABLE_ZH.md) · [完整结果](results.json) · [训练配置](PROTOCOL.json) · [数据清单]({membership.name}) · [数据缺失明细](inventory.json) · [校验回执](release-seal.json)",
    ])
    (RUN/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
    write(RUN/"release-seal.json",dict(files={f.name:digest(f) for f in
          (payload,membership,audit,RUN/"inventory.json",RUN/"REPORT_ZH.md",RUN/"MAIN_TABLE_ZH.md",HERE/"PROTOCOL.json")},
          code={n:digest(HERE/n) for n in ("common.py","roster.py","qwen_cache.py","features.py","train_models.py",
                                          "predict_table.py","metrics.py","score_table.py","export_report.py")},
          qwen_plan=digest(RUN/"qwen/plan.json"), models={k:v["checkpoint"] for k,v in report["source_models"].items()}))


if __name__=="__main__":
    main()
