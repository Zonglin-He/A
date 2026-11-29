# ExtentAttention1 · 3EED Table 2 单目标指代

主表使用发布代码的 top-1 单目标评估，纳入公开包中官方加载器返回的 9,694 条 Val 查询。
Frozen Qwen 是两个方法共享的 RGB 冻结前端的原生 3D 预测。Ours 是同一前端、固定物理候选和各源域训练的 ExtentAttention1。各格为 Acc@25 / Acc@50 / mIoU（%）。
[3EED 原论文](https://project-3eed.github.io/static/images/paper.pdf) · [官方代码](https://github.com/worldbench/3EED/tree/843a901f5367a6be5cc484b97c6ecad462961dfa) · [公开数据版本](https://huggingface.co/datasets/RRRong/3EED/tree/129fe3cc45722423c917943a4480ba454eb352bd)

## 主表 · 官方协议

| Verifier 训练域 | 方法 | Vehicle Val | Drone Val | Quadruped Val | Union pooled | 平台等权宏平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | Frozen Qwen | 4.18 / 0.53 / 3.03 | 1.81 / 0.03 / 2.97 | 8.95 / 0.92 / 4.93 | 4.89 / 0.50 / 3.59 | 4.98 / 0.49 / 3.64 |
| Vehicle-only | Ours | 87.89 / 50.19 / 49.78 | 44.27 / 18.30 / 23.88 | 52.36 / 22.98 / 28.24 | 63.73 / 32.15 / 35.30 | 61.51 / 30.49 / 33.97 |
| Drone-only | Ours | 86.57 / 45.64 / 48.18 | 47.08 / 21.65 / 25.26 | 51.64 / 22.17 / 27.78 | 63.86 / 31.16 / 34.96 | 61.76 / 29.82 / 33.74 |
| Quadruped-only | Ours | 85.35 / 43.26 / 46.25 | 39.31 / 12.80 / 20.56 | 53.93 / 25.20 / 28.58 | 61.69 / 28.43 / 33.01 | 59.53 / 27.09 / 31.80 |
| Union | Ours | 87.63 / 49.95 / 49.55 | 46.48 / 21.25 / 25.17 | 54.58 / 26.06 / 29.41 | 64.98 / 33.90 / 35.96 | 62.89 / 32.42 / 34.71 |


| 方向 | Frozen Qwen | Ours |
| --- | ---: | ---: |
| Vehicle → Drone | 1.81 / 0.03 / 2.97 | 44.27 / 18.30 / 23.88 |
| Vehicle → Quadruped | 8.95 / 0.92 / 4.93 | 52.36 / 22.98 / 28.24 |
| Drone → Vehicle | 4.18 / 0.53 / 3.03 | 86.57 / 45.64 / 48.18 |
| Drone → Quadruped | 8.95 / 0.92 / 4.93 | 51.64 / 22.17 / 27.78 |
| Quadruped → Vehicle | 4.18 / 0.53 / 3.03 | 85.35 / 43.26 / 46.25 |
| Quadruped → Drone | 1.81 / 0.03 / 2.97 | 39.31 / 12.80 / 20.56 |
| **六方向宏平均** | 4.98 / 0.49 / 3.64 | 59.92 / 27.52 / 32.48 |

## 补充 · 完整有向 3D IoU

| Verifier 训练域 | 方法 | Vehicle Val | Drone Val | Quadruped Val | Union pooled | 平台等权宏平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | Frozen Qwen | 3.49 / 0.50 / 2.63 | 1.31 / 0.03 / 2.07 | 7.55 / 1.57 / 4.47 | 4.04 / 0.68 / 3.02 | 4.12 / 0.70 / 3.06 |
| Vehicle-only | Ours | 87.81 / 69.35 / 55.50 | 41.69 / 29.09 / 27.32 | 47.85 / 24.90 / 28.80 | 61.54 / 43.53 / 38.76 | 59.12 / 41.11 / 37.21 |
| Drone-only | Ours | 85.88 / 62.00 / 53.25 | 45.61 / 34.28 / 29.60 | 47.40 / 26.50 / 28.88 | 61.86 / 42.75 / 38.61 | 59.63 / 40.93 / 37.24 |
| Quadruped-only | Ours | 84.66 / 59.55 / 50.32 | 39.88 / 22.15 / 23.35 | 51.98 / 26.78 / 29.50 | 61.01 / 38.14 / 35.73 | 58.84 / 36.16 / 34.39 |
| Union | Ours | 87.70 / 69.04 / 55.31 | 44.71 / 33.45 / 29.30 | 50.68 / 28.28 / 30.32 | 63.29 / 45.77 / 39.75 | 61.03 / 43.59 / 38.31 |


| 方向 | Frozen Qwen | Ours |
| --- | ---: | ---: |
| Vehicle → Drone | 1.31 / 0.03 / 2.07 | 41.69 / 29.09 / 27.32 |
| Vehicle → Quadruped | 7.55 / 1.57 / 4.47 | 47.85 / 24.90 / 28.80 |
| Drone → Vehicle | 3.49 / 0.50 / 2.63 | 85.88 / 62.00 / 53.25 |
| Drone → Quadruped | 7.55 / 1.57 / 4.47 | 47.40 / 26.50 / 28.88 |
| Quadruped → Vehicle | 3.49 / 0.50 / 2.63 | 84.66 / 59.55 / 50.32 |
| Quadruped → Drone | 1.31 / 0.03 / 2.07 | 39.88 / 22.15 / 23.35 |
| **六方向宏平均** | 4.12 / 0.70 / 3.06 | 57.89 / 37.36 / 35.32 |

Union 列按全部查询合并计数。平台宏平均等权计算三个 Val 平台，六方向宏平均仅计三个单源模型的六个非对角方向。

## 官方数据成员

| 平台 | 官方 Train 可用 / 列出录制 | Train / 校准查询 | 官方 Val 可用 / 列出录制 | Val 分母 |
| --- | ---: | ---: | ---: | ---: |
| Vehicle | 94 / 100 | 2924 / 758 | 93 / 97 | 3782 |
| Drone | 3 / 3 | 3192 / 922 | 2 / 2 | 2984 |
| Quadruped | 4 / 4 | 4151 / 781 | 3 / 3 | 2928 |

官方加载器从指定 Train/Val 录制读取每个目标标注，并按原类名同义词规则筛选描述。独立执行加载器的成员逻辑与本实验清单一致。公开 ZIP 缺少 Vehicle 的 6 段 Train 和 4 段 Val，加载器在目录缺失时跳过。Drone 和 Quad 的 2,984 和 2,928 条 Val 均计入，这与项目以前使用的 9,310 条面板分母不同。可见录制中入选查询的 RGB 与 LiDAR 文件齐全。Train 和 Val 的 RGB SHA-256 无重合，各平台的训练和内部校准之间也无重合。

## 训练与评分

从同一随机种子分别训练四个核验器。每次训练为 12 轮，每轮 128 步，每步 96 个查询视图。Union 每步从各平台取 32 个视图，三源各有 49,152 个呈现。核验器使用原风险调整 KL、原扰动生成规则和单一相对效用阈值。Qwen、候选生成和推理逻辑冻结。每个模型的轮次和阈值仅由该模型的官方 Train 内部录制校准集决定。四个模型封存后才运行全量目标预测。三个目标预测封存并校验后才读取 Val 框。

| 源域 | 校准轮次 | 阈值 | 更新步数 | 训练视图呈现 |
| --- | ---: | ---: | ---: | ---: |
| Vehicle | 9 | 0.01651123166 | 1,536 | 147,456 |
| Drone | 12 | 0 | 1,536 | 147,456 |
| Quadruped | 8 | 0.6250960827 | 1,536 | 147,456 |
| Union | 10 | 0.03391075134 | 1,536 | 147,456 |

官方评分直接调用发布的旋转 GT 对轴对齐预测 IoU。两个方法的预测角点先转换到官方 loader 坐标系，再生成轴对齐外包框。Vehicle 采用发布的视角旋转，Drone 采用官方高度偏移。如果预测 OBB 与旋转 GT 的几何完全重合，预测转成 AABB 后的官方 IoU 仍可能小于 1。
补充评分沿用官方单目标加载器规定的前七列 GT 几何，预测保留各自原生朝向，并在 LiDAR 坐标中计算实际三维交体体积。发布数据中 Drone 和 Quadruped 的第九列区分车辆与行人，本次按加载器的七列几何评分，以明确封存协议中所指的标注朝向。无法解析或缺少预测的查询以 IoU 0 计入。Acc@25 和 Acc@50 使用严格大于。

## Qwen 缓存与预测覆盖

| 平台划分 | 复用历史 | 复用同图同文本 | 新生成 | 缺失输入 |
| --- | ---: | ---: | ---: | ---: |
| Vehicle Train | 3,682 | 0 | 0 | 0 |
| Drone Train | 0 | 24 | 4,090 | 0 |
| Quadruped Train | 0 | 42 | 4,890 | 0 |
| Vehicle Val | 960 | 0 | 2,822 | 0 |
| Drone Val | 196 | 3 | 2,785 | 0 |
| Quadruped Val | 197 | 9 | 2,722 | 0 |

| Val 平台 | Frozen Qwen 空预测 | Vehicle-only 空预测 | Drone-only 空预测 | Quadruped-only 空预测 | Union 空预测 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vehicle | 176 | 176 | 176 | 176 | 176 |
| Drone | 21 | 21 | 21 | 21 | 21 |
| Quadruped | 12 | 12 | 12 | 12 | 12 |

模型权重散列、每个训练集和 Val 的输入与标签散列、候选预测封存、Qwen 生成环境和路由均记录在完整结果中。历史开发接触限制了独立性判断。

## 复现

本次在 NVIDIA GeForce RTX 5090 上运行，使用 Python 3.12.16、PyTorch 2.15.0+cu132、CUDA 13.2 和 Transformers 4.57.1。

在恢复后的研究环境，从仓库根目录依次运行以下命令。源域和目标域的候选计算可跟随 Qwen 缓存并行。逐块缓存以图像 SHA-256、完整原始描述、模型版本和任务为依据。已有同协议回复按回执验证。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
study=studies/3eed_table2_extent_20261129
../.venv/bin/python -u "$study/roster.py"
../.venv/bin/python -u "$study/qwen_cache.py" plan
../.venv/bin/python -u "$study/qwen_cache.py" decode waymo-train drone-train quad-train waymo-val drone-val quad-val
../.venv/bin/python -u "$study/features.py" waymo-train drone-train quad-train waymo-val drone-val quad-val
../.venv/bin/python -u "$study/train_models.py" waymo drone quad union
../.venv/bin/python -u "$study/predict_table.py"
../.venv/bin/python -u "$study/score_table.py"
../.venv/bin/python -u "$study/export_report.py"
~~~

首次复现缺少旧研究缓存时，将 `qwen_cache.py plan` 一行替换为下列命令以从空缓存建立计划。所有输入继续使用同一模型版本和冻结提示词。

~~~bash
PYTHONPATH="$study" ../.venv/bin/python -c 'import qwen_cache as q; q.reusable = lambda _: ({}, {}); q.plan()'
~~~

数据和配置核验文件包含公开成员清单、训练配置、评估器散列和四个模型回执。

[论文表格](MAIN_TABLE_ZH.md) · [完整结果](results.json) · [训练配置](PROTOCOL.json) · [数据清单](DATA_MEMBERSHIP.csv.gz) · [数据缺失明细](inventory.json) · [校验回执](release-seal.json)
