# 4.2 Comparison with Existing Methods

以下只列公开方法、冻结基础模型和 Lean Shared Extent。分开报告论文引用行与基于发布预测的逐条重评。所有指标为百分比。

## Union 训练主表

每个分数格为 Acc@25 / Acc@50 / mIoU。SGV 独立标注推理期验证和目标域适应。

| 方法 | 视觉输入 | 3EED 源域监督 | 目标域适应 | 任务新增可训练参数 | 分母 | Vehicle | Drone | Quad | 合并 | 来源 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| BUTD-DETR | LiDAR，彩图配置未公布 | 已监督 | 无目标域自训练 | 未核实 | 原文未给逐查询分母 | 63.41 / 40.88 / — | 44.20 / 8.28 / — | 43.14 / 20.94 / — | 51.41 / 24.80 / — | [3EED Table 2](https://project-3eed.github.io/static/images/paper.pdf) |
| EDA | LiDAR，彩图配置未公布 | 已监督 | 无目标域自训练 | 未核实 | 原文未给逐查询分母 | 65.50 / 41.80 / — | 46.00 / 8.60 / — | 44.00 / 21.50 / — | 52.46 / 25.02 / — | [3EED Table 2](https://project-3eed.github.io/static/images/paper.pdf) |
| WildRefer | 原方法 RGB + LiDAR，转接输入未公布 | 已监督 | 无目标域自训练 | 未核实 | 原文未给逐查询分母 | 51.51 / 10.12 / — | 50.27 / 9.85 / — | 45.36 / 20.29 / — | 49.27 / 13.11 / — | [3EED Table 2](https://project-3eed.github.io/static/images/paper.pdf) |
| 3EED | 点云与点色配置 | 已监督 | 无目标域自训练 | 未核实 | 原文未给逐查询分母 | 80.86 / 50.11 / — | 53.45 / 9.75 / — | 53.31 / 24.08 / — | 63.84 / 29.66 / — | [3EED Table 2](https://project-3eed.github.io/static/images/paper.pdf) |
| SGV-I | RGB 语义验证 + LiDAR 度量假设 | 源域模型 | 推理验证 | 未核实 | 未核实 | — | — | — | — | [BMVC 2026](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01138.html) |
| SGV-I + ST3D++ + SGV-T | RGB + LiDAR | 源域模型 | **目标域伪标签自训练** | 未核实 | 未核实 | — | — | — | — | [BMVC 2026](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01138.html) |
| Frozen Qwen3-VL-4B | RGB | 无任务监督 | 无 | 0 | 9,694 | 4.18 / 0.53 / 3.03 | 1.81 / 0.03 / 2.97 | 8.95 / 0.92 / 4.93 | 4.89 / 0.50 / 3.59 | 当前官方评分器 |
| **Ours** | RGB + LiDAR | 源域仅训练 Verifier | 无 | 160,705 | 9,694 | 85.33 / 44.87 / 47.25 | 43.77 / 12.97 / 21.70 | 52.53 / 20.77 / 27.13 | 62.63 / 27.77 / 33.31 | 当前官方评分器 |

公开 Val 的可用分母为 3,782 / 2,984 / 2,928。Vehicle 清单中四段录制未随公开包发布。原论文 Table 2 只刊出单目标 Acc@25 / Acc@50。原文的 platform-aware preprocessing 与目标域伪标签自训练分开标注。原文表格的训练设置、模态、分母及聚合方法与本地不全相同。
SGV 的可验证公开摘要给出相对增量，缺少可核对到当前分母的绝对指标或权重。留空等待原论文结果或逐例资产。

## 原作者 3EED 的同查询配对重评

匹配键为平台、录制、帧和规范化指代文本。发布器每帧只保留一个预测，Vehicle 另有 1,078 个不同文本的本地查询，未纳入配对子集。发布框为官方评分坐标下的轴对齐框。按官方 rotated-vs-aligned 评价器重评。

| 平台 | 匹配数 / 本地分母 | 3EED 作者发布预测 | Ours |
| --- | ---: | ---: | ---: |
| Vehicle | 2,704 / 3,782 | 79.03 / 46.30 / 44.86 | 84.58 / 42.05 / 45.82 |
| Drone | 2,984 / 2,984 | 52.78 / 9.99 / 22.15 | 43.77 / 12.97 / 21.70 |
| Quad | 2,928 / 2,928 | 53.01 / 24.01 / 27.90 | 52.53 / 20.77 / 27.13 |
| 合并 | 8,616 / 9,694 | 61.10 / 26.15 / 31.23 | 59.55 / 24.74 / 31.11 |

Ours − 3EED 在配对子集的 mIoU 95% CI 为 [-9.35, +5.64] pp。Acc@50 区间为 [-25.05, +11.23] pp。按平台分层、录制成组。对照采用发布的权重推理结果，复算与其归档 IoU 的最大逐例差小于 0.00004。
[官方发布预测](https://huggingface.co/datasets/RRRong/3EED/blob/main/baseline_ckpt_pred.zip) · [配对结果](external_3eed.json)

[四源矩阵、机制、消融与复现](PAPER_EXPERIMENTS_ZH.md) · [实验清单](CHECKLIST_ZH.md)
