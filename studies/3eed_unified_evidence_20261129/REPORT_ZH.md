# 3EED · 共享观测区间与统一证据恢复

在公开 3EED 的 9,694 条 Val 上，用冻结 Tree-Direct 作配对对照。只比较 Unified Extent 与 Unified Evidence 两种几何改动。每个变体使用相同 Vehicle-only 官方源域、录制划分、五视图和 1,536 步预算。两次 Qwen 读出、层次绑定、90° 姿态、14 维节点特征、8 维关系特征、单层 Attention 和直接排序沿用冻结配置。

- **Unified Extent** 的合并 mIoU 为 35.42%，相对冻结对照 +0.01 pp。Acc@50 变化 +0.02 pp。
- **Unified Evidence** 的合并 mIoU 为 34.33%，相对冻结对照 -1.09 pp。Acc@50 变化 -0.85 pp。

## 官方 3EED 评分

各格为 Acc@25 / Acc@50 / mIoU（%）。

| 方法 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 Tree-Direct | 87.70 / 50.85 / 49.95 | 44.50 / 18.43 / 23.92 | 53.04 / 22.47 / 28.36 | 63.94 / 32.30 / 35.41 | 61.75 / 30.58 / 34.08 |
| Unified Extent | 87.76 / 50.61 / 49.91 | 44.67 / 18.63 / 23.95 | 53.11 / 22.64 / 28.40 | 64.03 / 32.32 / 35.42 | 61.85 / 30.63 / 34.09 |
| Unified Evidence | 87.31 / 49.95 / 49.45 | 42.39 / 17.83 / 22.43 | 50.89 / 21.45 / 26.92 | 62.48 / 31.45 / 34.33 | 60.20 / 29.74 / 32.93 |

## 补充有向 IoU

| 方法 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 Tree-Direct | 87.47 / 68.61 / 55.39 | 41.55 / 29.12 / 27.31 | 48.84 / 24.86 / 29.03 | 61.67 / 43.24 / 38.79 | 59.29 / 40.87 / 37.24 |
| Unified Extent | 87.57 / 68.75 / 55.42 | 41.82 / 29.36 / 27.42 | 48.80 / 25.17 / 29.11 | 61.78 / 43.46 / 38.85 | 59.40 / 41.09 / 37.32 |
| Unified Evidence | 86.73 / 66.23 / 54.64 | 39.75 / 28.82 / 25.96 | 46.99 / 23.84 / 27.53 | 60.26 / 41.91 / 37.62 | 57.82 / 39.63 / 36.04 |

## GT 类别分层

类别只在预测封存后用于分析。Waymo 的 othervehicle 按机动车统计。公开标注中的类别分布如下。

- Vehicle bus 11，car 2,444，cyclist 77，othervehicle 5，pedestrian 1,182，truck 63

- Drone car 2,934，pedestrian 50

- Quadruped car 2,027，pedestrian 901

### 机动车 · 7,484 条

各平台分母为 Vehicle 2,523、Drone 2,934、Quadruped 2,027。

| 方法 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 Tree-Direct | 91.32 / 51.49 / 53.65 | 44.21 / 18.44 / 23.86 | 46.47 / 25.31 / 27.51 | 60.70 / 31.44 / 34.89 | 60.67 / 31.74 / 35.00 |
| Unified Extent | 91.40 / 51.53 / 53.63 | 44.38 / 18.64 / 23.89 | 46.57 / 25.46 / 27.60 | 60.82 / 31.57 / 34.92 | 60.78 / 31.88 / 35.04 |
| Unified Evidence | 91.64 / 51.57 / 53.62 | 42.06 / 17.93 / 22.35 | 45.29 / 25.51 / 26.46 | 59.65 / 31.32 / 34.01 | 59.66 / 31.67 / 34.15 |

有向 IoU 的合并结果为 冻结 Tree-Direct 58.08 / 48.80 / 40.02，Unified Extent 58.27 / 49.05 / 40.12，Unified Evidence 57.50 / 48.73 / 39.26。

### 非机动车 · 2,210 条

各平台分母为 Vehicle 1,259、Drone 50、Quadruped 901。

| 方法 | Vehicle | Drone | Quadruped | 合并 | 平台宏平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 Tree-Direct | 80.46 / 49.56 / 42.53 | 62.00 / 18.00 / 27.38 | 67.81 / 16.09 / 30.29 | 74.89 / 35.20 / 37.20 | 70.09 / 27.89 / 33.40 |
| Unified Extent | 80.46 / 48.77 / 42.45 | 62.00 / 18.00 / 27.37 | 67.81 / 16.32 / 30.20 | 74.89 / 34.84 / 37.12 | 70.09 / 27.69 / 33.34 |
| Unified Evidence | 78.63 / 46.70 / 41.08 | 62.00 / 12.00 / 27.06 | 63.49 / 12.32 / 27.94 | 72.08 / 31.90 / 35.41 | 68.04 / 23.67 / 32.03 |

有向 IoU 的合并结果为 冻结 Tree-Direct 73.80 / 24.43 / 34.61，Unified Extent 73.67 / 24.52 / 34.58，Unified Evidence 69.64 / 18.82 / 32.10。

## 区间和射线审计

保留 13 个候选的上限。主区域的 PCA 与 Qwen 原始方向各取先验投影、区间下界和参考上界。两个 90° 假设各取先验投影。替代区域给出两个姿态候选，Unified Evidence 可用每个替代区域自己的 Selection 投影。

Unified Extent 沿用原证据路径。Unified Evidence 对各类别使用同一个 Fit-only 树，有物理区域时构框，存在首交观测时增加投影。无区域时根据可用中央深度生成基础候选，低于已有五回波门槛时保留 Qwen。

| 方法 | 推理求交调用 | 有效区间 | 查询有可审计的框对 | 独立审计中变化的射线实例 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 Tree-Direct | 112,356 | — | — | — |
| Unified Extent | 89,847 | 37,223 | 6,254 | 10,803 / 4,286,617 |
| Unified Evidence | 150,238 | 66,309 | 8,410 | 16,935 / 8,891,634 |

审计仅比较实际发生几何调整的候选与其参考框。各次投影共享 Selection 来构造区间，并在该组射线上核对首交。Audit 单独比较命中状态与深度，统计不反馈给候选、核验器或最终选择。Unified Extent 的 H/A 延续原整样本回退，因此独立 Audit 的分母只计其隔离式拟合路径。两种变体的 Selection 首交验证均可在数值检查失败时回退。审计同一条射线可用于多个框对，记录的是射线实例。

## 损失等价与复现

批量软标签交叉熵等于原风险系数为零的 KL 加目标熵。用两组各 96 个真实源域训练视图核对，logits 梯度的最大绝对误差均为 0。

本轮评测沿用已曝光的公开 Val。正式 Tree-Direct 的配置、权重和预测保留封存版本。3EED 官方评分和有向补充评分复用了同一适配器。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_unified_evidence_20261129
../.venv/bin/python -u $study/banks.py waymo-train waymo-val drone-val quad-val --workers 14
../.venv/bin/python -u $study/evaluate.py train
../.venv/bin/python -u $study/evaluate.py predict
../.venv/bin/python -u $study/report.py --score
```

[冻结 Tree-Direct 四源评估](../3eed_tree_direct_table2_20261129/REPORT_ZH.md) · [实验协议](PROTOCOL.json) · [聚合结果](results.json) · [校验回执](release-seal.json)
