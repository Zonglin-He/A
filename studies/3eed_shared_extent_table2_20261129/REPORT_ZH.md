# 冻结 Shared Extent · 3EED Table 2

最终方法为冻结双读出的 Qwen、层次绑定、共享观测区间、原证据路径和单层 Attention 直接排序。四个设置以同一架构、损失和预算训练。Vehicle-only 权重与既有共享区间试验一致，全部 9,694 条 Val 预测逐框复核。Drone-only、Quadruped-only 和 Union 使用各自官方 Train 与固定录制校准。Union 每步从三个平台各采样 32 个视图。

各格依次为 Acc@25 / Acc@50 / mIoU（%）。

## 官方 Table 2

| Verifier 训练域 | 方法 | Vehicle Val | Drone Val | Quadruped Val | Union pooled | 平台等权宏平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | Frozen Qwen | 4.18 / 0.53 / 3.03 | 1.81 / 0.03 / 2.97 | 8.95 / 0.92 / 4.93 | 4.89 / 0.50 / 3.59 | 4.98 / 0.49 / 3.64 |
| Vehicle-only | Ours | 87.76 / 50.61 / 49.91 | 44.67 / 18.63 / 23.95 | 53.11 / 22.64 / 28.40 | 64.03 / 32.32 / 35.42 | 61.85 / 30.63 / 34.09 |
| Drone-only | Ours | 86.94 / 48.68 / 49.06 | 46.15 / 20.68 / 24.84 | 53.21 / 23.36 / 28.57 | 64.19 / 32.41 / 35.42 | 62.10 / 30.91 / 34.16 |
| Quadruped-only | Ours | 83.40 / 36.01 / 41.66 | 36.66 / 8.14 / 18.38 | 53.48 / 20.46 / 27.54 | 59.98 / 22.74 / 30.23 | 57.85 / 21.54 / 29.19 |
| Union | Ours | 87.36 / 49.52 / 49.52 | 46.28 / 20.68 / 24.85 | 55.64 / 26.64 / 30.01 | 65.13 / 33.73 / 36.04 | 63.09 / 32.28 / 34.80 |

六个单源跨平台方向等权宏平均

| Frozen Qwen | Ours |
| ---: | ---: |
| 4.98 / 0.49 / 3.64 | 59.66 / 26.25 / 31.67 |

| 迁移方向 | Frozen Qwen | Shared Extent |
| --- | ---: | ---: |
| Vehicle → Drone | 1.81 / 0.03 / 2.97 | 44.67 / 18.63 / 23.95 |
| Vehicle → Quadruped | 8.95 / 0.92 / 4.93 | 53.11 / 22.64 / 28.40 |
| Drone → Vehicle | 4.18 / 0.53 / 3.03 | 86.94 / 48.68 / 49.06 |
| Drone → Quadruped | 8.95 / 0.92 / 4.93 | 53.21 / 23.36 / 28.57 |
| Quadruped → Vehicle | 4.18 / 0.53 / 3.03 | 83.40 / 36.01 / 41.66 |
| Quadruped → Drone | 1.81 / 0.03 / 2.97 | 36.66 / 8.14 / 18.38 |

## 补充有向 3D IoU

| Verifier 训练域 | 方法 | Vehicle Val | Drone Val | Quadruped Val | Union pooled | 平台等权宏平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | Frozen Qwen | 3.49 / 0.50 / 2.63 | 1.31 / 0.03 / 2.07 | 7.55 / 1.57 / 4.47 | 4.04 / 0.68 / 3.02 | 4.12 / 0.70 / 3.06 |
| Vehicle-only | Ours | 87.57 / 68.75 / 55.42 | 41.82 / 29.36 / 27.42 | 48.80 / 25.17 / 29.11 | 61.78 / 43.46 / 38.85 | 59.40 / 41.09 / 37.32 |
| Drone-only | Ours | 86.25 / 64.78 / 54.23 | 43.90 / 32.94 / 29.01 | 49.56 / 26.98 / 29.58 | 62.13 / 43.56 / 39.02 | 59.90 / 41.57 / 37.61 |
| Quadruped-only | Ours | 81.57 / 50.21 / 45.21 | 38.30 / 16.96 / 21.01 | 51.91 / 23.46 / 28.48 | 59.29 / 31.90 / 32.71 | 57.26 / 30.21 / 31.57 |
| Union | Ours | 87.20 / 68.16 / 55.17 | 44.00 / 32.84 / 28.96 | 52.56 / 29.10 / 31.02 | 63.44 / 45.49 / 39.81 | 61.26 / 43.37 / 38.38 |

六个单源跨平台方向等权宏平均

| Frozen Qwen | Ours |
| ---: | ---: |
| 4.12 / 0.70 / 3.06 | 57.72 / 35.58 / 34.43 |

| 迁移方向 | Frozen Qwen | Shared Extent |
| --- | ---: | ---: |
| Vehicle → Drone | 1.31 / 0.03 / 2.07 | 41.82 / 29.36 / 27.42 |
| Vehicle → Quadruped | 7.55 / 1.57 / 4.47 | 48.80 / 25.17 / 29.11 |
| Drone → Vehicle | 3.49 / 0.50 / 2.63 | 86.25 / 64.78 / 54.23 |
| Drone → Quadruped | 7.55 / 1.57 / 4.47 | 49.56 / 26.98 / 29.58 |
| Quadruped → Vehicle | 3.49 / 0.50 / 2.63 | 81.57 / 50.21 / 45.21 |
| Quadruped → Drone | 1.31 / 0.03 / 2.07 | 38.30 / 16.96 / 21.01 |

## 训练封存

| 训练设置 | 选定轮次 | 更新步数 | 视图呈现 |
| --- | ---: | ---: | ---: |
| Vehicle | 12 | 1,536 | 147,456 |
| Drone | 5 | 1,536 | 147,456 |
| Quadruped | 9 | 1,536 | 147,456 |
| Union | 7 | 1,536 | 147,456 |

评估覆盖 Vehicle 3,782 条、Drone 2,984 条及 Quadruped 2,928 条公开 Val 查询。公开包缺少 Vehicle 官方录制清单中的 6 段 Train 和 4 段 Val。该 Val 已用于项目开发。预测先封存，再使用官方标注评分。原 Tree-Direct 四源表保留存档。

## 复现

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_shared_extent_table2_20261129
../.venv/bin/python -u $study/prepare.py freeze
../.venv/bin/python -u $study/prepare.py build
../.venv/bin/python -u $study/run.py train waymo drone quad union
../.venv/bin/python -u $study/run.py predict
../.venv/bin/python -u $study/run.py score
../.venv/bin/python -u $study/export.py
```

[论文主表](MAIN_TABLE_ZH.md) · [英文 Method 与 Results](PAPER_METHOD_RESULTS.md) · [正式冻结登记](METHOD_LOCK.json) · [训练配置](PROTOCOL.json) · [聚合结果](results.json) · [官方数据清单](../3eed_table2_extent_20261129/DATA_MEMBERSHIP.csv.gz)
