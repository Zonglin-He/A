# 极简版 Tree-Direct · 3EED Table 2

四种正式训练配置共用冻结的层次绑定、统一构框、单层 Attention 和直接排序。每种配置使用同一预算和各自官方 Train 内部的录制校准。Vehicle-only 复用已封存权重，9,694 条 Val 预测逐框一致。Drone-only、Quadruped-only 和 Union 为按锁定配置训练的权重。Union 每步从三个平台各取 32 个视图。

各格为 Acc@25 / Acc@50 / mIoU（%）。六方向宏平均覆盖三个单源模型的全部非对角迁移。

## 官方指标

| Verifier 训练域 | 方法 | Vehicle Val | Drone Val | Quadruped Val | Union pooled | 平台等权宏平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | Frozen Qwen | 4.18 / 0.53 / 3.03 | 1.81 / 0.03 / 2.97 | 8.95 / 0.92 / 4.93 | 4.89 / 0.50 / 3.59 | 4.98 / 0.49 / 3.64 |
| Vehicle-only | Ours | 87.70 / 50.85 / 49.95 | 44.50 / 18.43 / 23.92 | 53.04 / 22.47 / 28.36 | 63.94 / 32.30 / 35.41 | 61.75 / 30.58 / 34.08 |
| Drone-only | Ours | 86.89 / 48.04 / 48.94 | 46.05 / 20.34 / 24.64 | 54.06 / 23.80 / 28.85 | 64.40 / 32.20 / 35.39 | 62.33 / 30.73 / 34.14 |
| Quadruped-only | Ours | 83.61 / 36.38 / 41.78 | 36.43 / 8.14 / 18.39 | 53.76 / 20.46 / 27.56 | 60.07 / 22.88 / 30.29 | 57.93 / 21.66 / 29.24 |
| Union | Ours | 87.44 / 49.55 / 49.55 | 46.55 / 20.61 / 24.93 | 55.40 / 26.91 / 29.92 | 65.17 / 33.80 / 36.04 | 63.13 / 32.36 / 34.80 |

六个单源跨平台方向等权宏平均

| Frozen Qwen | Ours |
| ---: | ---: |
| 4.98 / 0.49 / 3.64 | 59.75 / 26.21 / 31.71 |

## 补充有向 IoU

| Verifier 训练域 | 方法 | Vehicle Val | Drone Val | Quadruped Val | Union pooled | 平台等权宏平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | Frozen Qwen | 3.49 / 0.50 / 2.63 | 1.31 / 0.03 / 2.07 | 7.55 / 1.57 / 4.47 | 4.04 / 0.68 / 3.02 | 4.12 / 0.70 / 3.06 |
| Vehicle-only | Ours | 87.47 / 68.61 / 55.39 | 41.55 / 29.12 / 27.31 | 48.84 / 24.86 / 29.03 | 61.67 / 43.24 / 38.79 | 59.29 / 40.87 / 37.24 |
| Drone-only | Ours | 86.33 / 64.94 / 54.32 | 43.90 / 33.14 / 28.92 | 50.48 / 27.70 / 29.96 | 62.44 / 43.90 / 39.14 | 60.24 / 41.93 / 37.73 |
| Quadruped-only | Ours | 81.70 / 50.45 / 45.38 | 38.30 / 16.96 / 21.06 | 52.29 / 23.29 / 28.53 | 59.46 / 31.94 / 32.81 | 57.43 / 30.23 / 31.66 |
| Union | Ours | 87.23 / 68.27 / 55.20 | 44.30 / 32.91 / 29.05 | 52.25 / 29.03 / 30.88 | 63.45 / 45.53 / 39.80 | 61.26 / 43.40 / 38.38 |

六个单源跨平台方向等权宏平均

| Frozen Qwen | Ours |
| ---: | ---: |
| 4.12 / 0.70 / 3.06 | 57.87 / 35.67 / 34.51 |

官方分母为 Vehicle 3,782、Drone 2,984、Quadruped 2,928，共 9,694。公开包的 Vehicle 仍缺少 6 段 Train 和 4 段 Val。所有 Qwen 回复及 Val 候选特征来自已核验的缓存。该评估使用项目已曝光的公开 Val。

## 复现命令

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_tree_direct_table2_20261129
../.venv/bin/python -u $study/source.py freeze
../.venv/bin/python -u $study/source.py build
../.venv/bin/python -u $study/fit.py waymo drone quad union
../.venv/bin/python -u $study/matrix.py predict
../.venv/bin/python -u $study/matrix.py score
```

[冻结登记](METHOD_LOCK.json) · [配置](PROTOCOL.json) · [聚合结果](results.json) · [官方数据清单](../3eed_table2_extent_20261129/DATA_MEMBERSHIP.csv.gz)
