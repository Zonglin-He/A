# P4 主方法候选，普通 L2 且无中心正则

2026-12-01。P4 用 Qwen 的二维框提取物理支持，再以选中回波的逐轴 min–max 范围作为包含约束。对于 Qwen 与水平 PCA 给出的候选朝向，各做一次有界最小二乘。三维框到二维目标框边界平面的距离，以及三条边长相对 Qwen 尺寸的偏差，都以米计，使用单位权重。

$$
(	heta^*,f^*) =
argmin_{	hetainTheta, finmathcal F_P(	heta)}
left[|r_I(f;	heta)|_2^2+|D(f)-D^Q|_2^2ight].
$$

取拟合误差最小且通过尺寸和相机近平面检查的框。没有有效拟合时，按原规则回退至 Qwen 框或空预测。

| 3EED Val，9,694 条查询 | Acc@25 | Acc@50 | mIoU |
|---|---:|---:|---:|
| 原加权 min–max P4 | 64.60% | 29.24% | 33.32% |
| **当前 P4** | **65.32%** | **32.61%** | **34.93%** |

相对原加权版，mIoU 提高 1.61 pp，95% 配对录制级 CI [+1.07, +2.07] pp。Acc@50 提高 3.36 pp。新增 15 条物理拟合回退，均因 Quadruped 查询未通过近平面检查。官方结果来自已用于开发的 Val。当前独立入口逐条复现了 9,694 条封存预测，核验过程中未读取标签或调用 Qwen。[配对实验](REPORT_ZH.md) · [逐条核验](p4-verification.json)

[当前登记](../../QWEN_P4_CANDIDATE.json) · [原加权 min–max 版登记](../../QWEN_P4_WEIGHTED_MINMAX_CANDIDATE.json) · [原分位版登记](../../QWEN_P4_QUANTILE_CANDIDATE.json) · [当前推理入口](p4_predict.py)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_p4_norm_ablation_20261201
../.venv/bin/python "$study/verify_p4_entry.py" --workers 12
../.venv/bin/python "$study/replay_weighted_p4.py" check
```
