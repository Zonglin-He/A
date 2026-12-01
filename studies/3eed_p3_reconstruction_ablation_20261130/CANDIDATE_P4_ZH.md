# P4 主方法候选

2026-11-30。用户选定「对称损失＋删除射线评分＋Qwen/PCA 双朝向」作为新的主方法候选，暂名 P4。P3 保留原冻结实现，作为完整重建后端的配对对照。[P4 登记](../../QWEN_P4_CANDIDATE.json)

## 语义与物理证据绑定

复用冻结 Qwen3-VL-4B 的二维定位和三维先验。沿用 P3 的地面过滤、加权深度 KDE 和 MAD，从二维区域提取 LiDAR 支持。回波选择独立于预测尺寸。

## 统一几何重建

以 Qwen 和支持点水平 PCA 的朝向为候选，按原规则合并等价朝向。对每个朝向，用支持点的稳健分位数给出六面的可行域。随后求解

$$
\hat f_\theta = \arg\min_{f\in\mathcal F_P(\theta)}
\left[\sum_{k\in\mathcal K}r_k(f;\theta)^2+E_Q(f)+10^{-6}\|c(f)-\bar q\|_2^2\right].
$$

$r_k$ 为沿用原归一化尺度的图像视锥残差，$E_Q$ 为原尺寸先验项，$\bar q$ 是支持分位区间的中心。每个朝向执行一次有界最小二乘，保留原尺寸与近平面有效性检查。在有效候选中按同一拟合目标选最小值。无有效候选时沿用 P3 的原生框或空框回退。新增模型调用和任务训练均为零。[独立推理入口](p4_predict.py)

## 选型结果

| 3EED Val，9,694 条查询 | Acc@25 | Acc@50 | mIoU | 有向 mIoU |
|---|---:|---:|---:|---:|
| P3 | 64.06% | 28.58% | 33.45% | 32.52% |
| P4 | 65.08% | 27.92% | 33.02% | 31.59% |

相对 P3，P4 的官方 mIoU 差值为 −0.43 pp，录制级 95% CI 为 [−1.24, +0.44] pp，Acc@50 差值为 −0.66 pp，区间为 [−2.53, +0.90] pp。已有计时每平台取 60 条查询，CPU 后处理由 14.90 ms 降至 12.40 ms，其中重建由 4.23 ms 降至 1.77 ms。该计时复用 Qwen 缓存。现有证据来自已用于开发的 3EED Val 原始尺寸先验条件。[完整消融和计时协议](REPORT_ZH.md)

## 逐查询核验

使用已封存的输入与预测，在仓库根目录执行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
../.venv/bin/python studies/3eed_p3_reconstruction_ablation_20261130/verify_p4.py --workers 14
```

[逐查询核验汇总](p4-verification.json)
