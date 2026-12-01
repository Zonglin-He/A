# P4 主方法候选，原始回波 min–max 包络

2026-12-01。P4 在选中的 LiDAR 回波上逐轴取最小值和最大值。用这个范围建立硬包络，并用其中点作为原弱中心正则的锚点。旧分位版登记见 [P4 分位版归档](../../QWEN_P4_QUANTILE_CANDIDATE.json)。[当前登记](../../QWEN_P4_CANDIDATE.json)

## 方法

冻结 Qwen3-VL-4B 仍按原协议提供目标的二维框、尺寸和朝向。绑定阶段继续用地面过滤、加权深度 KDE 和 MAD 提取支持回波。每个 Qwen 或 PCA 朝向下，将回波换到对应的局部坐标系。令 $m_j$ 和 $M_j$ 为第 $j$ 轴的最小值和最大值，最终框的下界 $ell_j$ 和上界 $u_j$ 必须满足 $\ell_j\le m_j$、$u_j\ge M_j$。因此，候选最终框包含同朝向的 min–max 包络。

重建目标保留两个软约束，即对称的视觉视锥残差和 VLM 长宽高先验。弱中心正则仍用原权重。每个候选朝向做一次有界最小二乘，在通过原尺寸与近平面检查的解中选拟合误差最小者。物理支持不足或各朝向均无有效解时，用原 Qwen 框或空框回退。 [推理入口](p4_minmax_predict.py)

## 结果与核验

| 3EED Val，9,694 条查询 | Acc@25 | Acc@50 | mIoU |
|---|---:|---:|---:|
| 旧 P4，5–95% 分位 | 65.08% | 27.92% | 33.02% |
| 当前 P4，min–max | 64.60% | 29.24% | 33.32% |

新入口使用同一批缓存逐条复现了 9,694 条封存预测。mIoU 差值为 +0.29 pp，95% 配对录制级区间为 [−0.12, +1.03] pp。评估使用此前参与研究开发的 3EED Val。 [已封存实验结果](pure-minmax-results.json) · [新入口核验](p4-minmax-verification.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_p4_evidence_constraints_20261201
../.venv/bin/python "$study/verify_minmax_entry.py" --workers 14
```

旧三项研究封存时使用分位版登记。用原脚本和归档登记核查旧结果。

```bash
../.venv/bin/python "$study/replay_quantile_studies.py" experiment.py check
../.venv/bin/python "$study/replay_quantile_studies.py" diagnose_minmax.py check
../.venv/bin/python "$study/replay_quantile_studies.py" pure_minmax.py check
```
