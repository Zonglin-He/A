# P3 主要研究候选

2026-11-30 · 六面重建冻结决定

选择 P3 作为主要研究候选。这个决定优先考虑方法简洁性和几何约束统一性，接受在 3EED 验证集上测得的精度变化。P2 继续作为增加地面软锚的配对消融。[P3 登记](../../QWEN_P3_CANDIDATE.json)

## 冻结方法

Module 1 沿用 P2 的图像 ROI、地面过滤、加权深度 KDE 和 MAD。该模块将冻结 Qwen 的语言条件下二维定位与真实 LiDAR 绑定。地面估计只用于点云过滤。

Module 2 从绑定回波的稳健轴向分位构建六面箱形包络。每个既有朝向候选直接用 RGB 视锥、VLM 尺寸先验和微弱中心正则求解。所有 LiDAR 面软锚均为零，包括地面项，也无需计算面可靠性权重。姿态选优使用既有归一化拟合残差与截断首交残差。输出选中候选，无额外重建。冻结入口使用原始 Qwen 尺寸先验与缓存。模型修订、约束和实现见登记。 [P3 独立入口](p3_predict.py)

## 决策依据及实验留档

选择依据为 3EED Val 的 9,694 条配对查询。相对 P2，P3 的官方 mIoU 为 33.45%（−0.40 pp），Acc@25 为 64.06%（+0.38 pp），Acc@50 为 28.58%（−1.12 pp）。Acc@50 差值的录制级 95% CI 为 [−2.34, −0.03] pp。接受这组变化是研究取舍，消融报告保留其原始判定和完整结果。

Mono3DRefer 与 KITTI 的原始尺度结果也保留，包括 P3 的有向 mIoU 分别下降 2.18 和 2.76 pp，以及 Acc@50 分别下降 4.15 和 5.32 pp。三套面板曾参与开发，P3 冻结核验只覆盖 1.00× 尺寸。保留所有面板的正负结果和配对置信区间。[原始消融报告](REPORT_ZH.md) · [全量聚合数据](results.json) · [全量独立入口核验](freeze-verification.json)

## 后续研究

后续研究聚焦冻结 VLM 的世界知识利用与语义物理绑定。六面求解器及其约束冻结。此前正确与错配部件读出的对照保留为世界知识研究的已有证据。[世界知识对照](../3eed_semantic_boundary_20261130/REPORT_ZH.md)

## 核验命令

在具有原封存 RGB–LiDAR 输入、标定及 Qwen 缓存的 3EED 仓库根目录执行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
../.venv/bin/python studies/3eed_p3_no_ground_anchor_20261130/verify_candidate.py
```
