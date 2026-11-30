# C3-Lite-B 论文候选

- [冻结登记](../../QWEN_C3_LITE_B_CANDIDATE.json)
- [中文数学定义](METHOD_ZH.md) · [英文 Method 与图注](METHOD_EN.md)
- [论文 Pipeline 图](pipeline.png)
- [消融与外测报告](REPORT_ZH.md)

## 复现

从原 3EED 工作区的 `qwen-3eed` 仓库根目录执行。开发集复用冻结 Qwen 读出、Lite 实验封存预测以及 D4 的中位数拟合消融预测。外测复用 KITTI 档案索引、Mono3DRefer 录制历史与可用模型权重。缓存、逐查询预测和标注留在原工作区，并由运行封存摘要校验。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
study=studies/3eed_d4_lite_b_paper_20261130
../.venv/bin/python "$study/core_ablation.py" build
../.venv/bin/python "$study/core_ablation.py" score
../.venv/bin/python "$study/validate_external.py" prepare all
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ../.venv/bin/python "$study/validate_external.py" infer all
../.venv/bin/python "$study/validate_external.py" score all
```

线上使用已冻结的 [predict_analytic](../3eed_d4_c3_lite_20261130/c3_lite.py)。复跑开发集单步时延和全量 Lite 分析见[原始比较](../3eed_d4_c3_lite_20261130/REPORT_ZH.md)。
