# F 的 Patch–LiDAR 物理证据实验

实验沿用冻结的 F 和两个封存的 Qwen 指代读出。新缓存每张图用一次冻结 Qwen 稀疏地面点提示，同时从同一视觉前向保存并规范化最后一层的未合并 Patch。使用 16×16 预处理像素对应的 Patch 网格，从相机标定投影关联全部有效回波。

## 复跑

需要先恢复 [F 证据消融的封存权重和数据](../3eed_f_evidence_ablation_20261130/README.md)、原始 3EED、官方 evaluator 及已注册的冻结 Qwen。下列命令在仓库根目录执行。各阶段读写 `../runs/3eed-f-patch-evidence-20261130`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
src=studies/3eed_f_patch_evidence_20261130
../.venv/bin/python "$src/read_vision.py"
../.venv/bin/python "$src/patch_study.py" train-banks --workers 12
../.venv/bin/python "$src/patch_study.py" val-banks --workers 12
../.venv/bin/python "$src/patch_study.py" train
../.venv/bin/python "$src/patch_study.py" predict
../.venv/bin/python "$src/patch_study.py" timing
../.venv/bin/python "$src/benchmark_vision.py"
../.venv/bin/python "$src/patch_study.py" score
../.venv/bin/python "$src/report.py"
```

GPU 用于地面点读出、核验器训练和预测、独立视觉计时。目标评分器在所有预测封存后才访问目标真值。阶段输入、代码、权重及目标预测哈希见公开封存回执。图片、点云、逐查询预测和 Patch 张量留在本机。 [协议](PROTOCOL.json) · [报告](REPORT_ZH.md)
