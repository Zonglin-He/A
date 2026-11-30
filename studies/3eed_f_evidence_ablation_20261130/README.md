# F 的回波保留与证据共享消融

正式 F 来自 [QWEN_FINAL_METHOD.json](../../QWEN_FINAL_METHOD.json)。本实验需要其四源归档中的 Union 权重、五视图训练协议和冻结 Qwen 缓存。两个实验分别固定证据划分或 4×4 回波保留。从仓库根目录运行以下命令。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
work=studies/3eed_f_evidence_ablation_20261130
../.venv/bin/python "$work/evidence_run.py" train-banks --workers 14
../.venv/bin/python "$work/evidence_run.py" val-banks --workers 14
../.venv/bin/python "$work/evidence_run.py" timing
../.venv/bin/python "$work/evidence_run.py" fit
../.venv/bin/python "$work/evidence_run.py" predict
../.venv/bin/python "$work/evidence_run.py" score
../.venv/bin/python "$work/verify_audit.py"
../.venv/bin/python "$work/report.py"
```

`fit` 与 `predict` 使用 CUDA。三平台的目标预测全部通过封存验证之后，CPU 评分才读取目标真值。逐查询资产和权重留在本机 `runs/3eed-f-evidence-ablation-20261130`。
