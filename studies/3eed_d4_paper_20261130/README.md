# D4 Paper Release

The default runner is registered in [QWEN_D4_METHOD.json](../../QWEN_D4_METHOD.json). The frozen geometry entry is [standalone_d4.predict](../3eed_tf2_soft_ground_20261130/standalone_d4.py). The [method](METHOD_ZH.md) and [report](REPORT_ZH.md) describe the single-frame protocol and measured outcomes.

## Reproduction

Run from the repository root with the existing 3EED environment and sealed D2–D5 artifacts. The Mono3DRefer commands additionally use the archived one-expression-per-image Mono3DRefer/KITTI panel.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_d4_paper_20261130
../.venv/bin/python "$study/core_ablation.py" predict
../.venv/bin/python "$study/core_ablation.py" score
../.venv/bin/python "$study/module_ablation.py" predict
../.venv/bin/python "$study/module_ablation.py" score
../.venv/bin/python "$study/mono_transfer.py" predict
../.venv/bin/python "$study/mono_transfer.py" score
../.venv/bin/python "$study/report.py"
```

The live entry check uses the default `tools/3eed_recovery/run_qwen_3eed.py predict` on the 12-query smoke manifest described in the [runner instructions](../../tools/3eed_recovery/README.md). Its timing wraps the existing model loader, each Qwen batch with GPU synchronization, and each geometry call. The [receipt](cli-receipt.json) preserves raw timings.

The study run directory is `../runs/3eed-d4-paper-20261130`. Prediction seals precede offline annotation access in both studies.
