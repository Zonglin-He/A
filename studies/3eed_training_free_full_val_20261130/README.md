# Frozen TF2 on full available 3EED Val

This evaluation uses the existing registered TF2 method and the 9,694-query, official single-object Table 2 roster. It consumes the [Table 2 inventory and frozen Qwen outputs](../3eed_table2_extent_20261129/README.md), the [F-Patch auxiliary cache](../3eed_f_patch_evidence_20261130/README.md), the [TF2 pilot release](../3eed_training_free_20261130/README.md), and the [historical F Union prediction release](../3eed_lean_depth_fallback_20261130/README.md). The benchmark does not load or retrain F's verifier. Normal TF2 inference remains documented in the [3EED runner](../../tools/3eed_recovery/README.md).

Run from the repository in the original Qwen environment. The original Table 2 roster has complete paired 2D/3D replies. Use the original Table 2 cache recovery instructions first if reproducing from a workspace that lacks those cache files. Ground prompt and feature capture use the original frozen Qwen batch of eight.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRITON_DEFAULT_FP_FUSION=1
study=studies/3eed_training_free_full_val_20261130
../.venv/bin/python "$study/full_val.py" plan
../.venv/bin/python "$study/full_val.py" vision
../.venv/bin/python "$study/measure.py" predict --workers 8
../.venv/bin/python "$study/measure.py" score --workers 10
../.venv/bin/python "$study/report.py"
```

The CPU prediction stage can run while the GPU stage generates auxiliary data. It processes each group as soon as all its image keys have a checked receipt. Both stages can resume from verified atomic batches. Prediction validates exact TF2 output replay for the previous pilot. The score stage verifies all three complete platform predictions and the paired F release before opening target labels. It checks historical F agreement with the archived official and oriented evaluations.

The local output directory is `../runs/3eed-training-free-full-val-20261130`. Per-query predictions, image/Patch caches, and data paths remain local. See [protocol](PROTOCOL.json), [report](REPORT_ZH.md), and [aggregate results](results.json).
