# Depth-only object selection for frozen TF2

This experiment tests removing the 8-NN graph, spanning forest, hierarchy and region-exposure score from TF2. D1 uses the largest existing prior-width depth window. D2 also removes global terrain fitting. D2 filters ground only at locations with a valid Qwen-seed local estimate and keeps all other returns eligible. An uncovered box anchor uses the observed bottom. Both reuse the frozen TF2 two-heading, interval projection and ray selection code.

Run the [TF2 full-Val prerequisites and predictions](../3eed_training_free_full_val_20261130/README.md) first. The experiment reuses the released full-Val roster, the frozen Qwen 2D and 3D outputs, and the checked ground mark and patch-index metadata for each unique image. Patch feature vectors are unnecessary for these two geometry-only variants. This study adds no model calls.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_tf2_depth_only_20261130
../.venv/bin/python "$study/experiment.py" build --workers 8
../.venv/bin/python "$study/experiment.py" score --workers 8
../.venv/bin/python "$study/report.py"
```

Predictions and per-query scores stay under `../runs/3eed-tf2-depth-only-20261130`. The prediction audit blocks annotation files and verifies the fixed TF2 fallback cases. Scoring uses the released 3EED evaluator and opens labels after all three platforms are sealed. See [protocol](PROTOCOL.json), [report](REPORT_ZH.md) and [machine-readable results](results.json).
