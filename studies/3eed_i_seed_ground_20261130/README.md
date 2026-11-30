# Direct Qwen ground seeds

The study uses the same 3EED development roster and four frozen Qwen3-VL-4B / F6 verifier inputs used in [H](../3eed_h_patch_ground_20261130/README.md). Complete the documented H prerequisites first. It verifies the archived panel, Qwen ground marks, patch grids, F6 predictions, and source checkpoints. The I1 and I2 geometry paths neither import a segmentation model nor lift a target mask.

I1 lifts calibrated LiDAR returns from the exact Qwen-marked patches. Five nearest horizontal returns within 3 m and height MAD at most 0.20 m define a local ground median. Sites without reliable support retain the archived geometry-only estimate. This global fit is evaluated at most once per query and only if needed. I2 supplies the same geometry-only fallback everywhere while preserving the F6 graph, Qwen priors, and verifier. The historical F6 control is I0.

The foreground interface in `recovery_tree.py` is the historical F-Patch tree with one explicit binary foreground input. Graph distances, point-to-region association and sorting still use the original coordinates. The candidate XY anchor is obtained from the original constructor. Only the ground height in its vertical anchor is evaluated locally. Full calibrated projection returns are shared, and the graph still uses the archived scene sample.

Run from the repository root in the original 3EED environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_i_seed_ground_20261130
../.venv/bin/python "$study/run_study.py" build --workers 10
../.venv/bin/python "$study/run_study.py" predict
../.venv/bin/python "$study/run_study.py" score
../.venv/bin/python "$study/report.py"
```

The banks and predictions are label-blind. The verifier runs on the same CUDA precision configuration used for the archived H0 predictions. The scorer verifies all platform receipts before opening target labels. See [protocol](PROTOCOL.json), [report](REPORT_ZH.md) and [release hashes](release-seal.json). Local records are under `../runs/3eed-i-seed-ground-20261130`.
