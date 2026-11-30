# Training-Free Cross-Platform 3D Visual Grounding

The default 3EED runner loads the registered TF2 method. Read the [normal CLI instructions](../../tools/3eed_recovery/README.md). The same Qwen3-VL-4B weights produce the archived 2D/3D prompts and the ground-point prompt with a native patch grid. The geometry entry consumes these results and one calibrated point cloud. TF2 never constructs a learnable verifier and never opens a verifier checkpoint.

The training-free entry finds up to one winning spatial region using geometric connectivity and the original `inside² / exposure` scores. A depth window supplies a physical support when the hierarchy has no eligible region. A prior-sized reference is built for each distinct Qwen/PCA heading in the one region. Extent is projected into the original anchored point- and ray-preserving interval. A first-hit recheck guards each contraction. Stable minimum shared-ray loss determines the output. The geometric ground fallback and horizontal anchors follow the historical code.

The TF0 comparator uses the original archived learned F. Run the earlier [F-Patch/I inputs](../3eed_i_seed_ground_20261130/README.md) and [historical F assets](../3eed_lean_depth_fallback_20261130/README.md) to reproduce the paired experiment. Only the pilot benchmark needs those historical prediction prerequisites. Normal TF2 inference uses the new method registration, source calibration geometry, Qwen weights, and RGB/LiDAR inputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_training_free_20261130
../.venv/bin/python "$study/experiment.py" build --workers 12
../.venv/bin/python "$study/experiment.py" score
../.venv/bin/python "$study/report.py"
```

The main method fits at most two boxes. The benchmark-only build computes the extra regions' geometry for TF3 and TF4, and seals all these proposals before the evaluator may read any target labels. TF4 is deliberately a separate offline selection using true-box point membership. See [protocol](PROTOCOL.json), [report](REPORT_ZH.md), and [checksums](release-seal.json).
