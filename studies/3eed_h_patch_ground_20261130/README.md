# Qwen Patch Ground

H0, H1 and H2 use the archived F6 Qwen3-VL-4B and ExtentAttention inputs, checkpoints and evaluation roster. H1 fits a ground plane from a native Qwen patch grid and real LiDAR. H2 lifts the already generated WeVisOne ground mask from G3. H1 requires only the two archived Qwen priors, Qwen visual grids and ground-point responses, and LiDAR. H1 does not run WeVisOne or read target segmentation outputs.

This paired runner uses the F-Patch panel, feature banks and cached Qwen outputs and the G study's sealed G0/G3 predictions, checkpoints and feature banks. First materialize the prerequisites documented in [F-Patch](../3eed_f_patch_evidence_20261130/README.md) and [G](../3eed_f_mask_evidence_20261130/README.md). It does not refit a verifier. The four archived checkpoints differ by training source only and are shared across these three arms.

From the repository root, use the original 3EED environment. The prediction uses GPU for matching the archived argmax decisions and CPU workers for geometry. The evaluator runs on CPU.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_h_patch_ground_20261130
../.venv/bin/python "$study/study.py" predict --workers 10
../.venv/bin/python "$study/study.py" score
../.venv/bin/python "$study/report.py"
```

The normal runner denies label reads during prediction and checks exact archived H0 selections for all four frozen heads and H2 Union selections on every query. It seals all three target platform predictions before scoring. Local runs are stored in `../runs/3eed-h-patch-ground-20261130`. Raw predictions remain local. See [the experiment report](REPORT_ZH.md), [protocol](PROTOCOL.json) and [release checksums](release-seal.json).
