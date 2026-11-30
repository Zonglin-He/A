# Language-conditioned masks and physical support

This study reuses the published F-Patch roster and F6 baseline from the preceding study. G0 is F6. G1 is a separate, annotation-aware attribution. G2 through G5 use frozen WeVisOne-VL masks in the existing Qwen and LiDAR pipeline. See [protocol](PROTOCOL.json) and [results](REPORT_ZH.md).

## Dependencies

- Run the original F-Patch pipeline through its release seal. The experiment reads its panels, Qwen replies, patch arrays, candidate banks and F6 head. Those locally generated assets live under `../runs/3eed-f-patch-evidence-20261130` relative to the repository.
- Use the original project Python environment for geometry, ranker training and evaluation. The experiment used PyTorch 2.15.0+cu132 on an RTX 5090.
- The standalone mask reader uses the author implementation and Transformers 5.12.1 in an isolated import directory. Run these commands from the repository root.

```bash
mkdir -p ../assets/external-baselines
git clone https://github.com/Tencent/WeVisOne-VL.git ../assets/external-baselines/wevisone-vl
git -C ../assets/external-baselines/wevisone-vl checkout 80ecbdddb9526727c312f2c837d97e0ddf04e01f
../.venv/bin/python -m pip install --target ../assets/wevisone-transformers-5.12.1 'transformers==5.12.1' 'numpy==2.2.6'
../.venv/bin/hf download tencent/WeVisOne-VL-2B \
  --revision fcf8c8ca7fa481b514005ef591c8b72bed39618a \
  --local-dir ../assets/models/WeVisOne-VL-2B/fcf8c8ca7fa481b514005ef591c8b72bed39618a
```

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
mask_study=studies/3eed_f_mask_evidence_20261130
project_python=../.venv/bin/python

"$project_python" "$mask_study/g1_oracle.py"

PYTHONPATH="$(realpath ../assets/wevisone-transformers-5.12.1)" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$project_python" "$mask_study/read_masks.py"

"$project_python" "$mask_study/mask_study.py" train-banks --workers 10
"$project_python" "$mask_study/mask_study.py" val-banks --workers 10
"$project_python" "$mask_study/mask_study.py" fit-g0
"$project_python" "$mask_study/mask_study.py" fit-g5
"$project_python" "$mask_study/mask_study.py" predict
"$project_python" "$mask_study/mask_study.py" score
"$project_python" "$mask_study/report.py"
```

The mask reader groups eight requests per batch and verifies each cache batch before reusing it. Only the annotation-aware diagnostic reads Val truth before generating its own oracle proposals. The normal inference pipeline verifies and seals all target predictions before opening Val truth. Its source job only uses source annotation and the recording-disjoint source calibration set to fit and select each verifier.
