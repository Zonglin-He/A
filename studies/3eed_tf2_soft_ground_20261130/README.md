# TF2 Ground Evidence Controls

D4 tests unweighted depth-window selection over all returns. D5 tests a fixed soft prior from the existing D3 ground polygons. The two variants share the bottom face and fitting procedure and keep all returns in their chosen window.

Prerequisites are the cached and sealed [D3 run](../3eed_tf2_semantic_ground_20261130/README.md), its D2 predictions, and the matching 3EED validation inventory. From the repository root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_tf2_soft_ground_20261130
../.venv/bin/python "$study/compare.py" build
../.venv/bin/python "$study/compare.py" score
../.venv/bin/python "$study/replay_d4.py"
../.venv/bin/python "$study/report.py"
```

The local run directory is `../runs/3eed-tf2-soft-ground-20261130`. It retains per-query predictions and paired scores. See the [protocol](PROTOCOL.json) and [report](REPORT_ZH.md) for the official and oriented evaluations.

The standalone D4 entry point is [`standalone_d4.predict`](standalone_d4.py). It accepts the cached or live target 2D and 3D replies with the calibrated frame and uses no ground cue or patch cache. The full replay verifies it against the sealed D4 comparison outputs.
