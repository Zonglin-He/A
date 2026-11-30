# D3 Semantic Ground Filtering

D3 compares frozen Qwen polygon-based removal of visible ground returns with the sealed D2 height-based pipeline. It uses the same 9,694 available 3EED Val queries. See [protocol](PROTOCOL.json) and [results](REPORT_ZH.md).

The run reads the sealed TF2 Qwen replies and native grid metadata, along with D2's sealed predictions. Prerequisite run directories are documented in the preceding [D2 study](../3eed_tf2_depth_only_20261130/README.md).

From the repository root using the established 3EED environment:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRITON_DEFAULT_FP_FUSION=1
python studies/3eed_tf2_semantic_ground_20261130/run.py plan
python studies/3eed_tf2_semantic_ground_20261130/run.py vision
python studies/3eed_tf2_semantic_ground_20261130/run.py build
python studies/3eed_tf2_semantic_ground_20261130/run.py score
python studies/3eed_tf2_semantic_ground_20261130/report.py
```

The `vision` phase resumes from atomic batched replies. The `build` phase normalizes flat coordinate pairs and single-polygon shorthand from these exact raw replies and pins the parser before any label access. Local artifacts, including RGB paths, raw replies, per-query boxes and paired scores, are in `../runs/3eed-tf2-semantic-ground-20261130`. The public package contains code, hashed provenance, and aggregate results.
