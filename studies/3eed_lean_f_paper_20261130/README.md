# F 论文方法与复现

[正式方法登记](../../QWEN_FINAL_METHOD.json)将 F 绑定到已验证的构框入口及四个源域权重。`predict --method learned-f` 加载 F 的 Union 核验器，`--verifier-source waymo|drone|quad` 切换至单源权重。输入格式、Qwen 运行环境及评分命令见 [3EED 运行器](../../tools/3eed_recovery/README.md)。

取得 [F 封存资产](../3eed_lean_depth_fallback_20261130/README.md)及 [3EED 外部基线](../3eed_formal_external_20261129/README.md) 后，从仓库根目录按以下顺序运行。模型训练及预测需要 CUDA，几何缓存、外部同查询重评及离线评分使用 CPU。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
../.venv/bin/python studies/3eed_lean_f_paper_20261130/f_paper_ablation.py train-banks
../.venv/bin/python studies/3eed_lean_f_paper_20261130/f_paper_ablation.py val-banks
../.venv/bin/python studies/3eed_lean_f_paper_20261130/finish_f.py fit
../.venv/bin/python studies/3eed_lean_f_paper_20261130/finish_f.py predict
../.venv/bin/python studies/3eed_lean_f_paper_20261130/finish_f.py score
../.venv/bin/python studies/3eed_lean_f_paper_20261130/compare_external.py
../.venv/bin/python studies/3eed_lean_f_paper_20261130/verify_final.py predict
../.venv/bin/python studies/3eed_lean_f_paper_20261130/verify_final.py score
```

[方法](METHOD_ZH.md) · [冻结协议](PROTOCOL.json) · [外部方法主表](MAIN_TABLE_ZH.md) · [核心消融](REPORT_ZH.md)
