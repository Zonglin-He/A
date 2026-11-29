# Lean 物理输入恢复实验

[实验报告](REPORT_ZH.md) · [冻结协议](PROTOCOL.json) · [全部聚合指标](results.json)

从已经恢复 3EED 正式 Lean 数据、缓存和权重的仓库根目录执行。已封存的对照来源是 `runs/3eed-lean-core-ablation-20261129`。新产物统一位于 `runs/3eed-lean-spatial-factorial-20261130`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_lean_spatial_factorial_20261130
python3eed=../.venv/bin/python

"$python3eed" "$study/screen.py" candidates
"$python3eed" "$study/screen.py" score
"$python3eed" "$study/matched.py" train-banks
"$python3eed" "$study/matched.py" val-banks
"$python3eed" "$study/finish.py" fit
"$python3eed" "$study/finish.py" predict
"$python3eed" "$study/finish.py" score
"$python3eed" "$study/report.py"
```

源域校准先封存一份预测，再单独评分；`selection.json` 锁定参与匹配训练的分支。候选银行按批封存，可重跑构建并复用完整的份额。训练和预测使用 CUDA。所有目标预测完毕后才运行最终评分脚本。GitHub 收录聚合结果、配置和代码。逐查询候选及原始数据资产留在本地。
