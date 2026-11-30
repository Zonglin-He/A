# 正式外部基线复现

[六方向论文主表](MAIN_TABLE_ZH.md) · [完整报告](REPORT_ZH.md) · [实验协议](PROTOCOL.json) · [外部资产](external-assets.json) · [逐方法聚合与配对区间](results.json)

工作目录采用以下布局，路径以仓库位置为基准。从 GitHub 的 `research/3eed-formal-external-20261129` 分支运行。当前 Lean 权重、Qwen 缓存及输入清单由已封存的论文实验目录提供。

```text
3eed/
  .venv/
  assets/
    upstream-3eed/                         # 843a901f5367a6be5cc484b97c6ecad462961dfa
    3eed-native-deps/                      # ipdb, easydict
    3eed-native-runtime/data/roberta_base/ # FacebookAI/roberta-base
    data/3eed_dataset/                      # 3EED release, with splits
    archives/baseline_ckpt_pred.zip
    baseline-3eed/final_6384/ckpt_6384.pth
  qwen-3eed/
  runs/
    3eed-table2-extent-20261129/
    3eed-lean-core-ablation-20261129/
    3eed-lean-paper-20261129/
```

环境为 Python 3.12.16、PyTorch `2.15.0+cu132`、Transformers `4.57.1`、RTX 5090。训练另需 Open3D `0.20.0` 和 TensorBoard `2.21.0`。上游的 PointNet++ 和 ROI 扩展必须与运行时 PyTorch 及 GPU 架构匹配。官方数据、权重和 RoBERTa 按 [3EED 官方安装说明](https://github.com/worldbench/3EED/blob/843a901f5367a6be5cc484b97c6ecad462961dfa/README.md) 放置。历史恢复流程和已冻结缓存格式见 [模型运行器](../../tools/3eed_recovery/README.md) 和 [Table 2 数据审计](../3eed_table2_extent_20261129/REPORT_ZH.md)。

从仓库根目录运行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
study=studies/3eed_formal_external_20261129
python3eed=../.venv/bin/python

# 可选的推理与训练连通性核验。Smoke 产物有独立目录。
"$python3eed" -u "$study/native.py" released_union --smoke 24
"$python3eed" -u "$study/train_native.py" waymo --smoke

# 3EED 发布 Union 权重。逐表达推理封存后独立评分。
"$python3eed" -u "$study/native.py" released_union
"$python3eed" -u "$study/latency.py"
"$python3eed" -u "$study/score.py" --given-class-span

# 可选的 Lean 源域预处理成本重测。只复用冻结 Qwen 缓存。
"$python3eed" -u "$study/prep_cost.py"
"$python3eed" -u "$study/report.py"

# 顺序训练三个匹配单源模型，逐个推理，最后全量评分与导出。
bash "$study/run_matched.sh"
```

单源训练在每个 epoch 结束保留可恢复的优化器和 RNG 状态，依据源域校准集保留最佳模型。三个单源训练分别使用官方脚本的 100 epoch 预算。完整流程使用同一张 GPU，可在 bash 作业退出后重新调用队列继续已封存的进度。成功完成的训练收据位于 `runs/3eed-formal-external-20261129/training/*/complete.json`，按受控分组封存的推理位于 `predictions/`，逐表达聚合前的分数位于 `scores/{waymo,drone,quad}.jsonl.gz`，可发布结果位于 `export/`。

官方发布 Union checkpoint 用于补充。若需另做录制匹配的 Union 训练，可在三个单源作业结束后执行 `train_native.py union` 和 `native.py union`，并在评分器 `--sources` 增加 `union`。该可选训练保持发布基线的 Union 训练顺序和预算，当前主表的六个纯迁移方向由三个单源模型提供。

3EED 跨平台数据、权重、原始 Qwen 回复和逐条预测遵循项目资产边界存放。当前分支的聚合快照与运行状态使用同一轮本地封存输出。
