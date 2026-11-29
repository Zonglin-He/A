# 层次绑定与 Qwen/PCA 论文候选

[D 候选登记](../../QWEN_PAPER_CANDIDATE.json)锁定逐区域 Qwen/PCA 朝向、Fit-only 层次绑定和共享观测区间。候选直接按核验器得分取 `argmax`。方法有 160,705 个额外可训练参数，最多 18 个候选。默认权重是 Union，另有 Vehicle、Drone 和 Quad 源域权重。

## 单查询推理

在仓库根目录，使用原运行器文档所定义的 `frame` 和两次冻结 Qwen 读出的 `replies`。登记会校验构框依赖和默认权重的 SHA-256。

```python
from pathlib import Path
import sys

sys.path.insert(0, "tools/3eed_recovery")
from run_qwen_3eed import read, registered_predictor, source_paths

source_paths(Path("../assets/upstream-3eed"))
method = read(Path("QWEN_PAPER_CANDIDATE.json"))
predict = registered_predictor(method)
output = predict(frame, replies)
```

源域权重与实验报告使用的四源权重逐文件列在 [METHOD_LOCK.json](METHOD_LOCK.json)。上面的通用锁定加载器默认检查 Union 哈希。以下方式验证并调用其余已封存权重。

```python
import sys

sys.path.insert(0, "studies/3eed_lean_depth_fallback_20261130")
from candidate_entry import predict
from run_qwen_3eed import checked_file, digest

lock = read(checked_file(method["method_lock"]))
spec = lock["source_checkpoints"]["waymo"]
weights = Path("..") / spec["workspace_path"]
assert digest(weights) == spec["sha256"]
output = predict(frame, replies, str(weights.resolve()))
```

## 深度窗回退对照

先用[上一轮 2×2 的复现说明](../3eed_lean_spatial_factorial_20261130/README.md)取得封存的 C/D 训练与验证候选、四个 D 权重及逐查询预测。下列命令在已有归档和冻结 Qwen 缓存的环境执行，路径布局由已有 3EED 运行器管理。`train` 与 `predict` 用 CUDA，`score` 用 CPU。`verify_entry` 执行真实缓存回放。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
../.venv/bin/python studies/3eed_lean_depth_fallback_20261130/fallback_study.py train
../.venv/bin/python studies/3eed_lean_depth_fallback_20261130/fallback_study.py predict
../.venv/bin/python studies/3eed_lean_depth_fallback_20261130/fallback_study.py score
../.venv/bin/python studies/3eed_lean_depth_fallback_20261130/verify_entry.py
```

外部资产和本地缓存留在工作区。可公开复核的材料包括[执行锁](lock.json)、[训练和预测凭据](receipts.json)、[发布校验](release-seal.json)、[推理入口回放](entry-replay.json)与[完整实验结果](REPORT_ZH.md)。
