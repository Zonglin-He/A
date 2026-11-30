# BUTD-DETR 本地复现

使用原作者模型、单尺度 PointNet++、Hungarian matcher 和原训练损失，并接入官方 3EED 的原始 XYZ、语言与几何评分器。室外输入按 3EED Appendix B.1 使用无预计算检测提案设置。原作者代码与基准代码分别固定在 `10570e0b6826d4a236b18c2c8fac5903866e1c60` 和 `843a901f5367a6be5cc484b97c6ecad462961dfa`。两份仓库的 PointNet++ CUDA 扩展源码逐文件一致，运行时复用已编译的扩展。

本地复现采用 256 个查询、100 epoch、batch 24、FP32 和源域录制级校准。初始化从通用冻结 RoBERTa 和随机点云网络开始。用固定的输入内名词读出选择 top-1，预测先封存，随后独立评分。使用 `BUTD-DETR · Local Reproduction` 标记，不与作者 Table 2 的既有分数合并。该表的具体适配训练配置未随公开权重发布。

| 源域 | 拟合表达 | 校准表达 | 训练预算 |
| --- | ---: | ---: | ---: |
| Vehicle | 2,924 | 758 | 100 epoch |
| Drone | 3,192 | 922 | 100 epoch |
| Quadruped | 4,151 | 781 | 100 epoch |
| Union | 10,267 | 2,461 | 100 epoch |

已完成一次 Vehicle-only GPU 训练和校准连通性测试。四源正式队列已启动，阶段输出保存在 `runs/3eed-formal-external-20261129/butd-local-port`。评分和聚合在同一队列内执行。

```bash
git clone https://github.com/nickgkan/butd_detr.git ../assets/external-baselines/butd-detr
git -C ../assets/external-baselines/butd-detr checkout 10570e0b6826d4a236b18c2c8fac5903866e1c60
bash studies/3eed_formal_external_20261129/run_butd.sh
```

需要先准备 [3EED 环境及本地数据](README.md)。发布结果包含协议、源域模型选择与运行聚合。数据、逐表达输出和学习权重存放在本地。

[BUTD-DETR 官方实现](https://github.com/nickgkan/butd_detr) · [3EED 论文 Appendix B.1](https://project-3eed.github.io/static/images/paper.pdf)
