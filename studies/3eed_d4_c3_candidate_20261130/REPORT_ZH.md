# C3 候选冻结与独立录制检验

C3 已冻结为论文候选。录制隔离面板中，C3 较 D4 提高 3.58 pp 有向 mIoU，配对区间跨零。D4 保持原正式登记。

## 冻结候选

C3 的正式候选入口为 [c3_predict.py](c3_predict.py)，对应 [候选登记](../../QWEN_C3_CANDIDATE.json)。D4 保持既有登记，D4 与 C4 是两个核心对照。五个水平参考步长固定为 0、0.05、0.10、0.15 和 0.20 m。继续使用原 Qwen 的二维与三维读出。独立入口在 9,694 条 3EED Val 上重放 D4、C3 和 C4，三者逐框完全一致，所选步长也完全一致。[重放聚合](replay_results.json)

方法包含 Semantic Frustum Binding 和 Cross-Modal Geometric Reconstruction 两个模块。第一个模块选出物理支持并建立 D4 参考。第二个模块从 D4 补全框计算图像方向，移动参考后逐个重建见证和补全，最后在补全框上选取最小图像残差。观测等价只在同一位移的参考框和补全框间成立。[完整数学定义](METHOD_ZH.md)

## 外部录制隔离

使用 Mono3DRefer 原 Train 的图像和指代，以 KITTI Object 的实测 LiDAR 与标定配对。用 KITTI devkit 将影像映射到原始录制。排除 KITTI Tracking、Mono Test、历史 Mono Val 和上一轮专门的 32 录制迁移面板，去重后共排除 108 段。纳入剩余全部 22 个可用图像、9 段录制，每图取一条固定哈希顺序的原始指代。传感器档案成员通过 CRC 校验，复核 Mono 图像尺寸和标定。 [KITTI 原始数据](https://www.cvlibs.net/datasets/kitti/raw_data.php) · [上一轮 32 段迁移协议](../3eed_d4_physical_evidence_20261130/REPORT_ZH.md)

候选代码、源模型及参数在本次评分之前冻结。按上述审计，这是项目内未用于模型推理、评分或选型的原始录制。旧工作曾枚举过 Mono Train 的元数据以筛选录制。基础模型的预训练曝光未知。评估使用带配对 LiDAR 的定向 3D IoU，与 Mono3DRefer 的单目输入不同。

预测与传感器摘要先封存。每条查询的二维、三维两次原读出供冻结 Qwen、D4、C3 和 C4 共用。评分时才读真值框，并用 KITTI Object 标签复核实例关联。区间按录制配对 bootstrap 10,000 次。按查询汇总与录制等权 mIoU 均报告。录制数量较少，结果用来考察迁移方向和不确定性。

## 结果

下表使用有向 3D IoU。查询分母为 22，宏平均的录制分母为 9。阈值均沿用严格大于 0.25 或 0.50。

| 方法 | Acc@25 | Acc@50 | 查询加权 mIoU | 录制等权 mIoU |
| --- | ---: | ---: | ---: | ---: |
| 原生冻结 Qwen | 13.64% | 0.00% | 8.57% | 8.90% |
| D4 | 86.36% | 36.36% | 42.79% | 40.41% |
| C3 | 86.36% | 50.00% | 46.38% | 42.24% |
| C4 | 86.36% | 50.00% | 46.55% | 42.14% |

| 配对差值 | 有向 mIoU（pp，95% CI） | Acc@50（pp，95% CI） |
| --- | ---: | ---: |
| C3 − D4 | +3.58 [−1.32, +7.11] | +13.64 [−8.33, +32.00] |
| C4 − D4 | +3.76 [−0.60, +6.89] | +13.64 [−8.33, +32.00] |
| C3 − C4 | −0.17 [−1.36, +0.82] | 0.00 [0.00, 0.00] |

C3 的 Acc@50 命中数从 8/22 增加到 11/22，20/22 条采用非零位移。按录制等权时，C3 比 D4 高 1.84 pp mIoU，9 段中有 4 段改善。录制大小从 1 到 5 条查询。C4 的查询加权点估计略高，等权录制点估计略低。配对结果支持维持 C3 的候选地位，当前样本不足以确认其迁移收益或据此外测重选 C3 和 C4。 [外测聚合及封存摘要](external_results.json)

开发集上 C3 的 mIoU 为 31.98%，较 D4 的 31.32% 提高 0.65 pp，录制级 95% CI 为 [+0.46, +0.90] pp。开发与外部面板使用不同数据、传感器输入协议和评分口径，各自保留原指标。外部面板包含上一轮未用过的原始录制，数值不与旧 32 段面板直接配对。 [3EED 开发消融](../3eed_d4_local_alignment_20261130/REPORT_ZH.md)

## 复现

在原 3EED 工作区仓库根目录运行，准备阶段读取固定公开档案与历史使用记录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_d4_c3_candidate_20261130
../.venv/bin/python "$study/replay.py"
../.venv/bin/python "$study/external.py" prepare
../.venv/bin/python "$study/external.py" infer
../.venv/bin/python "$study/external.py" score
```

姿态、尺寸、窗口、步长和读出与冻结登记相同。逐查询传感器、语言和坐标数据留在工作区。发布协议与聚合结果。
