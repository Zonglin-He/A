# Qwen 单帧三维指代

当前论文主方法为 **D4 · Training-Free Cross-Platform 3D Visual Grounding**。冻结的 Qwen3-VL-4B 提供目标二维框与三维先验。D4 在标定后的二维窗内选取回波最多的深度窗，分别用 Qwen 和 PCA 朝向构框，再通过观测约束投影尺寸、比较射线残差。底面由选中支持点的最小高度确定。任务新增可训练参数和训练步数均为零。

[当前方法登记](QWEN_D4_METHOD.json) · [论文方法](studies/3eed_d4_paper_20261130/METHOD_ZH.md) · [论文实验报告](studies/3eed_d4_paper_20261130/REPORT_ZH.md) · [运行方式](tools/3eed_recovery/README.md)

## 推理入口与结果

`predict` 默认使用 D4，也可显式传入 `--method paper`、`--method training-free` 或 `--method d4`。在线推理有两项冻结 Qwen 读出（2D、3D），无需地面提示或 Patch 特征。使用标定将 LiDAR 投到原图。输出为原始 LiDAR 坐标中的 `[x, y, z, length, width, height, yaw]`。

在 9,694 条可用 3EED Val 查询上，D4 的官方 Acc@25 / Acc@50 / mIoU 为 **57.86% / 26.33% / 31.32%**，有向 3D IoU 口径为 **52.86% / 27.78% / 31.28%**。历史 TF2 可通过 `--method tf2` 回放。历史 F 可通过 `--method learned-f` 回放。 [D4 逐平台结果](studies/3eed_tf2_soft_ground_20261130/REPORT_ZH.md) · [历史 TF2](QWEN_TRAINING_FREE_METHOD.json) · [历史 F](QWEN_FINAL_METHOD.json)

## 历史射线加顶缩的 Ordinary Validation

这里记录旧射线加顶缩入口在 9,310 条已曝光 3EED Ordinary Validation 描述上的历史结果。汇总按三个目标平台等权。

| 目标平台 | 描述数 | Acc@25 | Acc@50 | mIoU |
|---|---:|---:|---:|---:|
| Waymo | 3,782 | 80.49% | 59.04% | 50.20% |
| Drone | 2,792 | 34.20% | 25.97% | 23.38% |
| Quad | 2,736 | 48.32% | 26.68% | 28.06% |
| **三平台等权** | **9,310** | **54.34%** | **37.23%** | **33.88%** |

旧射线加顶缩相对同批冻结 `C_ray_simple` 的 Acc@50 提高 **2.82 个百分点**，相对三轴收缩的 Acc@50 低 **0.24 个百分点**。两种收缩入口均在 9,310 条上逐框复现封存预测。 [逐平台与录制结果](studies/3eed_qwen_extent_height_only_20261122/results/metrics.csv) · [配对结果](studies/3eed_qwen_extent_height_only_20261122/results/paired.csv) · [入口复放](studies/3eed_qwen_extent_height_only_20261122/results/live_replay.json)

## 历史研究资料

在与普通 Validation 的录制、RGB 和 LiDAR 均分离的 **1,536 条**普通描述上，旧射线加顶缩的 Acc@25、Acc@50 和 mIoU 分别为 **58.98%、34.18%、33.73%**。冻结 `C_ray_simple` 的 Acc@50 为 31.51%，配对救回 48 条、误改 7 条。两批数据均有项目研发曝光记录。 [双队列实验](studies/3eed_qwen_height_only_paper_20261123/REPORT_ZH.md) · [实验图](studies/3eed_qwen_height_only_paper_20261123/results/paper_figure.pdf) · [独立复算](studies/3eed_qwen_height_only_paper_20261123/results/independent_recount.json)

同框高、同观测的消融中，保留原底面在普通 Validation 上比尽量对称收缩高 **2.12 pp Acc@50**。换用 WildDet3D 的冻结三维输出后，顶缩的配对增量为 **+0.48 pp**。Talk2Car–mini 的 113 条外部复测中，两组 Acc@50 均为 **11.50%**。 [同高消融、三维前端替换与外部复测](studies/3eed_height_only_transfer_20261123/REPORT_ZH.md) · [补充实验图](studies/3eed_height_only_transfer_20261123/results/transfer_figure.pdf)

冻结 Qwen 的语义与度量机制实验见 [实验协议](studies/3eed_motivation_next_20261128/PROTOCOL_ZH.md) 和 [首轮实测及复跑命令](studies/3eed_motivation_next_20261128/RESULTS_ZH.md)。

二维专用推理、尺寸先验和观测可辨识性的第二轮对照见 [度量定位机制协议](studies/3eed_metric_evidence_20261128/PROTOCOL_ZH.md) 和 [实验结果](studies/3eed_metric_evidence_20261128/RESULTS_ZH.md)。

车辆类内尺寸感知实验包含目标裁剪、同类换图和纯描述配对对照，见 [实验协议](studies/3eed_intra_class_geometry_20261128/PROTOCOL_ZH.md) 和 [结果及复跑命令](studies/3eed_intra_class_geometry_20261128/RESULTS_ZH.md)。

实例尺寸校准已接到冻结推理入口。可用 `--variant existing-anchor` 在正式物理姿态上读出类别尺度和实例残差。三阶段替换和单独尺寸读出的配对证据见 [运行说明](studies/3eed_instance_amodal_calibration_20261128/README.md) 和 [实验结果](studies/3eed_instance_amodal_calibration_20261128/RESULTS_ZH.md)。

可观测性校准实验进一步实现了冻结 Qwen 的 Top-3 空间验证、中心与方向联合候选、双向物理 Fitting 和排序校准。新的独立清单入口支持完整联合配置与只校准正式框尺寸。 [运行说明](studies/3eed_observability_calibration_20261128/README.md) · [实验结果](studies/3eed_observability_calibration_20261128/RESULTS_ZH.md)

候选验证实验补齐了等预算对比核验、Correction 错误替换、三组回波保守门控、同样本位姿扰动和独立 KITTI Tracking 车辆复测。 [运行说明](studies/3eed_hypothesis_verification_20261128/README.md) · [实验结果](studies/3eed_hypothesis_verification_20261128/RESULTS_ZH.md)

固定正式几何锚的单帧实验检验了跨域尺寸偏差、Qwen 比例、图像视锥和联合可辨识性。 [实验报告](studies/3eed_image_metric_geometry_20261128/REPORT_ZH.md)
