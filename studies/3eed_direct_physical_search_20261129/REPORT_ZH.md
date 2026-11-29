# Direct Physical Box Search · 3EED 结构对照

用现有 RANSAC 地面和冻结 Qwen 的二维窗口、尺寸及朝向直接构造接地三维框。在原始 LiDAR 水平坐标中搜索中心，用投影 IoU 与真实射线首交一致性的乘积选框。每个框只需地面高度、尺寸、位置和朝向。整项实验未训练模型，未新增 Qwen 调用，预测封存后才读取验证标签。

评估使用历史已曝光的 9,694 条公开 3EED Val 查询。Vehicle 3,782，Drone 2,984，Quadruped 2,928。Vehicle 官方清单有 4 段 Val 未随公开包提供。Shared Extent 使用原封存 Union 核验器结果和原候选 Oracle，已逐条核对查询标识与视角。

## 官方 3EED 结果

最终和 Oracle 使用同一分母。Oracle 从直接搜索的全部有效投影候选中取最高真值 IoU，仅用于离线评估。两种方法的候选预算不同。表内指标单位为 %，最后一列为百分点。

| 平台 | 方法 | Acc@25 | Acc@50 | 最终 mIoU | Oracle mIoU | Oracle − 最终 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vehicle | Shared Extent | 87.36 | 49.52 | 49.52 | 53.76 | 4.24 |
| Vehicle | Direct Search | 82.87 | 32.34 | 42.07 | 53.07 | 11.00 |
| Drone | Shared Extent | 46.28 | 20.68 | 24.85 | 29.78 | 4.93 |
| Drone | Direct Search | 48.26 | 10.69 | 22.37 | 42.58 | 20.21 |
| Quadruped | Shared Extent | 55.64 | 26.64 | 30.01 | 35.08 | 5.06 |
| Quadruped | Direct Search | 45.94 | 15.10 | 24.55 | 45.26 | 20.71 |
| 合并 | Shared Extent | 65.13 | 33.73 | 36.04 | 40.74 | 4.70 |
| 合并 | Direct Search | 61.06 | 20.47 | 30.72 | 47.48 | 16.77 |

与 Shared Extent 相比，Direct 的合并最终 mIoU 变化为 -5.32 个百分点，候选 Oracle 变化为 +6.75 个百分点。

Drone 和 Quad 的候选 Oracle 分别比 Shared Extent 高 12.80 和 10.19 个百分点，Vehicle 低 0.69 个百分点。Direct 在三个平台选出框的最终 mIoU 都低于对照，合并 Oracle 与最终预测之间相差 16.77 个百分点。

每条查询平均生成 1,672 个候选，Shared Extent 约有 10 个。当前结果表明较密的直接网格可以覆盖质量更高的几何解释，简单乘积分数还难以从中选出好框。Oracle 差距包含预算差异。

## 有向 3D IoU 补充

| 平台 | 方法 | Acc@25 | Acc@50 | 最终 mIoU | Oracle mIoU | Oracle − 最终 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vehicle | Shared Extent | 87.20 | 68.16 | 55.17 | 57.52 | 2.35 |
| Vehicle | Direct Search | 78.64 | 49.34 | 44.23 | 58.49 | 14.26 |
| Drone | Shared Extent | 44.00 | 32.84 | 28.96 | 34.16 | 5.20 |
| Drone | Direct Search | 43.57 | 21.82 | 24.36 | 52.36 | 28.00 |
| Quadruped | Shared Extent | 52.56 | 29.10 | 31.02 | 36.03 | 5.01 |
| Quadruped | Direct Search | 39.69 | 19.54 | 24.78 | 49.93 | 25.15 |
| 合并 | Shared Extent | 63.44 | 45.49 | 39.81 | 43.84 | 4.03 |
| 合并 | Direct Search | 56.08 | 31.87 | 32.24 | 54.02 | 21.78 |

## 搜索覆盖与成本

| 平台 | 执行网格搜索 | 候选均值 | 候选最多 | 网格超出 512 中心上限 | 最佳框物理分为零 | 无地面 | 无回波 | 缺三维输出 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vehicle | 3,603 | 1767.3 | 2,048 | 3,302 | 0 | 0 | 0 | 176 |
| Drone | 2,955 | 1524.5 | 2,044 | 1,235 | 0 | 0 | 5 | 21 |
| Quadruped | 2,898 | 1698.0 | 2,048 | 1,969 | 0 | 6 | 0 | 12 |

计时使用三个平台各 40 条固定查询，单进程 CPU 交替执行比较。单位为毫秒。Direct 包含投影和物理搜索评分，Shared Extent 包含其完整几何候选构造。两者均排除 Qwen 和 Verifier。

| 平台 | Shared Extent 几何 P50 / P90 | Direct 几何 P50 / P90 | Direct 候选投影与射线评分 P50 |
| --- | ---: | ---: | ---: |
| Vehicle | 44.44 / 65.20 | 19.44 / 20.63 | 5.88 |
| Drone | 17.69 / 20.03 | 16.12 / 17.08 | 5.58 |
| Quadruped | 22.79 / 32.78 | 16.30 / 16.94 | 5.54 |

## 固定实现

底面放在水平中心对应的地面高度。姿态用 Qwen 直立化的 yaw 和加 90° 的 yaw。尺寸采用 Qwen 原始轴长和直立外包轴长。用 Qwen 窗口内 4 像素栅格最近回波生成水平网格，最多保留 512 个被回波覆盖最多的中心。网格步长取较短水平先验的四分之一，再限制在 0.15–0.50 m。

物理评分最多使用 128 条确定性采样射线，误差尺度固定为 0.30 m，未命中记零。得分相同优先二维投影分数。若缺可用二维窗、地面、回波或有效投影候选，回退到 Qwen 直立框。缺三维读出计零。方法未采用实例聚类、PCA、观测等价投影或核验网络。

网格和物理评分共享 Qwen 窗内的回波。该评分是搜索目标，结果没有独立射线等价审计。Oracle 只衡量这套接地约束、Qwen 姿态与尺寸先验、有限网格和固定预算实际生成的候选。

预检覆盖三平台 36 条未读标签的输入，逐个核对接地公式和冻结二维投影算子。向量化首交与原逐框首交一致。评分的保守快速排除在 24 组合成候选上与原评价脚本核对。

## 复现

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=studies/3eed_direct_physical_search_20261129
../.venv/bin/python -u $study/study.py predict --workers 14
../.venv/bin/python -u $study/study.py score --workers 16
../.venv/bin/python -u $study/study.py timing
../.venv/bin/python -u $study/export.py
```

[实验协议](PROTOCOL.json) · [冻结论文基线](../3eed_shared_extent_table2_20261129/REPORT_ZH.md) · [候选 Oracle 来源](../3eed_ground_voxel_20261129/REPORT_ZH.md) · [聚合结果](results.json) · [计时](timing.json) · [封存回执](release-seal.json)
