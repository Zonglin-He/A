# D4 的外部免训练方法对照协议

此次比较使用 3EED single-object Val 中经既有清单审计可用的 9,694 条查询。Vehicle 3,782 条，Drone 2,984 条，Quadruped 2,928 条。同一图像中的不同指代表达保留各自的查询 ID。评估使用原始 3EED 真值与发布的官方 IoU 评价器，分别报告严格大于 0.25、0.50 的命中率和平均 IoU。预测为空时记 0。另存有向 3D IoU 作为补充。

D4 的冻结点为 `d68a5195235df4ea47116e6694802e0dca4317c2`。两条本地对照使用同一批事先封存的原生 Qwen3-VL-4B 和 D4 预测。评分程序会检查预测载荷、3EED 查询清单、D4 登记和官方标签的摘要，并核对重评结果。公开数据未覆盖的 Vehicle 录制仍在现有清单之外。当前 Val 已在开发阶段使用。

## 外部适配

3EED 单帧给出 RGB、语言、标定与稀疏 LiDAR。为保留相同语义前端，两个适配共用已封存的首次 Qwen 2D 输出。SAM ViT-B 从公开权重加载并完全冻结，按图像复用编码，同帧每条语言查询使用自己的提示。校准后的每个有效回波按投影像素查 SAM 掩码。保留原相机坐标和原始 LiDAR 坐标之间的标定，将盒子统一写回原始 LiDAR 传感器坐标。

| 对照 | 直接使用的输入与构框 | 与已发表设置的区别 |
|---|---|---|
| Frozen Qwen3-VL-4B | 单帧 RGB、语言。标定用于将预测转到评估坐标系 | 原生三维回答 |
| D4 | 单帧 RGB、语言、标定、LiDAR。Qwen 2D 和 3D 两次读出 | 冻结论文方法 |
| OVMono3D-GEO · Qwen + LiDAR | 首次 Qwen 二维框、RGB、SAM ViT-B、标定、LiDAR。沿用作者的第三个 SAM mask、相机水平面 PCA、DBSCAN 与外接框 | 原工作是开放词汇检测。这里以 Qwen 表达级定位替换类别级 Grounding DINO，并用真实稀疏回波替换稠密估计深度。公开 GEO 脚本默认 SAM ViT-H 和 Depth Pro，论文图示以 UniDepthv2 为例 |
| VLM-Grounder 投影 · Qwen + LiDAR | 首次 Qwen 二维框、RGB、SAM ViT-B、标定、LiDAR。用作者的最高 SAM 置信掩码、7 像素腐蚀半径、最大组件、5-NN 统计滤波和 AABB | 单帧投影适配。Qwen 取代 GPT-4o 视图及目标选择。移除跨帧匹配，使用标定投影的单帧实测回波。作者运行脚本使用 SAM ViT-H |

两条适配均使用固定协议，无 3EED 参数更新、阈值搜索、GT 框、GT 类名或目标域选择。外部适配无法构框时返回空预测。其点云尺寸拟合没有 D4 的尺寸先验或 D4 回退。适配与原作者的整套系统使用不同输入条件，因此结果只衡量这里记录的单帧迁移设置。

## 论文与发布资产

| 方法 | 发布条件 | 本次状态和具体原因 |
|---|---|---|
| [OVMono3D-GEO, 3DV 2026](https://uva-computer-vision-lab.github.io/ovmono3d/) | 单帧 RGB，预训练 2D 检测与 SAM、稠密单目深度 | 作者的核验对象是类别级检测。本次运行表达级、实测 LiDAR 适配。[固定源码](https://github.com/UVA-Computer-Vision-Lab/ovmono3d/blob/25b65771797902d8d64034600078a7b56b8aed89/tools/ovmono3d_geo.py) |
| [VLM-Grounder, CoRL](https://proceedings.mlr.press/v270/xu25c.html) | ScanNet 的多视图 posed RGB-D 与跨帧匹配，作者配置 GPT-4o、2D 检测、SAM | 单帧清单缺少兼容的多视图资产。本次运行作者投影部分的单帧适配。[固定源码](https://github.com/InternRobotics/VLM-Grounder/blob/b8d7d42eda7c512a27a612caba1a67e1b8a93df3/vlm_grounder/grounder/visual_grouder.py) |
| [SeeGround, CVPR 2025](https://seeground.github.io/) | 彩色对齐场景点云、对象查找表，原发布配置 Qwen2-VL-72B 与 ScanNet Mask3D | 公开 3EED 无匹配的查找表和作者目标平台预测。原配置未跑。[固定发布](https://github.com/iris0329/SeeGround/tree/928d827b18345454c6083cf49c9a7348cc04f6c1) |
| [Z3D, ACL 2026](https://aclanthology.org/2026.acl-short.13/) | 多视图 RGB，可选位姿或深度，MaskClustering 场景候选与 SAM3-Agent | 缺少原版多视图场景资产及可直接复用的候选；发布的 SAM3 权重需获得访问。原配置未跑。[固定发布](https://github.com/col14m/z3d/tree/25c727caabd8a1b76df36b9c28a3f6c29b4599cf) |
| [LaSP, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.191/) | 三维候选实例和由语言模型生成的关系程序，发布实验取 ScanNet 对象候选 | 已发布候选与 3EED 不对应。原配置未跑。[固定发布](https://github.com/Sage-PhysicalAI/LaSP/tree/590a1d45c6a5a6b4d5396ad4fe3775da76ad8474) |
| [SPAZER, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/f1ea808562a3cd5a2a0ea94f3dee675a-Paper-Conference.pdf) | 场景候选、对齐场景网格和多视图投影 | 公开 3EED 查询缺少对应的场景候选与作者视图资产。原配置未跑。[固定发布](https://github.com/JZ-9962/SPAZER/tree/3c86c73b8b9ffd7eabd183cc62fcaf08263924e9) |
| [TAB, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.649/) | 原始 RGB-D 视频流，追踪和跨视图几何传播，无需预制场景点云 | 本轮单帧输入无法执行其跨帧追踪及视图扩展。原配置未跑。[作者代码](https://github.com/WHB139426/TAB-Agent) |
| [OpenGround, ECCV 2026](https://doi.org/10.1007/978-3-032-37013-6_25) | 实例查找表和多个对齐的渲染/采集视角，并在线分割和回投 | 需要先构建 3EED 对应的场景表和视角资产。原配置未跑。[作者代码](https://github.com/why-102/openground) |
| [Qwen-3D, ECCV 2026](https://qwen-3d.github.io/) | 学习式 3D grounding。其 3EED 实验用 MapAnything 估计稠密度量深度，以 SAM 和深度投影构造新的 GT | 论文数字来自不同评分对象，且模型有三维任务特定训练。本次无同查询重评分。[原论文 §8.3](https://arxiv.org/html/2608.02980v1#S8.SS3) |
| [Just Add Geometry](https://arxiv.org/abs/2507.13363) | RGB、语言、标定、LiDAR 或伪深度，Grounding DINO、SAM 和几何拟合 | 输入接近，作者登记为 arXiv 预印本。本次主表不纳入。[作者发表列表](https://atharv0goel.github.io/) |

3EED 原论文监督方法不纳入本轮免训练主表。[官方论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e45be391e19850e39621a8579bb29ada-Abstract-Datasets_and_Benchmarks_Track.html)

## 复现

先按上一轮 D4 实验准备审计的 3EED 清单、离线标签、Qwen 缓存和封存预测。使用相同的 CUDA Python 环境，安装 scikit-learn 与 Open3D。SAM 源码检出 `dca509fe793f601edb92606367a655c15ac00fdf`，使用 [Meta 权重](https://github.com/facebookresearch/segment-anything#model-checkpoints) `sam_vit_b_01ec64.pth`。

```bash
study=studies/3eed_d4_external_baselines_20261130
run=../runs/3eed-d4-external-baselines-20261130
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$study/single_view.py" \
  --sam-dir /path/to/segment-anything --sam-checkpoint /path/to/sam_vit_b_01ec64.pth
python "$study/rescore.py" \
  --peer ovmono3d_geo_lidar "$run/ovmono3d_geo_lidar" \
  --peer vlm_grounder_projection_lidar "$run/vlm_grounder_projection_lidar"
```

预测阶段读取冻结清单和 Qwen 缓存，阻止读取原有的离线标签路径。全部方法的预测封存后，独立评分程序才打开官方标签。各平台按 recording 做 10,000 次有放回重采样，计算同查询差值的 95% 区间。
