# 相关工作与原创性边界

核查日期 2026-11-30。检索覆盖开放场景免训练三维指代、稀疏 LiDAR 几何拟合、遮挡下完整几何恢复和依据可见性讨论可辨识性。表中使用原论文、正式论文页面或作者的原始项目页面。

| 工作与核对位置 | 已有机制及重叠 | 本文可检验的区别 |
|---|---|---|
| **VLM-Grounder**，CoRL 2024，PMLR 2025，方法中的 grounding and feedback 与 multi-view ensemble projection | 用 VLM 选图和核验目标，再从多个视图的 2D 定位投影恢复三维框。覆盖零样本指代以及二维到三维投影。 | 本文用同步单帧实测 LiDAR 和同一冻结 VLM 的几何先验，对有限参考框分别定义保首交的解析补全。 [原论文](https://proceedings.mlr.press/v270/xu25c.html) |
| **Z3D**，ACL 2026，Figure 1 和 §2 | 用 MaskClustering 生成候选实例，SAM3-Agent 提供图像掩膜。通过多视图回投掩膜选框，缺少位姿和深度时可估计。覆盖训练免费指代中的候选生成和选择。 | 本文的候选空间由固定姿态参考框的局部平移和先验投影定义，推理使用一个 VLM 和实测点云。 [原论文](https://aclanthology.org/2026.acl-short.13/) |
| **FGR**，ICRA 2021，框估计和粗分割 | 在二维视锥内从稀疏点云做区域生长和分割，根据几何可见部分估计车辆框。生成伪标签后训练 3D 检测器。二维窗口与 LiDAR 的结合已有明确先例。 | 保留原支持，使用查询相关的冻结 VLM 尺寸处理同一参考框内的歧义，明确首交等价族与可验证前提。 [原论文](https://arxiv.org/abs/2105.07647) |
| **Deep3DBox**，CVPR 2017，§3 几何约束 | 从单图回归尺寸与方向，使用 2D 框边界约束求解三维平移。几何先验与位置分开处理已有先例。 | 本文的平移假设由 LiDAR 支持初始化，完整尺寸在带首交见证的可行区间内求解。 [原论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Mousavian_3D_Bounding_Box_CVPR_2017_paper.html) |
| **OpenBox**，NeurIPS 2025，§3.1–3.2 | 将图像实例与点云对齐，按刚性和运动状态选拟合策略，使用类尺寸统计。物理辅助的无自训练构框有较大重叠。 | 本文针对一条单帧指代查询，由冻结 VLM 提供实例尺寸，使用每个参考框相对的首交约束。 [原论文](https://papers.neurips.cc/paper_files/paper/2025/file/3206d39c0680c8e953ff136ed7f84e0f-Paper-Conference.pdf) |
| **AmodalBox**，CoRL 2026，§2.3、§3.2 和式 12 | 与研究动机最接近。用生成式完整 3D 资产作为形状先验，经图像对应复原 LiDAR 度量对应，联合估计尺度、yaw 与平移，并利用时序信息。 | 本文的先验是冻结指代 VLM 的单个盒，约束保留指定代理射线，在固定参考姿态和锚定下解析补全，不依赖资产生成或时序。 [原论文](https://arxiv.org/html/2611.10821v1) |
| **What You See Is What You Get**，CVPR 2020，射线可见性编码 | 用原始 LiDAR 回波射线区分可见、占据与未观测空间，训练三维检测模型。射线几何与可见性编码早有先例。 | 本文的射线由相机原点和标定 LiDAR 回波构成。它们作为参考框等价见证，保证所指定的首交状态。 [原论文](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hu_What_You_See_is_What_You_Get_Exploiting_Visibility_for_CVPR_2020_paper.pdf) |
| **LaRI**，ICML 2026，分层交点表示 | 用全监督训练估计相机射线逐层与场景表面相交的位置，明确讨论首层深度对遮挡几何的信息缺口。 | 本文保留实测代理射线的参考首交，在有限框族内用给定尺寸先验补全，不预测不可见点或附加交点。 [原论文](https://proceedings.mlr.press/v306/li26jg.html) |
| **Shape by Space Carving**，Kutulakos 和 Seitz，约束满足与 photo hull | 已有经典可辨识性框架，将重建看成观测一致形状集合，在多视图光度约束下求形状。 | 本文证明限定于固定朝向、固定轴锚和指定有限首交的嵌套盒族，并给出该族内的闭式欧氏先验投影。 [作者原稿](https://www2.cs.sfu.ca/CourseCentral/821/li/material/source/Kutulakos-space-carving-99.pdf) |

3EED 提供跨车载、无人机和四足平台的户外指代协议。新的 Talk2Sensors 工作也涉及相机、LiDAR 和雷达的驾驶指代，原文报告的是其传感器匹配模型和另一基准，适合作为任务背景。 [3EED 原文](https://openreview.net/pdf?id=okvCWvaGU7) · [Talk2Sensors 预印本](https://arxiv.org/abs/2608.04568)

本轮可报告的贡献范围是**在单帧语言指代中，将每个位置假设的补全空间写成可验证的首交等价子族，再将给定盒尺寸先验解析投影进去**。框平移候选、射线求交、二维重投影和逐轴裁剪各有成熟先例。两模块重构提升了方法与证明的对应关系。当前检索支持这一具体差异，无法据此宣布首次提出射线等价、免训练三维指代或完整几何先验对齐。

已重评的外部行只运行 OVMono3D 的几何部分及 VLM-Grounder 的单帧投影部分，两者使用相同 Qwen 二维框和额外 SAM ViT-B。它们衡量可复现的输入适配条件下的差异。原始多视图流程和单目检测协议应分别引用。 [OVMono3D 作者项目](https://uva-computer-vision-lab.github.io/ovmono3d/) · [既有适配协议](../3eed_d4_external_baselines_20261130/PROTOCOL_ZH.md)
