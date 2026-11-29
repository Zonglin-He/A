# ExtentAttention1

给定单帧 RGB、真实 LiDAR 和语言指代，冻结 Qwen3-VL-4B 在原图上做两次独立读出，得到首次二维定位及三维几何先验。方法先用观测生成竞争性的三维框，再用单层几何关系注意力判定候选相对参考框的效用。 [论文主方法登记](../../QWEN_PAPER_METHOD.json) · [方法锁](EXTENT_ATTENTION1_METHOD_LOCK.json)

## 1. Physical Hypothesis Generation

**物理实例。** 对去地面点云建立一张 8 近邻图，使用四个场景内的全局分位数阈值获得嵌套组件。关联实测回波并过滤低支持区域，按下式取前三个候选物理区域。

$$
\mathcal R=\operatorname{Top3}_{R}\frac{h_R^2}{e_R},
$$

其中 $h_R$ 和 $e_R$ 分别计数首次二维窗内与图像全域的关联 Fit 回波。Minimal-D 给出参考预测 $B_0$，同时提供证据不足时的回退。

**朝向与尺寸。** 记 $\mathcal A(R,\theta,D)$ 为给定区域、轴向姿态和尺寸的构框算子。对每个姿态的直立参考框 $B^0_\theta$，从框内实测保护点和射线首交点求最小受保护跨度，给出嵌套轴区间 $\mathcal I_\theta$。在局部轴 $j$ 上保持基准边界或对称中心的对应锚定关系。

$$
D_j \in [D_{j,\min},D_j^0],\qquad
c'_j=c^0_j+\frac{\eta_j}{2}(D_j-D_j^0).
$$

主区域保留 PCA、Qwen 及二者的 $90^\circ$ 备选姿态。四个姿态均考虑 Selection 见证下的先验投影 $\operatorname{Proj}_{\mathcal I_{\theta,\mathrm{sel}}}(D^Q)$。对原始 PCA 和 Qwen 姿态，另用 Selection 与保留的 Audit 射线共同构造区间，添加检查通过的下界框及其参考上界框。第二、第三个物理区域各提供 PCA 和 Qwen 姿态的区域备选。候选按几何去重，含 $B_0$ 最多 13 框。

上述等价性相对于各自的参考框以及参与检查的有限射线。下界端点的 Audit 射线参与了构造，独立审计需要另留射线。区域备选没有共同的首交等价保证。 [候选生成消融](REPORT_ZH.md)

## 2. Geometric Utility Reasoning

以 14 维节点 $h_i$ 描述点云支持、射线、首次图像定位及 Qwen 先验。以 8 维边 $e_{ij}$ 描述三维 IoU、局部归一化中心差、对数尺寸比和轴向朝向关系。一层四头、宽度 128 的关系注意力在候选之间聚合信息。以下给出单头形式，实际层还包括残差连接和逐节点前馈读出。

$$
\alpha_{ij}
=\operatorname{softmax}_{j}\!\left(\frac{q_i^\top k_j}{\sqrt d}+W_b e_{ij}\right),
\qquad z_i=\sum_j\alpha_{ij}(v_j+W_v e_{ij}).
$$

令 $s_i$ 为节点的单一读出，$y_i=\operatorname{IoU}_{3D}(B_i,B_{\mathrm{GT}})$。核验器只用 Waymo 源域训练。在一个查询的有效候选上，以 $\lambda=0.10$、$\tau=0.05$ 计算风险调整后的 KL。

$$
U_i=y_i-\lambda\,\mathbf 1[y_0>0.50,\ y_i\le 0.50],
\qquad
\mathcal L=D_{\mathrm{KL}}\!\left(
  \operatorname{softmax}(U/\tau)\,\|\,\operatorname{softmax}(s)
\right).
$$

推理只比较最高分的非锚候选与参考预测的分差。阈值 $\delta=0.018233656883239746$ 和第 8 轮权重由 Waymo 退化验证封存。

$$
k^*=\arg\max_{i\ge1}s_i,\qquad
B^*=\begin{cases}
B_{k^*}, & s_{k^*}-s_0>\delta,\\
B_0, & \text{否则}.
\end{cases}
$$

仅有参考框时直接输出 $B_0$。ExtentAnchor8 用锚点边和候选集合汇聚作为轻量对照。三层 S5-pass 用于比较完整关系核验架构。

## 已验证结果

每格为 mIoU / Acc@50。开发包含 576 条 3EED 与 89 条 KITTI，Mono3DRefer 包含 35 段录制。

| 方法 | 参数量 | 开发 665 条 | Mono3DRefer 148 条 |
| --- | ---: | ---: | ---: |
| S5-pass | 428,041 | 38.10% / 40.15% | 39.22% / 42.57% |
| **ExtentAttention1** | **160,705** | **37.56% / 39.40%** | **39.66% / 43.92%** |
| ExtentAnchor8 | 53,297 | 37.02% / 38.20% | 39.60% / 43.24% |

Quad 的 Acc@50 从 14.06% 降至 11.46%。两个面板均有历史曝光，独立泛化仍待验证。 [原始配对结果](extent_followup.json) · [入口验收](EXTENT_PROMOTION_VERIFICATION.json)
