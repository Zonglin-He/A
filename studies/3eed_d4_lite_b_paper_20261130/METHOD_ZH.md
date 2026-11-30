# Training-Free 3D Visual Grounding via Analytical Cross-Modal Reconstruction

给定 RGB 图像 $I$、指代表达 $T$、实测 LiDAR 点云 $P$ 和相机标定，冻结的 Qwen3-VL-4B 通过两次原有读出提供二维目标框 $b_Q$ 和三维框先验 $B_Q$。方法使用确定性几何推理，额外可训练参数和训练步数均为零。

## 1. Semantic Frustum Binding

将实测点投影至相机，记落入 $b_Q$ 的有效回波为 $P_T$。用 Qwen 三维先验在光轴上的投影跨度设定搜索宽度，从深度有序的候选区间中取支持最多的窗口。沿用 D4 的 0.8 倍宽度及五点准入条件。

```math
R^*=\arg\max_{t}\left|\{p\in P_T:t\le z_C(p)\le t+\Delta\}\right|,
\qquad \Delta=0.8\sum_{j=1}^3\left|(R_Q)_{3j}\right|D_{Q,j}.
```

D4 从该支持构建物理锚定的直立参考框，以同一组支持代理射线的截断首交残差比较 Qwen 与 PCA 两个姿态，再补全选定姿态，得到初始框 $B_{\mathrm{D4}}$。下文固定物理支持、姿态、参考尺寸和竖直参考中心。物理支持不足时沿用 D4 的原生预测回退。

## 2. Analytical Cross-Modal Reconstruction

### 解析位置修正

令 $\widehat b(B)$ 为三维框八角点的投影外接框。对 $\widehat b(B_{\mathrm{D4}})-b_Q$ 按 $b_Q$ 的宽、高归一化，并排除距相应画面边界不超过 2 px 的边，得到 $r$。令 $J$ 为初始补全框固定尺寸、沿其两条水平局部轴平移时的投影残差雅可比。并列极值角点取导数均值。设 $g=J^\top r$，$v=-g/\lVert g\rVert_2$。由局部模型 $r(\alpha)\approx r+\alpha Jv$ 可得

```math
\alpha^*=\arg\min_{0\le\alpha\le a}\lVert r+\alpha Jv\rVert_2^2
=\operatorname{clip}\!\left(-\frac{r^\top Jv}{\lVert Jv\rVert_2^2},0,a\right),
\qquad a=0.20\,\mathrm m.
```

因为 $-r^\top Jv=\lVert g\rVert_2$，等价的非退化局部位移为

```math
\delta^*=-\min\!\left(\frac{\lVert g\rVert_2^2}{\lVert Jg\rVert_2^2},\frac{a}{\lVert g\rVert_2}\right)g.
```

将该位移旋转至 LiDAR 水平坐标，施加于补全前的参考中心，得到 $B^0(\delta^*)$。投影退化、无有效图像边、梯度或分母退化时保留 $B_{\mathrm{D4}}$。解的最优性适用于固定尺寸的局部线性模型。后续会重建物理见证，因此最终框须用实际投影残差验收。

### 观测等价补全与验收

对平移后的参考框一次性重建 $\mathcal W$，包含参考框内受保护的支持点及指定支持代理射线的参考首交点。约束为 $\mathcal W\subseteq B\subseteq B^0(\delta^*)$。固定朝向和锚定符号 $\eta_j\in\{+1,-1,0\}$，分别锚定低界、高界和中心。竖直轴沿用 D4 的底面锚定。若 $[a_j,b_j]$ 是见证在参考框居中局部轴上的最小和最大坐标，记 $h_j=D_j^0/2$。固定低界、高界和中心三种情形分别给出下界 $h_j+b_j$、$h_j-a_j$、$2\max(-a_j,b_j)$。各轴独立，因此欧氏距离平方意义下最接近直立轴对齐尺寸先验的解为

```math
D_j^*=\operatorname{clip}(D_j^Q,D_{j,\min},D_j^0),\qquad
c^*=c_{\mathrm{ref}}(\delta^*)+R_z(\theta)\big[\eta\odot(D^*-D^0)/2\big].
```

**首交保持。** 对从参考框外部出发的指定射线，嵌套性排除更早交点，参考首交见证包含于子框则保证原首交仍存在。参考未命中的射线在子框上仍未命中。实现验收命中掩码和 $10^{-8}$ m 首交容差，退化时返回该次参考框。性质针对同一参考框及其补全框，可见证的点和射线有限。平移前后参考框之间没有首交等价或物理残差非增保证。 [详细推导](../3eed_d4_physical_evidence_20261130/METHOD_ZH.md)

**实际投影验收。** 在同一组图像边上计算最终补全框的归一化平方残差。仅在实际残差下降超过数值容差时输出修正框，否则保留初始框。每条有效查询包括一次初始补全和至多一次追加补全。没有离散步长搜索。
