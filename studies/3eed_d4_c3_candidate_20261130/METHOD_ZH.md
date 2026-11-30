# C3 的跨模态几何恢复

给定 RGB 图像 $I$、指代表达 $T$、实测 LiDAR 点云 $P$ 和标定，冻结的 Qwen3-VL-4B 分别读出目标二维框 $b_Q$ 及完整三维先验 $B_Q$。语义读出限定哪部分观测与语言指代有关，LiDAR 回波提供度量锚定，图像边界提供局部修正方向，三维先验为不可见尺寸提供补全目标。

## 1. Semantic Frustum Binding

先以标定投影 $pi_C$ 将回波限制在 Qwen 的二维窗口内，得到 $P_T=\{p\in P\mid\pi_C(p)\in b_Q\}$。按相机光轴深度排序，在 Qwen 原生尺寸和朝向给出的固定窗口宽度内，选取支持回波最多的窗口。

```math
R^*=\mathop{\arg\max}_{R_t\subseteq P_T}|R_t|.
```

沿用 D4 的窗口宽度、至少五点的支持条件和回退。使用该支持点的水平观测范围和 Qwen 的直立外包尺寸恢复物理参考框。参考朝向在 Qwen 先验和支持点 PCA 朝向之间，按原 D4 的归一化截断首交残差确定。给定这个参考框，原解析补全产生 D4 框 $B_{\mathrm{D4}}$。后续的所有位置均共享该支持、参考姿态、参考尺寸及竖直参考中心。

## 2. Cross-Modal Geometric Reconstruction

### 局部参考位置

将 $B_{\mathrm{D4}}$ 的八个角点投影回图像并取外接矩形，计算与 $b_Q$ 的有符号边界残差。用 $b_Q$ 的宽、高归一化对应两类边，并排除距对应画面边界不超过 2 像素的边。令 $s$ 为沿参考框两条水平局部轴的平移。以零位移处的固定尺寸投影求雅可比，得到局部方向

```math
r_I=W(\widehat b(B_{\mathrm{D4}})-b_Q),\qquad
J_I=\frac{\partial r_I}{\partial s},\qquad d_I=-J_I^\top r_I .
```

计算 $J_I$ 时使用产生投影边界的活动角点。有并列极值时取活动导数的平均。方向定义在已补全的初始框上。水平参考中心 $c_{\rm ref,xy}$ 则来自补全前 D4 参考框。令 $A_\theta$ 为局部水平方向到 LiDAR 度量坐标的旋转，候选沿同一方向平移参考中心

```math
c_{\rm ref,xy}(\alpha)=c_{\rm ref,xy}(0)+\alpha A_\theta\frac{d_I}{\lVert d_I\rVert_2},
\qquad
\alpha\in\{0,0.05,0.10,0.15,0.20\}\;\mathrm m .
```

可微且 $d_I\ne0$ 时，沿 $d_I$ 平移固定尺寸的初始补全框，是其平方图像残差的一阶下降方向。实际试算会重建见证和补全尺寸，因此直接评价每个补全结果。缺可用方向时输出 D4。

### 观测等价补全与选择

以每个已平移参考框 $B^0(\alpha)$ 为基准，分别建立见证集合 $\mathcal W(\alpha)$。它包含**位于该参考框内**的实测支持点，以及原 D4 支持代理射线对该参考框产生的首交点。固定参考朝向和锚定模式，子框保持

```math
\mathcal W(\alpha)\subseteq B(\alpha)\subseteq B^0(\alpha).
```

对固定轴 $j$，令 $h_j=D_j^0/2$，$a_j,b_j$ 为见证在参考局部坐标的最小、最大投影。锚定模式 $\eta_j\in\{+1,-1,0\}$ 分别对应固定低界、高界或中心，竖直轴沿用 D4 的底面锚定。见证包含给出最小允许边长

```math
D_{j,\min}(\alpha)=
\begin{cases}
h_j+b_j,&\eta_j=+1,\\
h_j-a_j,&\eta_j=-1,\\
2\max(-a_j,b_j),&\eta_j=0 .
\end{cases}
```

逐轴将按直立轴对齐的 Qwen 原生边长 $D^Q$ 投影到相应区间，并由同一个锚定算子更新中心。对每个参考框得到一个补全框 $\widehat B(\alpha)$。

```math
D_j^*(\alpha)=\operatorname{clip}(D_j^Q,D_{j,\min}(\alpha),D_j^0),\qquad
c^*(\alpha)=c_{\rm ref}(\alpha)+R_z(\theta)\bigl[\eta\odot(D^*(\alpha)-D^0)/2\bigr].
```

参考框之外出发的指定射线若命中，嵌套性使子框无法产生更早的交点，首交见证仍在子框内，因此首交深度保持。若射线未命中，嵌套性保持未命中。实现要求命中掩码完全一致，深度差不超过 $10^{-8}$ m，退化时沿用对应参考框。保证只比较同一个 $\alpha$ 下的参考框与补全框。 [观测等价推导](../3eed_d4_physical_evidence_20261130/METHOD_ZH.md)

最终评价相同图像边上的归一化平方残差，并选出能量最小的补全框。零位移对应原 D4，图像能量相同时保留较短步长。

```math
\alpha^*=\mathop{\arg\min}_{\alpha} E_I(\widehat B(\alpha)),\qquad
B^*=\widehat B(\alpha^*).
```

这把局部位置校正和尺寸补全放进同一个几何重建过程。图像可用时，输出的选边残差不会高于零位移。不同 $\alpha$ 的参考框可产生不同首交，因此 C3 没有相对 D4 的逐查询物理残差非增保证。C4 在相同已补全试算中额外施加该门槛，用于检验图像方向和物理非增约束的不同作用。 [全量开发消融](../3eed_d4_local_alignment_20261130/REPORT_ZH.md)
