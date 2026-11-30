# D4 · Training-Free Cross-Platform 3D Visual Grounding

输入是单帧 RGB 图像、参照描述、同期 LiDAR 点云和相机标定。D4 使用冻结的 Qwen3-VL-4B-Instruct，新增可训练参数与训练步数均为零。

## 视觉先验

二维指代和三维几何分别用原有提示读出，记为 $(b_Q,B_Q)=\mathcal Q_\phi(I,T)$。三维读出提供尺寸和朝向先验，也提供几何证据不足时的回退框。

## Physical Object Selection

将 LiDAR 回波投影到原图，保留落在二维目标窗内的有效回波：

$$
P_T=\{p_i:\pi_C(p_i)\in b_Q\}.
$$

用 $B_Q$ 在相机光轴上的跨度 $L_z$ 确定窗口宽度 $\Delta=0.8L_z$。在含至少 5 个真实回波的窗口中取回波最多的一组，同分时取更近的窗口：

$$
R^*=\operatorname*{arg\,max}_{R_t:\,|R_t|\geq 5}|R_t|,
\qquad R_t=\{p_i\in P_T:t\leq z_i^C\leq t+\Delta\}.
$$

窗口内保留原始回波。有效窗口缺失时回退至 Qwen 三维框。缺失可用三维读出时返回空预测。

## Observation-Constrained Amodal Fitting

分别用 Qwen 与选中支持点的 PCA 朝向恢复参考框 $B_\theta^0$。水平中心由可见侧和直立化先验尺寸确定，竖直底面由选中支持点的最小高度确定。保护集合 $\mathcal W_\theta$ 由参考框内的支持点和指定射线在参考框上的有效首交点组成。对固定锚下的候选族要求：

$$
\mathcal W_\theta\subseteq B_\theta\subseteq B_\theta^0.
$$

逐轴投影尺寸先验，并相对固定锚更新中心：

$$
D_\theta^*=\operatorname{clip}
\bigl(D^Q,D_{\min,\theta},D^0_\theta\bigr).
$$

尺寸区间不可用，或复算发现指定射线的命中状态或首交深度超出数值容差时，采用该朝向的参考框。该约束适用于指定射线和对应参考框。

对两种朝向使用同一组选中回波比较截断首交误差。缺失命中的误差设为 1，同分优先 Qwen 朝向：

$$
B^*=\operatorname*{arg\,min}_{B_\theta}E_{\mathrm{ray}}(B_\theta).
$$

D4 每条查询最多生成两个姿态框。在线入口产生两项目标读出，几何阶段依赖标定、回波和解析计算。

[正式登记](../../QWEN_D4_METHOD.json) · [几何入口](../3eed_tf2_soft_ground_20261130/standalone_d4.py) · [论文实验](REPORT_ZH.md)
