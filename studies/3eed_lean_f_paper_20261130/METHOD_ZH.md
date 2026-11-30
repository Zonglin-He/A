# Lean Shared Extent

给定一帧 RGB、配准 LiDAR 和语言描述，冻结的 Qwen3-VL-4B 用两次固定提示分别读出二维窗口与三维先验。LiDAR 提供实际几何证据。单层关系核验器比较共享同一构框规则的候选框，输出得分最高的一个框。核验器有 160,705 个可训练参数，仅用源域监督训练。

## 物理支持绑定

在 Fit 分区上，用局部密度标定的三维邻接边生成层次连通区域，用窗口内与全图的关联回波数 $h_R,e_R$ 对区域排序。若无有效的层次区域，从二维窗口的前景 Fit 回波中按尺寸先验引导的深度窗提取支持。两种提取均至多输出三个区域。每个区域支持独立的 PCA 轴，和 Qwen 姿态共同提供朝向假设。

$$
\mathcal R=\begin{cases}
\operatorname{Top3}_{R\in\mathcal T_{\mathrm{valid}}}h_R^2/e_R,&\mathcal T_{\mathrm{valid}}\ne\varnothing,\\
\mathcal R_{\mathrm{depth}},&\text{otherwise},
\end{cases}
\qquad \Theta_R=\{\theta_Q,\theta_{\mathrm{PCA}}(R)\}.
$$

两个绑定器都没有有效区域时，保留冻结 Qwen 的直立化框。缺失 3D 读出返回空预测。

## 观测等价候选

每个区域与朝向使用相同的地面与可见面锚定规则构造参考框 $B^0$。用框内 Fit 支持点及 Selection 射线在参考框上的首交点组成保护集 $\mathcal W$。在固定轴锚的参考框子族内，使用尺寸下界、先验投影和参考上界生成最多三个候选。

$$
\mathcal W\subseteq B\subseteq B^0,\quad
D\in\{D_{\min},\operatorname{clip}(D^Q,D_{\min},D^0),D^0\},\quad
c_j=c_j^0+\tfrac{\eta_j^0}{2}(D_j-D_j^0).
$$

对每条被指定的射线，若它命中参考框且首交点仍在子框内，它在子框上的首交距离相同。没有命中参考框的指定射线也没有命中其子框。实现用数值检查确认 Selection 首交，失败候选回滚。Audit 单独保留，给出经验审计而非全部射线上的等价保证。有效区间缺失时保留参考框。候选去重后最多 18 个。

## 关系假设选择

节点的 14 个特征描述点云、射线、二维投影和尺寸先验，边的 8 个特征描述候选间几何关系。一次关系 Attention 输出分数 $s_i$。源域候选真实 IoU $y_i$ 转为温度 $\tau=0.025$ 的软标签 $p_i$，用一套交叉熵训练核验器。最终决策对候选分数执行一次 `argmax`。

$$
s=V_\psi(H,E),\qquad p_i=\operatorname{softmax}(y/\tau)_i,\qquad
\mathcal L=-\sum_i p_i\log\operatorname{softmax}(s)_i,\qquad
B^*=B_{\arg\max_i s_i}.
$$

[正式登记](../../QWEN_FINAL_METHOD.json) · [封存 F 与 D 对照](../3eed_lean_depth_fallback_20261130/REPORT_ZH.md) · [复现命令](README.md)
