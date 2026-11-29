# Lean Shared Extent

## Prior-guided physical support

Two frozen Qwen3-VL reads provide the target image window and the geometry prior. Let $D^Q$ be the raw dimensions and $R_Q$ the object-to-camera rotation. A fitted RANSAC plane separates above-ground returns from the road. Deterministic pixel partitions separate Fit, Selection, and Audit observations.

The prior's optical-axis span bounds a sliding depth window:

$$
L_z=\sum_{j=1}^3 |(R_Q)_{3j}|D^Q_j,
\qquad t^*=\operatorname*{arg\,max}_{t}|\{p_i:t\le z_i\le t+L_z\}|.
$$

We remove assigned Fit returns and repeat up to three times. Each window requires eight above-ground Fit returns. Selection and Audit rays are associated by depth with each window.

## Observation-equivalent hypothesis generation

Each region and each of the two Qwen heading hypotheses $\{\theta_Q,\theta_Q+\pi/2\}$ yields one upright, physically anchored reference $B^0$. We retain its existing in-box support returns and Selection first-hit points as witnesses $\mathcal W$. Preserving the witness set in a subset of the reference is sufficient for exact first-hit equivalence on those rays:

$$
\mathcal W\subseteq B\subseteq B^0
\;\Longrightarrow\;
t_{\mathrm{first}}(B,r)=t_{\mathrm{first}}(B^0,r)
\quad\text{for each protected Selection ray }r .
$$

A contracted box cannot introduce an earlier intersection or create a hit on a previously missing ray. It still contains the first-hit witness for each reference hit, so that intersection cannot occur later. This statement is relative to the reference and the protected ray set.

With fixed face anchors or axis centers, the inclusion test gives an extent interval $\mathcal I=[D_{\min},D^0]$ in local coordinates. For signed axis mode $\eta_j$ and fixed anchor $a_j$, each representative extent determines its center:

$$
D\in\{D_{\min},\operatorname{clip}(D^Q,\mathcal I),D^0\},
\qquad c_j=a_j+\tfrac12\eta_jD_j.
$$

All region–heading pairs use this rule. We check first hits numerically for changed boxes and retain the reference if they disagree. A pair without valid Selection hits contributes its reference. A query without physical support contributes the upright Qwen box. Missing 3D readout yields an empty prediction. Deduplication leaves at most 18 candidates. Audit rays are read only for a post-construction check.

## Relational hypothesis selection

One attention layer scores the candidate set from the existing 14 node and 8 pair features. The row features summarize fit-point support, Selection rays, image projection, and agreement with the prior. Pair features encode IoU and relative box geometry. The loss is soft-label cross entropy, equivalent up to a constant to KL minimization.

$$
s=V_\psi(H,E),
\qquad p_i=\operatorname{softmax}_i(y/0.05),
\qquad \mathcal L=-\sum_i p_i\log\operatorname{softmax}_i(s),
\qquad B^*=B_{\arg\max_i s_i}.
$$

Training uses the oriented IoU labels $y_i$ of source-domain candidates. Grounding, hypothesis generation, and scoring share the same inference rules across source settings and platforms. [Experimental report](REPORT_ZH.md)

## Appendix · Geometric routines and features

We keep the nearest positive-depth return per four-pixel image cell. The existing cell hash assigns observations to Fit, Selection and Audit. The ground estimator fits the lowest return in each occupied 1 m horizontal cell. It tests 96 fixed-seed samples, uses 0.20 m as the inlier tolerance and rejects slopes above 25°. We fit on points outside the reserved Selection and Audit cells. The support windows use Fit returns more than 0.20 m above the resulting plane. Window ties use the earliest depth. The ground fit, windows and heading conventions share the calibrated LiDAR and camera transforms.

For a reference, we take the extrema of its region in the heading axes. Where the camera is outside a horizontal support span, the near face is fixed to the corresponding observed edge. Otherwise the observed span midpoint anchors that axis. The bottom uses the lower of the observed minimum and the ground height at the recovered horizontal center. The reference dimensions are the enclosing upright prior. Each projection uses this reference as its upper bound and the raw vertical-aligned dimensions as its prior target. The interval construction retains measured points inside the reference and Selection first-hit locations. We check hit state and optical depth with absolute tolerance $10^{-8}$ m. The same rule applies to every region and heading.

| Feature group | Dims | Contents |
| --- | ---: | --- |
| Point | 4 | In-box and shell fractions, two normalized horizontal spans of nearby support |
| Ray | 3 | Hit fraction, normalized Huber first-hit residual, penetration fraction |
| Image | 3 | Projected IoU, log area ratio, silhouette fill fraction |
| Qwen prior | 4 | Three log extent ratios and axial heading agreement |
| Ordered pair | 8 | Oriented IoU, three normalized center offsets in the reference axes, three log extent ratios, axial heading agreement |

The same union of Fit supports and the same deduplicated union of associated Selection rays define the features of each candidate from a query. The 18-slot mask excludes padding during attention and loss calculation. The single attention layer and prediction head have 160,705 trainable parameters.
