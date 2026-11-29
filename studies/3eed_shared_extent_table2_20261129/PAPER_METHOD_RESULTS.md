# Shared Extent for Cross-Platform 3D Visual Grounding

## Method

Given an image, a calibrated LiDAR scan and a referring expression, we generate a small set of physical box hypotheses and rank them jointly. Two independent reads of frozen Qwen3-VL-4B-Instruct provide the 2D grounding window and the 3D prior. The 3D prior supplies the dimensions and a heading hypothesis. The verifier is the only trained component.

### Physical hypothesis generation

We bind the 2D window to the scan by scoring regions in a hierarchy built on the foreground 8-nearest-neighbor graph. The cost of an edge is $w_{ij}=\max(\|p_i-p_j\|_2,\sigma_i,\sigma_j)$, with $\sigma_i$ the fourth-neighbor distance. A minimum spanning forest preserves the connected components across edge thresholds. We merge equal-cost edges before scoring each new component. The score balances the number of fit returns inside the 2D window, $h_R$, against the total associated fit returns, $e_R$.

$$
\mathcal R=\operatorname{Top3}_{R\in\mathcal T_{\mathrm{valid}}}\frac{h_R^2}{e_R}.
$$

A region, heading and extent define a box through $\mathcal A(R,\theta,D)$. In the local axes of a reference box, the anchor $a_j$ and mode $\eta_j\in\{-1,0,1\}$ fix a face or the axis center. Changing the extent to $D_j$ places its center at

$$
c_j=a_j+\frac{\eta_jD_j}{2}.
$$

For each natural heading of the primary region, PCA or Qwen, we build one interval $\mathcal I_\theta=[D_{\min},D^0]$ from the reference box, contained support returns and first intersections on the Selection rays. Its representative extents are the lower endpoint, the Qwen prior projected into the interval, and the reference extent.

$$
D\in\left\{D_{\min},\operatorname{clip}(D^Q,\mathcal I_\theta),D^0\right\}.
$$

The two heading hypotheses rotated by $90^\circ$ contribute their prior projections. The second and third physical regions contribute anchored heading alternatives, and the low-evidence path can contribute a base candidate. We deduplicate geometric hypotheses and retain at most 13. We verify first-hit consistency on the Selection rays for each changed projection. The evidence paths retain motor-vehicle admission to the isolated fitting route, region-based recovery when that route is unavailable, and depth or prior recovery when region evidence is insufficient.

### Relational hypothesis reasoning

We represent each candidate by 14 features describing its point support, ray consistency, image projection and agreement with the Qwen prior. The eight features of each ordered pair encode oriented IoU, normalized relative center, log extent ratios and axial heading agreement. A single multihead relation attention block adds the pair features to the attention logits and the values. Suppressing the head index, the update is

$$
\alpha_{ij}=\operatorname{softmax}_{j}\left(\frac{q_i^\top k_j}{\sqrt{d_h}}+W_b e_{ij}\right),\qquad
z_i=\sum_j\alpha_{ij}(v_j+W_v e_{ij}).
$$

A scalar head produces $s_i$. We train the 160,705-parameter verifier with cross entropy against an IoU-derived distribution over valid candidates. The training IoU uses oriented candidate and ground-truth geometry.

$$
p_i=\operatorname{softmax}_i\!\left(\operatorname{IoU}_{3D}(B_i,B_{\mathrm{GT}})/0.05\right),\qquad
\mathcal L=-\sum_i p_i\log \operatorname{softmax}_i(s).
$$

At inference we select the valid candidate with the highest score, $B^*=B_{\arg\max_i s_i}$.

## Experiments

We follow the single-object protocol in 3EED Table 2. We train four verifiers on Vehicle-only, Drone-only, Quadruped-only and Union. Each uses 1,536 optimizer steps with batch size 96. Union samples 32 views per platform per step. Checkpoint selection uses oriented mIoU on a recording-disjoint calibration split drawn from the official Train split. The Qwen weights and candidate generator are fixed across all settings. We score all available official Val examples after sealing predictions. We reused the existing Shared Extent Vehicle-only checkpoint and verified all 9,694 validation predictions against its archive. [3EED paper](https://project-3eed.github.io/static/images/paper.pdf)

The released validation set contains 3,782 Vehicle, 2,984 Drone and 2,928 Quadruped queries. The public archive is missing six listed Vehicle training recordings and four validation recordings. Each cell below reports Acc@25 / Acc@50 / mIoU in percent under the official protocol. Pooled Val weights queries equally and Platform macro weights platforms equally. Both methods supply their predicted boxes to the same official scoring adapter. For the supplementary oriented metric we retain each prediction's orientation and use the loader's seven-field ground-truth geometry.

| Training setting | Vehicle Val | Drone Val | Quadruped Val | Pooled Val | Platform macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen | 4.18 / 0.53 / 3.03 | 1.81 / 0.03 / 2.97 | 8.95 / 0.92 / 4.93 | 4.89 / 0.50 / 3.59 | 4.98 / 0.49 / 3.64 |
| Shared Extent (Vehicle-only) | 87.76 / 50.61 / 49.91 | 44.67 / 18.63 / 23.95 | 53.11 / 22.64 / 28.40 | 64.03 / 32.32 / 35.42 | 61.85 / 30.63 / 34.09 |
| Shared Extent (Drone-only) | 86.94 / 48.68 / 49.06 | 46.15 / 20.68 / 24.84 | 53.21 / 23.36 / 28.57 | 64.19 / 32.41 / 35.42 | 62.10 / 30.91 / 34.16 |
| Shared Extent (Quadruped-only) | 83.40 / 36.01 / 41.66 | 36.66 / 8.14 / 18.38 | 53.48 / 20.46 / 27.54 | 59.98 / 22.74 / 30.23 | 57.85 / 21.54 / 29.19 |
| Shared Extent (Union) | 87.36 / 49.52 / 49.52 | 46.28 / 20.68 / 24.85 | 55.64 / 26.64 / 30.01 | 65.13 / 33.73 / 36.04 | 63.09 / 32.28 / 34.80 |

## Results

The equal-weight average over the six single-source transfer directions is 59.66 / 26.25 / 31.67 for Shared Extent and 4.98 / 0.49 / 3.64 for Frozen Qwen. Mean IoU improves by 28.03 percentage points. Shared Extent improves mIoU in each of the six directions.

The Union verifier reaches 36.04% mIoU and 33.73% Acc@50 on the pooled set. In the supplementary oriented evaluation it reaches 39.81% mIoU. Holding the target platform fixed, Quadruped-only scores 7.40 points below Drone-only on Vehicle Val and 5.57 points below Vehicle-only on Drone Val. The shared-target comparisons account for the different difficulty of the available transfer destinations.

In the paired Vehicle-only geometry ablation, sharing the Selection interval reduced ray-intersection calls from 112,356 to 89,847. In the isolated fitting path, 99.75% of the audited ray instances retained the same first-hit state and depth. This measured consistency is restricted to audited reference–candidate pairs. [Geometry ablation](../3eed_unified_evidence_20261129/REPORT_ZH.md)

Earlier development used the released Val recordings. The comparison against native Frozen Qwen measures the effect of the full framework, including LiDAR and the learned verifier.
