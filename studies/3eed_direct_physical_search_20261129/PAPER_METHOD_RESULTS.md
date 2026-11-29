# Training-Free 3D Visual Grounding via Physical Inverse Optimization

## Method

Given a calibrated RGB image, a LiDAR scan and a referring expression, two independent reads of frozen Qwen3-VL-4B-Instruct provide a 2D grounding window $b_Q$ and a 3D geometry prior. The system has no trainable parameters. We use the 3D prior's yaw after upright conversion, together with its $90^\circ$ alternative. The extent hypotheses are the original Qwen dimensions aligned with the upright vertical axis and the enclosing upright dimensions.

We retain the scan-based RANSAC ground plane $g(x,y)=ax+by+c$. For each extent $(l,w,h)$ and yaw, the ground-contact assumption determines the vertical center, leaving a two-dimensional center search.

$$
B(x,y;l,w,h,\theta)
=\left(x,y,g(x,y)+\frac{h}{2},l,w,h,\theta\right).
$$

We keep the nearest projected LiDAR return in each four-pixel cell of the Qwen window. Each occupied horizontal return cell votes for nearby lattice centers within a disk. The radius is set from the largest horizontal half-diagonal of the extent hypotheses, with discretization allowance. The grid step is one quarter of the shorter horizontal prior axis, clipped to $[0.15,0.50]$ m. Up to 512 centers are retained by vote count. Each center is crossed with the extent and yaw hypotheses. Boxes with positive image overlap form the candidate set $\mathcal B$.

Let $t_i(B)$ be the first positive intersection depth of box $B$ on camera ray $i$ and $z_i$ the observed optical depth. The image and ray scores are

$$
S_I(B)=\operatorname{IoU}_{2D}\bigl(\pi_{\mathrm{AABB}}(B),b_Q\bigr),\qquad
S_P(B)=\frac{1}{N}\sum_{i=1}^N\mathbf 1\{\mathrm{hit}_i(B)\}
\exp\!\left(-\frac{|z_i-t_i(B)|}{0.30\,\mathrm m}\right).
$$

The projection is clipped to the image. Up to 128 evenly sampled window rays enter the score, with zero contribution from misses. We choose

$$
B^*=\operatorname*{arg\,max}_{B\in\mathcal B} S_I(B)S_P(B).
$$

Ties use the image score and then fixed candidate order. If the window, ground plane, returns or projected candidate set are unavailable, we return the upright Qwen box. Missing 3D output yields an empty prediction.

## Results

We use the released 3EED single-object evaluator on the identical 9,694 queries for Frozen Qwen and Direct Search. Vehicle, Drone and Quadruped contribute 3,782, 2,984 and 2,928 queries respectively. Four Vehicle Val recordings on the official list are absent from the public package. The released Val has prior project exposure. A single fixed search configuration runs on all platforms. The pooled column weights queries equally and the macro column weights platforms equally.

| Method | Vehicle Val | Drone Val | Quadruped Val | Pooled Val | Platform macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen | 4.18 / 0.53 / 3.03 | 1.81 / 0.03 / 2.97 | 8.95 / 0.92 / 4.93 | 4.89 / 0.50 / 3.59 | 4.98 / 0.49 / 3.64 |
| Direct Physical Box Search | 82.87 / 32.34 / 42.07 | 48.26 / 10.69 / 22.37 | 45.94 / 15.10 / 24.55 | 61.06 / 20.47 / 30.72 | 59.02 / 19.37 / 29.67 |

Each cell is Acc@25 / Acc@50 / mIoU in percent. Supplementary oriented mIoU is 32.24% pooled. The archived Shared Extent Union verifier achieves 36.04% official mIoU and 33.73% Acc@50 on the same queries. Direct Search reduces the system to ground fitting, a finite box search and one fixed objective, with decreases of 5.32 points in official mIoU and 13.27 points in Acc@50 relative to Shared Extent.

The Direct Search oracle reaches 47.48% mIoU, compared with 40.74% for Shared Extent. Direct Search generates about 1,672 boxes per query and Shared Extent about 10. The oracle illustrates coverage under these actual budgets. The 16.77-point gap between the Direct oracle and the selected boxes measures the ranking limitation of the current score on its own pool. The ground-contact assumption and narrow yaw and dimension priors also limit the search space. The scope of the evidence is this single-object benchmark and these operating settings.

[3EED paper](https://project-3eed.github.io/static/images/paper.pdf) · [Main table](MAIN_TABLE_ZH.md) · [Paired experiment](REPORT_ZH.md) · [Shared Extent archived benchmark](../3eed_shared_extent_table2_20261129/REPORT_ZH.md)
