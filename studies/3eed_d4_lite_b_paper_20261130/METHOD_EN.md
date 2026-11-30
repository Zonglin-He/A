# Analytical Cross-Modal Reconstruction

Given an RGB image $I$, a referring expression $T$, a LiDAR scan $P$, and the corresponding calibration, frozen Qwen3-VL-4B provides a 2D grounding window $b_Q$ and a metric 3D prior $B_Q$ in two separate readouts. The reconstruction has no task-specific trainable parameters.

## Semantic Frustum Binding

We project the LiDAR returns into the image and retain those within $b_Q$. The depth-window width $\Delta$ is 0.8 times the optical-axis extent of the Qwen prior, computed from its dimensions and rotation. Binding selects the most populated window $R^*$ in camera depth among windows with at least five returns. The selected support determines the observed bounds of an upright reference cuboid. A truncated first-hit residual evaluated on the support rays selects between the Qwen and point-PCA yaw hypotheses. We complete this reference to obtain the initial D4 box, $B_{\mathrm{D4}}$.

## Analytical Cross-Modal Reconstruction

**Visual alignment.** Let $r$ be the signed differences between the projected envelope of $B_{\mathrm{D4}}$ and $b_Q$, normalized by the width or height of $b_Q$. We omit edges within two pixels of their corresponding image borders because truncation can invalidate the comparison. Let $J$ be the Jacobian of $r$ with respect to a horizontal translation in the reference frame, evaluated with the initial box dimensions fixed. We propose a single translation along the negative gradient of the image loss. With $g=J^\top r$ and $a=0.20\,\mathrm m$, the nondegenerate solution is

```math
\delta^*=-\min\!\left(\frac{\lVert g\rVert_2^2}{\lVert Jg\rVert_2^2},
                        \frac{a}{\lVert g\rVert_2}\right)g .
```

This is the bounded least-squares step along $-g$ under the local model $r(\delta)\approx r+J\delta$. We apply it to the pre-completion reference center while keeping its yaw, dimensions, and vertical coordinate fixed.

**Observation-equivalent completion.** For the translated reference $B^0$, we rebuild the witness set $\mathcal W$ from support points inside $B^0$ and the first intersections of the designated support rays with $B^0$. Under a fixed yaw and anchor mode on each axis, the nested family $\mathcal W\subseteq B\subseteq B^0$ is described by independent intervals for the dimensions. The Euclidean projection of the axis-aligned prior dimensions onto this family is

```math
D_j^*=\operatorname{clip}(D_j^Q,D_{j,\min},D_j^0),\qquad
c^*=c_{\mathrm{ref}}+R_z(\theta)\big[\eta\odot(D^*-D^0)/2\big].
```

Here $\eta$ fixes a face or the center on each axis. A ray originating outside the reference cannot enter a nested box before entering the reference. Retaining its reference first hit as a witness therefore preserves that intersection. Nesting also preserves reference misses. This guarantee applies to each reference and its own completed box on the designated proxy rays. Translating the reference can change its first intersections.

**Acceptance.** We project the completed result and accept it only when its actual squared image residual decreases on the same retained edges. Otherwise we return $B_{\mathrm{D4}}$. The initial completion and the optional completion after translation are the two completion calls on the prediction path. The position update is exact for its local linear model, while the size update is exact for the fixed-reference feasible intervals.

## Figure caption

**Analytical cross-modal reconstruction.** Frozen Qwen localizes the expression and supplies a 3D prior. Calibrated LiDAR returns within the 2D window determine physical support and an initial D4 box. Image-edge residuals prescribe one horizontal reference translation. The translated reference defines new physical witnesses for one observation-equivalent completion. The final projection is accepted when it reduces the image residual. The depicted street scene and point cloud are schematic.
