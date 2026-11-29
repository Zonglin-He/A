# Support-enclosing Reference

The depth-window search maximizes the number of eligible Fit returns,
$\rho(t)=|\{p_i:t\leq z_i\leq t+L_z\}|$.
It repeats on the unassigned returns, up to three windows. This counts discrete returns in each window.

For a fixed region and heading, let $s_j=U_j-L_j$ be the observed support span in horizontal axis $j$. Let $b_z$ be the bottom of the original Qwen-sized, physically anchored reference, calculated with the original horizontal center on the fitted terrain. The enclosing reference $B^0=(c^0,D^0,\theta)$ uses

$$
D^0_j=\max(D_j^{Q,\mathrm{upright}},s_j)\quad(j=1,2),
\qquad D^0_3=\max(h_Q^{\mathrm{upright}},U_z-b_z).
$$

We preserve the original horizontal anchoring rule and the bottom $b_z$. The reference contains the selected physical support. This guarantee uses the support returned by the depth window. A return inside the support may belong to background or another instance.

Recompute the protected support and Selection first-hit points relative to $B^0$. Denote their union by $\mathcal W(B^0)$. The interval is defined for this reference. Let $\eta_j^0$ describe which face or axis midpoint is fixed during projection. The same signed center update applies to all three axes in local coordinates.

$$
D\in\{D_{\min},\operatorname{clip}(D^Q,[D_{\min},D^0]),D^0\},
\qquad
c_j=c_j^0+\tfrac12\eta_j^0(D_j-D_j^0).
$$

If a contracted candidate satisfies $\mathcal W(B^0)\subseteq B\subseteq B^0$, it contains the first-hit location of each protected hit ray. It cannot introduce an earlier hit or a hit on a ray that missed $B^0$. This equivalence is reference-relative and applies to the specified protected rays, including their miss states. The implementation uses the original empty-hit, camera-inside and numerical-check fallbacks. Independent Audit is a diagnostic. Different reference families can have different first-hit signatures.

Relational features, attention, soft-label loss and Argmax are the same as the matched control. The original reference uses upright Qwen dimensions as its maximum admissible extents. The enclosure variant replaces that maximum using the observed support span, so the same inclusion rule can protect background points when the support is contaminated. [Paired experiment](REPORT_ZH.md)
