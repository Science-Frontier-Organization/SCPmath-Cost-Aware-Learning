# Local Minimax Prediction under Costly Sequential Observation

**Question.** When can stopping inside a paid observation tree reduce best achievable local prediction loss, even against a complete-observation strategy that may choose roots adaptively and use an arbitrary terminal decision?

## Model and proposed theorem

Use a fixed finite collection of trees and target root masses. Independent samples may be started at chosen roots. One must pay for each transition before its outcome is revealed. A prefix cannot be cloned. Edge tariffs are known, positive and bounded, and realised costs may depend on the outcome. Conditional probability vectors vary freely in the local interior. The budget is pathwise. On a compact parameter set the smooth training and evaluation risks share a unique interior optimum with uniformly positive definite local Hessians $H,W$. All dimensions stay fixed.

Write $\psi=-H^{-1}\nabla_b\ell(b_\theta,Z)$ and $h_v=E[\psi\mid v]$. For a paid node let $P_v$ be target reach probability, $a_v$ mean price and $V_v=E[\|h_{\rm child}-h_v\|_W^2\mid v]$. Put $d_v=P_v V_v,c_v=P_va_v$. With $x_v=P_vt_v$ purchases per budget unit, the flow cone imposes $0\le t_v\le t_{\rm parent}$ off the roots and $\sum c_vt_v\le1$.

[P42, equation (95)](../experiments/frontier/docs/32_从付费观测到预测损失的局部极小极大界.md) identifies the iterated local minimax constant for excess evaluation loss as

$$
\frac12\inf_t\sum_v d_v/t_v.
$$

The budget limit precedes neighbourhood shrinkage. A zero numerator and denominator contribute zero, and a positive numerator at zero allocation contributes infinity. With complete observations, normalised frequencies agree along a tree. Write $D_v,C_v$ for the subtree sums of the corresponding $d,c$. The complete constant is $\tfrac12(\sum_i\sqrt{D_iC_i})^2$. P43 gives strict first-order improvement precisely when a proper subtree has $D_v/C_v<D_i/C_i$ for its root $i$, after ignoring zero-risk roots.

## Proof route and erratum

The lower bound uses predictable score increments, additive Fisher information, a local van Trees bound, the derivative of the shared optimum and feasible occupation flows. The upper bound uses a charged pilot, perturbed positive design, ordered virtual purchases, a budget reserve and a plug-in terminal rule. **Read [E32](../proofs/ERRATUM-32.md) with the original proof.** A safe zero-count value may introduce conditional bias. A centred comparison variable and exponential tail control repair this step without supplying hidden probabilities to the estimator. The [scope corrections](../experiments/frontier/docs/38_严格性审查.md) apply throughout.

The [numerical programme](../experiments/frontier/task_tree.py), [Fisher table](../experiments/frontier/results/quality/fisher.csv), [tree examples](../experiments/frontier/results/quality/trees.csv) and [recorded checks](../experiments/frontier/results/quality/verified.json) examine finite configurations. They cannot establish the local minimax theorem.

## Increment to assess

Check [the cited multi-response optimal design, two-phase sampling, sequential influence allocation and longitudinal missingness results](../experiments/frontier/docs/39_独立成文与优先权.md). The proposed combination involves non-replicable paths, charged reach constraints, unknown interior transition laws and arbitrary terminal decisions. The audit must test whether existing results imply it, including uniformity of the attainment argument. No conclusion follows here for growing trees, weak identification, cheap cloned continuations, unequal optima or finite-step training of a non-convex network.
