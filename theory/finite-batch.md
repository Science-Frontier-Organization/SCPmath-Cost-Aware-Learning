# Finite-Batch Marginal Calibration and Critical Batch Sizes

**Question.** How large must an independently proposed batch of prefixes be before it can improve on a complete-observation method that is allowed to choose *any* batch size? A comparison at the same batch size can produce a different answer.

## Problem and result

Work with the frozen catalogue of 9,500 stories, 11,460 segments and 4,078,929 scored positions. The working model assigns trace variance one to the shared segment component and independent position noise of trace $\lambda$. Prices are those of [chain.py](../experiments/frontier/chain.py). The sampling law is fixed before observing the current outcomes. Plans are independent and identically distributed, drawn with replacement. Each coefficient may use the batch of plans, but an unobserved position must receive zero weight. Each position has the correct **marginal** expected mass across endpoints. The total batch mass is exactly one, so common shifts cancel. There is no external known centre.

Let $T_n$ be the infimum of expected batch cost times quadratic estimation risk over these policies at size $n$. Let $B$ be the infimum for complete-observation policies with their own proposal and arbitrary positive integer batch size. The recorded finite-instance results P32, P35 and P37 give the following first sizes for $T_n<B$.

| Noise ratio | Permitted stops in addition to segment ends | First winning batch |
|---:|---|---:|
| 512 | multiples of 64 | 2 |
| 1,024 | multiples of 64 | 5 |
| 1,024 | multiples of 32, or refinements including these stops | 4 |

These thresholds survive the stated nonnegative restriction. For $\lambda=1024$ the free complete bound is in [29.1601774644, 29.1601774645]. On the 64-grid the lower bound through four is 29.1625431009. The five-slot witness is at most 29.0268654616. The four-slot 32-grid witness is at most 29.1562503973. On all integer stops the lower bound through three is 29.1619059139. The narrow four-slot advantage on the finer grid could disappear under small additional charges.

## Proof and evidence

1. [P29](../experiments/frontier/docs/22_跨停止点的逐位置校准.md) solves the marginal chain for a fixed proposal. [P30–31](../experiments/frontier/docs/23_联合设计的全局界.md) lower-bound joint optimisation. Verify that unobserved coefficients never enter an estimator.
2. [P32–34](../experiments/frontier/docs/25_自由批量对手的严格反转.md) combine a between-slot second-moment constraint, an interval minorant and subset symmetrisation. The last step extends the two flanking inequalities to all batch sizes under the model charge. It gives no bound for the computational cost of enumerating subsets.
3. [P35](../experiments/frontier/docs/26_停点分辨率的反转.md) refines the grid and [P37](../experiments/frontier/docs/28_非负权重的临界批量与修补.md) checks the signs. Consult [the rational inputs](../experiments/frontier/results/causal/effects/balance/relaxed/global/proof/), [critical lower bound](../experiments/frontier/audit/second-verification/switch_check/result.json) and [five checkers](../experiments/frontier/docs/38_严格性审查.md). The [reproduction guide](../REPRODUCIBILITY.md) explains how to obtain the small catalogue volume.

## What may be new

The [priority comparison](../experiments/frontier/docs/39_独立成文与优先权.md) identifies close results on allocation, matching feasibility, MLBLUE and grouped control variates. Establish which already imply the same feasible finite-batch set. The question worth reviewing is whether exact batch shifts, marginal position masses, visibility, a free complete comparator and certified grid-dependent thresholds coexist in earlier work.

This is a working-model theorem with finite numerical certificates awaiting independent scrutiny. It supplies neither a general optimum for gradient sampling nor a wall-clock prediction. A general characterisation for arbitrary catalogues, and a comparison after pricing coefficient computation, remain open.
