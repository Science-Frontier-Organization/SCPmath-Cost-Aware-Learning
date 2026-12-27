# Executive summary · When should a learner buy the rest of a sample?

**Decision for a research team.** The archive supports independent investigation of information value under a finite budget. It does not support deploying joint residual correction as a general training accelerator. In the separate length study, **none of 48** comparisons established lower cost at matched quality against the strongest eligible alternative.

The [Xiao–Huang manuscript](../theory/Xiao_Huang_2026_Minimax_Mean_Estimation_Manuscript.pdf) asks how to estimate a mean when observations have unknown, informative costs. Learning changes the problem. A length can be visible before payment, a prefix may reveal a useful predictor, and a cheap complete sample may compete with an expensive continuation. At fixed parameters, paying for a random subset of residuals can preserve the expected gradient. Whether it helps depends on the information left unresolved after the prefix.

## What is supported

- **Analytic criterion.** For the two-stage independent continuation rule, the residual second moment divided by full gradient variance must fall below the fraction of the full price still unpaid. In the stated model this is necessary and sufficient for improvement over complete i.i.d. sampling in expected price times variance. See the [derivation](../context_scaling/THEORY.md).
- **Local empirical gains.** At fixed parameters, two policies cut empirical mean-square error by 7.86% and 16.33% against equally budgeted complete draws. With the plan reused, measured CPU time reductions were 2.24% and 5.96%. These figures depend on the comparator and the cost boundary.
- **Training outcome.** In the independent 512 study the joint method qualified against fixed truncation only at the 5% tolerance. Its matched-quality CPU saving was negative at −14.46%, with reported bounds of −24.06% to −13.21%. In the length study, the 25 cases with qualifying points on both sides all favoured a baseline on measured time. The remaining 23 lacked a qualifying joint point.
- **Length and information.** At a common nominal compute cap, perplexity on books improved over batch one most at 4,096 positions, then the gap narrowed. Fixed truncation retained lower perplexity across all six lengths. Synthetic remote-key accuracy stayed near chance. At 8,192 the cheap gradient proxy reversed the sign of the full-gradient comparison.

## What merits independent review

[Finite batches](../theory/finite-batch.md) can change the ranking when coefficients are allowed to use the joint plan. [Hard limits](../theory/reversals.md) can produce repeated changes through integer remainders. [Paid observation trees](../theory/local-minimax.md) give a candidate local prediction bound subject to reach and identification assumptions. Check [E32](../proofs/ERRATUM-32.md) before relying on the attainment proof. Priority is unresolved for all three.

A proportionate industrial follow-up would first test whether a model demonstrably uses remote information, whether an inexpensive predictor ranks residuals correctly on full gradients, and whether an advantage survives the cost of the predictor and the best tuned complete baseline. Curvature-aware estimates and longer contexts remain hypotheses. This archive supplies no estimate of savings for a frontier-scale model.

[Technical brief](TECHNICAL_BRIEF.pdf) · [Claim routes](../ARTIFACTS.md) · [Audit guide](../AUDIT_GUIDE.md) · [Reproduction](../REPRODUCIBILITY.md)
