# Evidence at closure

Assembled for independent review. No new training, tuning or simulation was commissioned for the archive. Historical operational reports describe earlier points in time. The completed-study reports below control the interpretation of later results.

## The estimands

1. **Scalar mean.** The manuscript fixes the cost marginal and varies the conditional response law. Before completion the observer has no additional informative prefix. Its minimax order does not specify the constant for a particular training population.
2. **Gradient at fixed parameters.** In the corresponding bounded Hilbert-space problem a line embedding and projection give a rate. With observed lengths and paid prefixes one must instead specify the proposal, visibility and residuals. A second moment alone gives no uniform bounded-gradient guarantee.
3. **Optimisation.** A quadratic model admits explicit propagation. AdamW is nonlinear. Even an unbiased gradient can produce a poor direction, or a bounded update score can conceal rare extreme gradients.
4. **Final quality.** The held-out endpoints, comparison family and tolerances determine whether a point qualifies. Failure to detect deterioration does not establish non-inferiority.
5. **Costs.** Expected price times variance, a pathwise spending cap, realised dense FLOPs, tokens, seconds on a given platform and rental expenditure are separate quantities. A quality difference does not convert to a proportional cost saving.

## Findings, including unfavourable comparisons

| Study and denominator | Finding | Limitation |
|---|---|---|
| [Earlier CPU distillation](experiments/gradient_test/multifidelity/README.md) | At 5% tolerance, a corrected variant used 11.64% fewer main matrix operations. Simple thinning saved 12.50% or 25.00% in the stronger comparison. | The 72.70% comparison also changed the training recipe and target. It cannot be attributed to correction. |
| [Direct gradient checks](experiments/featurize/audits/final-20261226T210556184535Z/catalog.csv) | Against equal-budget complete draws, nested and prior policies reduced empirical MSE by 7.86% and 16.33%. With the plan reused, CPU time fell 2.24% [1.39, 3.08] and 5.96% [5.37, 6.55]. | The 5.55% and 11.33% timing gains use the easier analytical bracketing comparison. The corresponding empirical MSE reductions have intervals spanning zero. Both policies share a full gradient. |
| [Independent 512 study](experiments/featurize/audits/final-20261226T210556184535Z/REPORT.md) | Joint versus fixed had worst deterioration 2.662% [1.924, 3.400]. Only the 5% tolerance passed. At 5% the matched-quality CPU saving was −14.46% [−24.06, −13.21]. The older 64-position auto versus i.i.d. comparison deteriorated 26.796%. | Against their own complete comparators, effects and marginal had favourable differences of −0.807% and −0.339%. Those comparisons do not settle the all-method frontier. GPU quality runs and serial CPU timing draws are separate. |
| [Post-training calibration](experiments/featurize/audits/final-20261226T210556184535Z/cal_time.csv) | Cold CPU time saved 3.84% [3.55, 4.16] against the charged same-budget candidate. | Zero deterioration was not established. At 1%, 3% and 5%, identity already qualified at zero calibration cost. The relative saving is undefined. Per-token renormalisation adds cost. |
| [Context scaling](context_scaling/findings/TABLES.md) | At equal compute caps, natural-text perplexity improved 3.23%–6.01% against batch one. Fixed truncation retained the advantage over joint at the anchor cap at all six lengths. | At 4,096, the token-matched comparison reverses the apparent benefit against thinning. The training grid provides no statistically supported positive saving over all eligible baselines. |
| [Length diagnostics](context_scaling/findings/reversal.csv) | At 16,384, post hoc optimal two-stage probabilities on the longest group gave potential work-product gains of 4.45% and 4.03%. | Two diagnostic seeds on four longest inputs. The actual multistage rule and the end-to-end result differ. |
| [Retrieval](context_scaling/REPORT.md) | Remote key accuracy of about 6.19%–6.46% was close to the 6.25% random reference. | The task contains a long dependency. Removal of earlier history gave little evidence that this model exploited it. Physical length and information use differ. |

## How to read the 48 comparisons

There are two panels, six lengths and four tolerances, each evaluated under four cost measures. The [192 rows](context_scaling/findings/savings.csv) represent repeated views of the same cases. For each cost measure, 23 point estimates are missing. For the other 25 the measured training time, dense operation count and token differences all favour a baseline. Nominal caps give 15 losses and 10 ties. The simultaneous upper bound can already exclude a saving even when the point estimate is absent. This explains why the status column alone cannot count missing values. For training time there are 26 certified losses, 14 inconclusive rows and 8 further rows labelled `no_joint_point`. No row certifies a positive saving.

Development used four configurations and two seeds per arm. The reference is selected on development data. The cost denominator is minimised over the ten eligible non-joint arms and eight compute snapshots. The 0%, 1%, 3% and 5% tolerances apply to the maximum of the specified relative deteriorations. At 512–8,192 there are 24 paired test seeds. At 16,384 there are 12. Inference is conditional on these panels, selections and books. Small-sample t bands are approximate. The 32 predeclared interactions test relative cross-entropy over the first four lengths. One synthetic comparison against a changing development reference survives Holm adjustment. It does not demonstrate a time-saving reversal.

The available results do not justify an industrial scaling claim. Neither small off-grid gains nor different results for models that use the remote information have been ruled out. The [limits and counterexamples](counterexamples/README.md) form part of the evidence.

## Correction for §32 and audit priority

Read the [centring erratum](proofs/ERRATUM-32.md) alongside P42–43 and §38 V. A zero-count fallback need not be conditionally centred. The repair compares it with an auxiliary estimator on an event of exponentially small probability under the stated fixed-interior assumptions. The original section, claim numbering and grades remain available unchanged in substance. Section 32 refers to the document, not claim P32. See the separate reviews of [critical batches](theory/finite-batch.md), [hard budgets](theory/reversals.md) and [sequential prediction](theory/local-minimax.md).
