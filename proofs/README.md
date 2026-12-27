# Proof map and burden of verification

The [register](../theory/README.md) indexes 12 numbered results in the supplied manuscript, 47 in the Chinese research series and 7 further derivations. These 66 entries have argument locations. They include direct consequences and restatements. The eight other entries cover prior art, checks, observations, an open question and refutations. A location is not an independent validation. No relevant Lean project, toolchain or axiom audit was identified in this study. The public parent project contains other formal developments. They are not evidence for the statements here.

## Short derivation to audit first

Let μ be the mean complete gradient G, V its positive finite variance trace and R the second moment of G−X for a predictor available at the paid prefix. An independent Bernoulli draw with probability q gives Z=X+I(G−X)/q. Conditional expectation is G. Total variance gives V+(1/q−1)R. Charge c on stopping and C on completion with 0<c<C. Put a=c/C and r=R/V. Relative to complete i.i.d. observations, the product of expected cost and variance is

$$
f(q)=[a+(1-a)q][1+r(1/q-1)].
$$

Subtract one and factor to obtain

$$
f(q)-1=(1-q)\{ar/q-(1-a)(1-r)\}.
$$

For q in [q₀,1] with 0<q₀<1, the braces are non-increasing in q and take value r−(1−a) at 1. A strict improvement exists exactly when **R/V < 1−a**. In that case the derivative vanishes at the square-root allocation in [L01](../context_scaling/THEORY.md), subject to the lower bound. At r=0 use q₀. An unavoidable overhead changes the inequality against native completion. The calculation compares an i.i.d. work product. It does not optimise the last draw under a hard budget.

At prefix fraction α and dense price AL+BL², the threshold is 1−(αA+α²BL)/(A+BL). With A=294912, B=1152 and α=1/2 the threshold tends to 0.75. This is a boundary on a residual ratio, not a saving percentage. A changing residual can cross it repeatedly. The argument does not transfer unchanged to linear or sliding-window prices.

## Harder arguments

| Register | Source and critical test |
|---|---|
| M-L51, P03, P11–13 | [Hard budget](../experiments/frontier/docs/02_硬预算边界.md), [rare truncation](../experiments/frontier/docs/07_稀少截断与多次反转.md), [fixed-law expansion](../experiments/frontier/docs/08_费用相关与有限预测.md). Condition on the longest completed prefix. Check remainders separately for fixed laws and triangular arrays. |
| P04–08 | [Optimal full proposals](../experiments/frontier/docs/03_强基线.md) and [paid histories](../experiments/frontier/docs/04_历史与分配.md). Check normalisation, coercivity with signed coefficients, positivity and available perturbations. |
| P14–19, P38–40 | [Finite quotas](../experiments/frontier/docs/30_有限名额的一般判据.md), [signed versus nonnegative](../experiments/frontier/docs/29_一般协方差下的自由批量极限.md) and [reuse](../experiments/frontier/docs/13_无双向依赖的交叉复用.md). Check shared support prices, the census boundary and conditional orthogonality. |
| P20–37 | [Calibration](../experiments/frontier/docs/22_跨停止点的逐位置校准.md), [lower bound](../experiments/frontier/docs/23_联合设计的全局界.md), [certificate construction](../experiments/frontier/docs/24_有理数证书.md), [critical batches](../experiments/frontier/docs/25_自由批量对手的严格反转.md), [resolution](../experiments/frontier/docs/26_停点分辨率的反转.md), [signs](../experiments/frontier/docs/28_非负权重的临界批量与修补.md). Distinguish conditional plan conservation from marginal position conservation. |
| P09–10, P41 | [Quadratics](../experiments/frontier/docs/05_优化与方向.md), [directional obstructions](../experiments/frontier/docs/06_多方向稳健性.md), [bounded updates](../experiments/frontier/docs/31_一步误差的失效与双约束.md). Inspect the metric and fixed optimiser state. |
| P42–43 | [Paid prediction tree](../experiments/frontier/docs/32_从付费观测到预测损失的局部极小极大界.md). Check the sequential information argument and attainment separately. Hold dimension and support fixed. Take the budget limit before neighbourhood shrinkage. Apply all amendments in §38 V. |
| P44–47 | [Integer allocation](../experiments/frontier/docs/33_小样本整数名额与两次反转.md) and [Bayes decision](../experiments/frontier/docs/34_有偏预测和事后选择值多少钱.md). Check the source of randomisation, positive counts, prior tilt and terminal action class. |

## Catalogue certificate chain

At noise ratio 1,024 the free complete infimum is bracketed by 29.1601774644 and 29.1601774645. On the 64-position grid the lower bound through batch four is 29.1625431009. Batch five admits 29.0268654616 or less. With 32-position stops, batch four admits 29.1562503973 or less. Even all integer stops cannot win through batch three under these assumptions. At noise ratio 512 the 64-grid threshold is two. The small gaps make rounding, sign and arithmetic errors material.

Inspect [the inputs and witnesses](../experiments/frontier/results/causal/effects/balance/relaxed/global/proof/), the [second verification](../experiments/frontier/audit/second-verification/match.json) and [§38 IV](../experiments/frontier/docs/38_严格性审查.md). Compare all five verifier families and 23 output pairs, allowing only the recorded `seconds` exception. Independent review should reconstruct the rational bounds and tail control without relying on the original optimiser. Double-precision integration in §27 and the optimisation checks in §29 are separate evidence. A finite enumeration cannot establish the universal parts of a theorem.

## Correction for §32 and audit priority

Read the [centring erratum](../proofs/ERRATUM-32.md) alongside P42–43 and §38 V. A zero-count fallback need not be conditionally centred. The repair compares it with an auxiliary estimator on an event of exponentially small probability under the stated fixed-interior assumptions. The original section, claim numbering and grades remain available unchanged in substance. Section 32 refers to the document, not claim P32. See the separate reviews of [critical batches](../theory/finite-batch.md), [hard budgets](../theory/reversals.md) and [sequential prediction](../theory/local-minimax.md).
