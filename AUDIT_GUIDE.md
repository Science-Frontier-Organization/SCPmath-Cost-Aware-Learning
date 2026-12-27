# Independent audit guide

Start with the [claim-to-file routes](ARTIFACTS.md), [public reproduction steps](REPRODUCIBILITY.md) and [boundaries of inference](LIMITATIONS.md). Record both revisions. The historical local-only inventory predates the companion dataset. Use the [current dispositions](archive_manifest/assets.csv) to decide what is still excluded.


The central question is whether stopping a paid observation early and correcting the residual improves on the best eligible use of complete observations. The comparison changes when root selection, stratification, free batch sizes, biased policies or zero-cost decisions are allowed.

## First reading

1. Read [Research status](RESEARCH_STATUS.md) and write down the estimand and strongest competitor for each claim.
2. Read the [supplied paper](theory/Xiao_Huang_2026_Minimax_Mean_Estimation_Manuscript.pdf) §§2, 4 and 5, the [mapping](experiments/frontier/docs/01_映射与反转.md) and the [controlling qualifications](experiments/frontier/docs/38_严格性审查.md). Narrower conditions take precedence over shorthand in earlier notes.
3. Start with [P32](theory/README.md#p32) for a finite certificate or [L01](theory/README.md#l01) for the short work-product argument. [P42](theory/README.md#p42) is the most demanding local minimax claim.
4. Compare the [closed original study](experiments/featurize/audits/final-20261226T210556184535Z/REPORT.md) with its protocols. Read the separate [scaling protocol](context_scaling/PROTOCOL.md) **before** the [scaling report](context_scaling/REPORT.md). Both studies include a 512 setting.
5. Run `python -B reproducibility/verify.py` from the repository root. See [the reproduction guide](reproducibility/README.md) for the difference between summary verification and rebuilding from original arrays.

## Dependencies and changes of question

```mermaid
flowchart TD
 M["Scalar manuscript M-T21 and M-L51"] --> V["V01 bounded vector extension"]
 M --> R["P11–13 finite budget and renewal"]
 V -. "different information set" .-> G["P01–08 gradient designs"]
 G --> D["L01–03 prefix diagnostics"]
 G --> C["P14–19 and P38–40 stratified comparators"]
 C -. "special model" .-> B["P20–31 calibration"]
 B --> T["P32–37 finite certificates"]
 Q["P44–47 integer and Bayes examples"] -. "different loss" .-> O["P42–43 local minimax tree"]
 G -. "new assumptions" .-> O
 G --> A["P09–10, P41 direction and optimiser limits"]
 A -. "empirical test" .-> H["Original confirmation and calibration"]
 D -. "empirical test" .-> L["Independent length study"]
 H --> J["Separate cost-quality frontiers"]
 L --> J
```

This is a reading map. Dashed edges change assumptions or call for data. Consult the per-entry dependency list for argument-level review. Neither arm of the diagram implies a universal training advantage.

## Eight review tracks

| Track | Read and test | What would change the conclusion |
|---|---|---|
| 1. Mathematical correctness | Use the [claim ledger](theory/propositions.json) and [proof map](proofs/README.md). Re-derive each identity with its conditioning. For P32 check the lower bound, feasible witness and extension to all batches separately. | A missing positive reach, support limit, integer case, covariance term, invalid inequality direction or unattainable policy. |
| 2. Literature and priority | Use the [overlap register](literature/README.md). Obtain the dated versions of the closest results and map variables, information and feasible sets in both directions. | An equivalent statement or a stronger predecessor reduces the contribution to a corollary or replication. |
| 3. Fairness | Inspect the [causal protocol](experiments/frontier/docs/因果实验约定.md), [joint design](experiments/frontier/causal_policy.py) and [length design](context_scaling/design.py). Check learning rates, tuning counts, batch freedom, target weights and zero-cost competitors. | Changing the distribution, withholding a feasible baseline, extra answer information or excluding an unfavourable family. |
| 4. Leakage and inference | Compare [splits](experiments/frontier/audit/splits.json), [book hashes](context_scaling/books/manifest.json), development logs, selection locks, [seeds](context_scaling/findings/seeds.csv) and [inference code](context_scaling/evidence.py). Check paired ordering, holdout reuse and multiplicity. | Label leakage, post-selection outside the band, using tokens as independent seeds or mistaking a non-significant test for non-inferiority. |
| 5. Theory and implementation | Trace proposal probabilities and survival multipliers from [design](context_scaling/design.py) through [model](context_scaling/model.py), [full-gradient checks](context_scaling/gradients.py) and [diagnostics](context_scaling/diagnostic.py). Re-derive the finite endpoint sum. | Using residual over second moment in a centred-variance test, future information in a predictor, or ignoring bias in repeated averaging. |
| 6. Costs and clocks | Read [scheduling](context_scaling/SCHEDULING.md), [timing environment](context_scaling/results/timer_env.json), [overhead](context_scaling/findings/overhead.csv), [original time protocol](experiments/frontier/docs/净收益与计时约定.md) and [calibration timing](experiments/frontier/docs/置信度校准计时细则.md). | Counting concurrent throughput as isolated latency, omitting calibration or input costs, or mixing platform seconds. |
| 7. Negative results | Read [counterexamples](counterexamples/README.md), compare F100 to T100 and Tshared, and inspect ablations, query accuracy, missing grid points and the proxy sign errors. | A denominator, test or implementation error. Failure of a particular model to exploit a dependency restricts the conclusion. |
| 8. Paper assessment | Use the [seven existing groupings](experiments/frontier/docs/39_独立成文与优先权.md) and separate contribution, evidence and strongest predecessor for each. | A narrow example can remain a useful counterexample even if a general novelty claim fails. |

## Independent reconstruction

For an unbiased estimator, first check the expectation **conditional on the full trajectory** under the permitted randomisation. Then integrate over the sampled group. If a fixed number of samples is required, replace independent survival draws with the actual quota law. Check the mean subtraction, stopping rule and price convention before comparing products. For biased training competitors use held-out quality.

For the length experiment, choose the development reference at F100, reconstruct per-seed contrasts within each panel, take the worst relative deterioration, then minimise the cost over the eligible snapshots separately for each side. For the lower saving bound use the joint upper cost over the baseline lower cost. Reverse the endpoints for the upper bound. Do not impute a missing numerator. Compare all 192 rows, including absent point estimates. A joint upper cost without a guaranteed qualifying point remains open.

The archived procedure spends 0.04 on simultaneous bands and 0.01 on 32 interactions. Check the small-sample assumptions and conditional coverage, especially the 12-seed exploratory length. The earlier study used its own paired bootstrap and family definition. It cannot be pooled with the length study.

## Evidence trail and reporting

- [Core files](reports/README.md), [machine-readable results](results/README.md), [figures](figures/README.md) and [analysis workflow](analysis/README.md).
- [Source lineage](archive_manifest/provenance.csv), [offline holdings](archive_manifest/local_only.csv), [integrity checks](archive_manifest/reconciliation.json), [historical diagnostics](experiments/cloud_migration/local_audit/diagnostic_tracebacks.csv) and [delivery history](context_scaling/analysis/receipt_audit.json).
- For each issue, record commit, claim ID or table key, original row, assumptions, expected result, independent derivation or script, observed discrepancy, severity and which conclusions change. Distinguish a proof gap, a reproducibility gap, a statistical objection and a priority collision. Avoid changing archived evidence during review.

## Correction for §32 and audit priority

Read the [centring erratum](proofs/ERRATUM-32.md) alongside P42–43 and §38 V. A zero-count fallback need not be conditionally centred. The repair compares it with an auxiliary estimator on an event of exponentially small probability under the stated fixed-interior assumptions. The original section, claim numbering and grades remain available unchanged in substance. Section 32 refers to the document, not claim P32. See the separate reviews of [critical batches](theory/finite-batch.md), [hard budgets](theory/reversals.md) and [sequential prediction](theory/local-minimax.md).
