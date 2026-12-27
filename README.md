# SCPmath Cost-Aware Learning

[中文导读](README.zh-CN.md) · [Executive summary](reports/EXECUTIVE_SUMMARY.md) · [Technical brief, PDF](reports/TECHNICAL_BRIEF.pdf) · [Experiment archive](https://huggingface.co/datasets/FishelKET/SCPmath-Cost-Aware-Learning-Artifacts/tree/v1.0.0) · [Version 1.0.0](https://github.com/Science-Frontier-Organization/SCPmath-Cost-Aware-Learning/releases/tag/v1.0.0)

**When is it worth paying for the rest of an observation?** A cheap prefix can predict some of a full gradient. Occasionally buying the remainder and reweighting the residual can preserve the mean. Its value depends on the prediction error, the price of continuing and what a well-tuned alternative could buy.

**The training studies did not establish a saving over the strongest eligible baselines at matched quality.** The clearest gains were local. At a fixed model state, two policies reduced measured CPU time by 2.24% and 5.96% against equally budgeted complete draws when the plan was reused. In the separate context study, **0 of 48** quality-constrained comparisons established a positive saving. These endpoints measure different things.

## Three results for mathematical review

| Question | Result under the specified assumptions |
|---|---|
| [When does a batch become large enough?](theory/finite-batch.md) | The first winning sizes in a frozen working model are 2, 5 and 4 under three noise and stop-grid choices. The complete-sampling opponent may choose its own batch size. |
| [Can an efficiency ranking switch repeatedly?](theory/reversals.md) | Under a hard cap a compound-Poisson limit gives arbitrarily many sign changes across a family of finite budgets. |
| [What is the price of information in a tree?](theory/local-minimax.md) | A proposed local minimax result connects paid reach constraints to excess prediction loss. Read the [§32 correction](proofs/ERRATUM-32.md) with the original argument. |

Start from the [Xiao–Huang manuscript](theory/Xiao_Huang_2026_Minimax_Mean_Estimation_Manuscript.pdf). Its scalar observation model changes when a learner can see lengths and buy prefixes. The [claim register](theory/README.md) separates inherited results, proposed proofs, computations and counterexamples. These arguments await independent review.

## Why length alone is insufficient

At the same nominal matrix-compute cap, joint correction reduced natural-text perplexity by 3.23% to 6.01% relative to batch one. Fixed truncation achieved lower perplexity than joint correction at every anchor length. In the controlled task, remote-key accuracy stayed near the 6.25% chance level. [Read the design and inference limits](LIMITATIONS.md).

![Two panels compare natural-text perplexity at a common compute cap and measured time savings at a common quality tolerance.](context_scaling/findings/overview.svg)

## Audit in five minutes

Run the following command from a clean checkout using CPython 3.11 or 3.12. It needs only the standard library.

```sh
python -B reproducibility/verify.py
```

It checks the file inventory, claim references, archived certificate pairs and task receipts. It reconstructs the paired quality bands and all 192 cost rows from retained summaries. No model training is required.

- [Audit guide](AUDIT_GUIDE.md) and [research status](RESEARCH_STATUS.md) connect each claim to its evidence and strongest comparison.
- [Reproduction steps](REPRODUCIBILITY.md) and [artifact map](ARTIFACTS.md) cover selective downloads, exact certificates and the separate length-study analysis.
- [Counterexamples](counterexamples/README.md), [priority review](literature/README.md), [AI and attribution disclosure](reports/DISCLOSURE.md) and [change log](CHANGELOG.md) delimit the claims.

Cite the [archive](CITATION.cff) and the original manuscript separately. The [Apache-2.0 licence](LICENSE) covers project-owned contributions within the contributors’ rights. [Third-party terms and exclusions](THIRD_PARTY_NOTICES.md) apply. The Chinese reports and original frozen protocols remain part of the record.
