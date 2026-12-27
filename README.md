# SCPmath Cost-Aware Learning

**Private research archive for independent audit** · Frozen evidence through 27 December 2026

Can buying part of an observation reduce the cost of learning to a specified standard? The answer depends on what is known before payment, which alternatives are available and how success is measured. This archive follows the question from scalar mean estimation through gradient sampling to held-out model quality.

**The training studies did not establish a saving over the strongest eligible alternatives at matched quality.** At a fixed model state, some estimators reduced both error and measured CPU time against equally budgeted complete sampling. In the separate length study, none of 48 comparisons established positive savings. In 25 cases both sides met the pointwise requirement and joint correction cost more in measured training time and dense matrix operations. In 23 cases no joint point qualified on the observed grid.

[Start the audit](AUDIT_GUIDE.md) · [Research status](RESEARCH_STATUS.md) · [Claim register](theory/README.md) · [Reproducibility](reproducibility/README.md) · [Offline inventory](archive_manifest/README.md)

![Recorded length experiment showing fixed-budget quality and matched-quality time](context_scaling/findings/overview.svg)

## What can be checked here

| Question | Entry point | What determines the answer |
|---|---|---|
| How much follows from the original scalar result? | [Manuscript](theory/Xiao_Huang_2026_Minimax_Mean_Estimation_Manuscript.pdf) and [proof map](proofs/README.md) | Observation rights, caps, support and loss |
| When can residual correction beat complete sampling? | [Two-stage derivation](context_scaling/THEORY.md) and [strong proposals](experiments/frontier/docs/03_强基线.md) | Residual second moment, remaining price and competitor class |
| Can the ranking switch? | [Finite certificates](experiments/frontier/docs/38_严格性审查.md) and [counterexamples](counterexamples/README.md) | Batch size, stop grid, lattice effects and sign constraints |
| What happened in training and calibration? | [Earlier studies](experiments/README.md), [main report](experiments/featurize/audits/final-20261226T210556184535Z/REPORT.md) and [separate length report](context_scaling/REPORT.md) | Paired holdouts, reference selection, thresholds and timing boundaries |
| What might merit a paper? | [Overlap and priority review](literature/README.md) | Exact scope of earlier results and independent proof checks |

## Read-only check

From a clean checkout, with CPython 3.11 or 3.12 and the standard library, run

```sh
python -B reproducibility/verify.py
```

This checks the file inventory, claim references, archived certificate pairs and training receipts. It reconstructs the paired quality bands on the compute grid and all four cost comparisons from retained summaries. It does not train a model. [Full reconstruction](reproducibility/README.md) requires separately authorised local inputs. Raw text, weights, original run arrays and redundant logs are held offline. Historical instructions refer to their original complete layouts. Consult the [link register](archive_manifest/withheld_links.md) for restricted targets.

## Scope and attribution

The two 512-position studies have different models, data and protocols. Keep them separate. A cost–variance product, a measured device time and the cost of reaching a quality target answer different questions. No industrial training speed-up, priority award or independent certification is claimed. The Chinese research record is retained for cross-checking. The [disclosure](reports/DISCLOSURE.md) describes AI assistance, attribution and the limits of this archive. No redistribution licence is granted here.
