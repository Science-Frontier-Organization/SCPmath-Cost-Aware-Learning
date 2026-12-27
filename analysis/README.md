# Analysis entry points

The programmes remain beside their historical imports. Many original analysis commands write into the study they analyse. Work on a separate reconstruction. The portable [summary verifier](../reproducibility/verify.py) is read-only and imports no training modules.

| Analysis | Source | Check first |
|---|---|---|
| Early studies | [Replay](../experiments/replay.py), [training summary](../experiments/gradient_test/summarize.py), [multi-fidelity analysis](../experiments/gradient_test/multifidelity/analysis.py), [strong comparisons](../experiments/gradient_test/multifidelity/strong_summary.py) | Trial-level pairing and the changed teacher objective. |
| Gradient reversal | [Allocation](../experiments/frontier/allocation.py), [real gradients](../experiments/frontier/real_gradient.py), [synthetic laws](../experiments/frontier/synthetic.py), [quota model](../experiments/frontier/quota_model.py), [catalogue](../experiments/frontier/catalog_eval.py) | Distinguish estimated moments and information available before purchase. |
| Training | [Causal fitting](../experiments/frontier/causal_train.py), [selection](../experiments/frontier/select_causal.py), [held-out summary](../experiments/frontier/causal_summary.py), [GPU implementation](../experiments/featurize/fdevice.py) | Development lock, independent seed and evaluation split. |
| Cost and calibration | [Cost frontier](../experiments/frontier/net_evidence.py), [paired statistics](../experiments/frontier/stats_pair.py), [post-training](../experiments/frontier/cal_report.py), [timing](../experiments/frontier/cal_time.py) | Check both the all-method and restricted denominator. |
| Original reports | [Final synthesis](../experiments/featurize/renewal.py), [delivery checks](../experiments/featurize/integrity2.py) | Separate GPU throughput, CPU timing and calibration overhead. |
| Length study | [Raw checks](../context_scaling/audit.py), [inference](../context_scaling/evidence.py), [diagnostic](../context_scaling/diagnostic.py), [table builder](../context_scaling/summary_tables.py), [report](../context_scaling/report.py), [figures](../context_scaling/plots.py) | Distinguish F100, T100 and Tshared. The independent summary check reconstructs the eight compute caps per arm. |

The independent verifier uses a beta series for Student critical values and the standard library for paired means and variances. It checks the supplied Holm p-values for adjustment and ordering. It does not regenerate model outputs or validate the assumptions of the t approximation.
