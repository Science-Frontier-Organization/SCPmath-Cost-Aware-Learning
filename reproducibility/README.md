# Reproducibility and custody

## Level 1 · Git checkout only

Use a fresh checkout, with CPython 3.11 or 3.12, assertions enabled. The archive check uses the standard library. No package installation, remote account, network access, GPU or external data is required.

```sh
python -B reproducibility/verify.py
```

The check covers all payload digests, Python syntax, register references, manuscript and source locks, the catalogue histogram, five historical certificate families, prior and later task identifiers, paired seeds and the length-study selection chain. It reconstructs the compute-grid paired t bands from [seed summaries](../context_scaling/findings/seeds.csv), the 192 cost rows and Holm adjustment of 32 supplied p-values. It uses independent arithmetic for the Student threshold. The archive does not let this check remeasure time, inspect the omitted texts or reconstruct an unobserved point between grid values.

## Public artifact reconstruction

Start with the [versioned public workflow](../REPRODUCIBILITY.md) for the companion dataset. The following alternative is for custodians who also have the original unfiltered directories.

## Level 2 · Authorised offline source

The read-only [restore utility](restore.py) checks the requested subset against byte counts and SHA-256 before copying any data. Paths below are illustrative relative locations. The original research root is the directory containing the historical folders, not this checkout. Supply the original tree privately. Do not copy recovered material into Git.

```sh
python -B reproducibility/restore.py bundles --source ../private-study
python -B reproducibility/restore.py historical --source ../private-study
python -B reproducibility/restore.py continuation --source ../private-study
python -B reproducibility/restore.py certificates --source ../private-study --out ../private-cert-check
python -B reproducibility/restore.py context --source ../private-study --out ../private-context
```

Omitting `--out` verifies only. Each output must be fresh, private and outside both input directories. An exact tracked file may be used in place of the offline copy. If a redacted original is needed the utility requires it from the offline source. The historical and continuation views preserve their separate layout and can contain original machine-specific information. Do not publish these reconstructions. The context scope omits the private connection relay, which is unnecessary for model or statistical checks.

With NumPy in the analysis environment, a custodian can then compare the stored certificates and inspect the sealed length archive without rerunning training.

```sh
(cd ../private-cert-check/frontier && python -B verify_cert_replay.py)
(cd ../private-context && python -B reproduce.py verify)
```

To rebuild the tables using the existing raw outputs, work in the private reconstruction and choose a new directory.

```sh
(cd ../private-context && python -B reproduce.py analyze ../private-rebuilt-tables)
```

For the five original mathematical checkers use the commands in [§38 IV](../experiments/frontier/docs/38_严格性审查.md) and provide fresh sibling output directories. The read-only checks above compare existing outputs only. The original [CPU](../experiments/gradient_test/复现.md) and [multi-fidelity](../experiments/gradient_test/multifidelity/复现.md) instructions can overwrite derived tables. Follow them only in disposable reconstructions. Check the [versioned inputs](../archive_manifest/README.md) and original licences before retrieving any missing data.

## Environments and dependency boundaries

| Stage | Recorded environment | Restrictions |
|---|---|---|
| Early and main local work | [Windows CPU record](../experiments/cloud_migration/local_audit/source_environment.json), Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu, SentencePiece 0.2.3 | Isolate the numerical runtime. Exact arithmetic routines use fractions or integers where stated. |
| Original continuation | [Actual compatibility record](../experiments/featurize/returns/r1/record/compatibility.json), Ubuntu 22.04.4, Python 3.11.8, PyTorch 2.2.2+cu121, CUDA 12.1, NumPy 1.26.4 | Original frozen token arrays. Consult the [runtime report](../experiments/featurize/RUNTIME.md). The historical cloud template’s requirements were a different proposed environment. |
| Length experiment | [Timing record](../context_scaling/results/timer_env.json), RTX 4090, FP32, TF32 disabled, mathematical attention, deterministic settings | Read the [parity records](../context_scaling/results/parity/), protocol and scheduling audit. Development throughput cannot replace exclusive timing. |
| Length analysis | Python 3.12.16, NumPy 2.3.5 | [Analysis requirements](requirements-analysis.txt). SVG generation is included. |
| Optional historical tools | Matplotlib for earlier figures, DuckDB for the original data reduction, SentencePiece when tokenising | These are separate from the archive verifier. Unrecorded optional version pins have not been invented. |

No automatic cloud action is needed for the archive. Historical launchers are evidence of execution. Some require the original project layout, runtime preparation, private transport or explicit host authorisation. The original operational instructions do not grant permission to execute them. Use the [file map](../analysis/README.md) for sources and [study report](../reports/README.md) for outcomes.
