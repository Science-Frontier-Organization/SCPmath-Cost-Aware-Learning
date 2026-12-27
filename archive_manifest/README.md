# Evidence custody and recovery

The archive contains selected code, protocols, original Chinese analyses, figures, numerical tables and structured receipts. It does not contain the source corpora, third-party model files, weights, paid observation arrays, complete per-run raw records or redundant transfer logs. This paragraph describes Git alone. For the public companion volumes and current availability, use [the dual archive](../ARTIFACTS.md). The original local-only list records custody when the Git archive was first assembled.

## What each file means

| Register | Unit and interpretation |
|---|---|
| [repository.csv](repository.csv) | One row per tracked file except the register itself. Paths are relative to the repository root. The Git commit authenticates the chosen version of this register. |
| [provenance.csv](provenance.csv) | One row per directly imported file. Original relative location, size, original SHA-256, repository path, archived SHA-256 and treatment. The supplied PDF uses a logical manuscript root. |
| [local_only.csv](local_only.csv) | One row per original file whose exact representation is held offline, including transformed files and receipts that are combined in Git. Counts include repeated transport copies. |
| [large_files.csv](large_files.csv) | The local-only subset at least 10 MiB per file, ordered by size. Smaller weights and arrays remain in the full list. |
| [reconciliation.json](reconciliation.json) | Recomputed hashes compared with the historical input snapshot, main seal, separate context seal and protocol freeze. |
| [withheld_links.md](withheld_links.md) | Relative targets of historical links that resolve in the full offline layout. |
| [VALIDATION.md](VALIDATION.md) | Archival checks and limitations, including the offline verification of the sealed runs. |

The research-tree inventory covered 25,373 files totalling 52,339,575,822 bytes before adding the separate manuscript. It excludes installed package trees, interpreter bytecode, package and plotting caches, the archive assembly workspace and Git internals. This is a physical count including backups, partial-window copies, alternative transports and nested archives. It must not be used to count independent experiments. No original research file was deleted.

## Principal local objects

| Relative object | Bytes | Purpose |
|---|---:|---|
| `cloud_migration/cloud_migration_full.zip` | 19,808,837,783 | Cold archive including historical material and input project |
| `frontier/tmp/causal_blocks.f32` | 7,507,642,368 | Prepared local data, included in the physical inventory |
| `featurize/Featurize-20261226T210912120110Z.zip` | 1,754,041,124 | Final continuation package, including staged inputs and returned differences |
| `Context-Length-Scaling.zip` | 1,732,375,015 | Independent context study with its own freeze and seal |

Use the corresponding full SHA-256 values in [large_files.csv](large_files.csv). The two original continuation windows represent overlapping evidence. The later sealed record controls. Do not pool them. The intermediate four-length analysis is similarly a subset of the six-length study.

## Recovery

1. Obtain a private, authorised copy of the original study tree from its custodian. The Git repository alone cannot regenerate the private input bytes. Use the [read-only verification and recovery commands](../reproducibility/README.md). Copies are placed outside Git in a fresh directory.
2. When only the three packages are available, verify the outer bytes first. Check each member against its internal inventory before extracting into distinct empty folders. Reject absolute names, links and path traversal. The cold archive uses `cloud_migration/SHA256SUMS.json`. The other two use `SHA256.json`. Keep package layouts separate.
3. For the original continuation, [check_release.py](../experiments/featurize/check_release.py) accepts the final ZIP as its argument and verifies the nested evidence. Follow the [runtime notes](../experiments/featurize/RUNTIME.md) for input parts and the final delta. Retain the frozen project as a base, the sealed `record/new` as a separate layer and the historical source tree for earlier work. The [original study seal](../experiments/featurize/returns/r1/record/seals/20261226T210521469501Z.json) is relative to `record`.
4. For the independent length package, the original root is `context_length_scaling`. Its [freeze](../context_scaling/frozen.json) uses that directory as base, and its [seal](../context_scaling/results/sealed.json) uses the results directory. The receipt comparison counts the seal itself, hence 8,154 files against 8,153 members. Verify before any re-analysis.
5. For early daily runs use the [historical source hashes](../experiments/frontier/audit/prior_sha256.json). Obtain TinyStories, tokenizer and model material only under applicable permissions. Use [book metadata](../context_scaling/books/manifest.json), [text provenance](../context_scaling/SOURCES.md) and [evaluation-log notes](../experiments/复现.md) to check original versions. A changed download is not a substitute for frozen bytes. Third-party reference PDFs and extracts remain offline.

## Copy policy

At the initial Git revision, fifteen copied files differed from their originals. Three protocol CSVs use relative paths, five diagnostic logs omit the machine prefix, three migration documents resolve repeated snapshot links, the preservation utility locates the supplied paper relative to the checkout, one runtime note abbreviates the home directory, one historical launcher replaces its private home check with an explicit opt-in and a compatibility record omits the storage mount table. No model, selection or evaluation rule was edited. The original protocol CSV digests remain the authoritative inputs for the signed-off historical locks. The verifier checks those references against the source inventory, and then checks the listed content against the tracked copies.

The 1,453 and 3,984 individual receipts were collected into [two JSON Lines files](../results/README.md). Original receipt byte hashes are retained. The archive has no live connection settings or raw transport credentials. Keep private reconstructions separate from tracked copies. An additional release would require a new rights, privacy and completeness review.

The public revision adds twelve path-redacted diagnostics and resolves historical links in thirteen reports. The per-file handling field in [provenance.csv](provenance.csv) records these differences. Machine paths, overwritten snapshots and outside inputs cannot be reconstructed from the public copy alone.
