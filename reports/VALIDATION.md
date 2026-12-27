# Release validation · v1.0.0

This is an internal reproducibility record. The checks were carried out during archive preparation on 27 December 2026. They reuse frozen data. A separate researcher should assess the same claims with independent code and derivations.

## Input reconciliation

| Check | Observed result |
|---|---|
| Inventory comparison with previous source digests | 25,373 physical study files, 52,339,575,822 bytes. The separate supplied manuscript matched its earlier digest. Installed packages, transient package caches and publication working files lie outside this population. |
| Historical ZIP inspection | 25 containers and 39,565 file members. 39,444 matched existing content or another member, 109 were distinct, five were bundle indices and seven were package cache files. One distinct runtime note stayed local. |
| Public volume checks | 115 verified ZIP files, 16,901,105,176 compressed bytes. Every member was read back. Streaming reconstruction recovered 18,166 whole-file digests from 18,193 entries, including the 28-part gradient cache. Uncompressed unique contents total 22,246,505,440 bytes. |
| Main and continuation ledgers | 2,297 completed tasks before migration, then 1,045 development and 408 independent confirmation jobs. All 3,750 output digests have an archived payload. The earlier CPU series, including the 144 multi-fidelity trainings, has its own ledger. |
| Length study | 1,056 development, 2,904 independent training and 24 fixed-state gradient jobs. Each ID joins to its archived results and receipts. |

## Replays from a separate working directory

The public restoration utility was run on the certificate and length volumes plus byte-identical Git copies. The test used Python 3.12.16 and NumPy 2.3.5 on CPU. It did not use the research working directories as a source of missing experimental observations.

1. Retrieved all seven book editions from the recorded URLs. The expected file digests matched. Fetched the pinned teacher binary, tokenizer and TinyStories input separately. Rebuilding the original split and token blocks reproduced all seven excluded block-file SHA-256 values.
2. Ran `certificate_check`, `switch_check`, `mesh_check`, `positive_check` and `positive_repair` to new paths. The archived comparison procedure matched all 23 outputs after ignoring only recorded seconds. The input catalogue matched 9,500 stories, 11,460 segments and 4,078,929 scored positions.
3. Checked the original length-study seal and ran `reproduce.py analyze` into a new directory. All 23 findings, including seven SVGs, were byte-identical. The [independent summary arithmetic](../reproducibility/verify.py) also checked 1,320 points, 192 cost rows and Holm adjustment of the 32 supplied interaction p-values.
4. Read-back and comparison commands are in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). The technical brief is generated from the saved comparison table. With ReportLab 4.4.10, use `python -B reproducibility/brief.py ../brief.pdf`.

## Dataset revision and publication checks

The [pinned dataset](https://huggingface.co/datasets/FishelKET/SCPmath-Cost-Aware-Learning-Artifacts/tree/4a858d87d674e7866f6332675ce1b862485deb87) contains 125 files totalling 16,927,256,688 bytes, including the platform attributes file. All 115 remote volume sizes and indexed SHA-256 digests matched. The four manifest copies and five documentation and rights files were compared with the local originals using content hashes or Git blob identifiers. The review traversed 34 dataset revisions and 2,385 file appearances. Two versions of the automatically managed attributes file were checked separately. The data card points back to the [reviewed code snapshot](https://github.com/Science-Frontier-Organization/SCPmath-Cost-Aware-Learning/tree/b15091a2537389289546252c1333a21af6715a8e39b83cd30d36f9c14e9146af) and the paired release tag.

The scan covered reachable Git history and published text, relative paths, embedded array metadata and tensor archive structures. It excluded credentials, login helpers and private path prefixes from the release. No secret scanner proves the absence of all sensitive information. For a fresh check, use the [revision lock](../archive_manifest/dataset.json) and the four indexed SHA-256 values.

## Decision boundaries

A successful archive check does not establish a theorem, exclude leakage in the original design or replicate measured runtime. This release does not repeat training, produce new timing data or independently peer-review the mathematics. Exact historical recovery excludes upstream source bytes, private operational files, machine-specific prefixes, mixed packages and incomplete transfers. See the [asset register](../ARTIFACTS.md), [licence boundaries](../THIRD_PARTY_NOTICES.md) and [limitations](../LIMITATIONS.md).
