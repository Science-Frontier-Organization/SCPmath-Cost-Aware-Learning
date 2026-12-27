# Archival verification record

Checks on 27 December 2026 were confined to custody, file structure and re-analysis of existing evidence. No new model fit, tuning trial, simulation, calibration run or live cloud job was initiated.

| Check | Observation |
|---|---|
| Research tree | SHA-256 computed for 25,373 files. Original paper also matched the earlier MANUSCRIPT entry. Package sidecars matched. |
| Source registers | 2,855 base files, 3,769 final continuation members, 8,153 context seal members and 23 frozen context inputs matched. |
| Original verifier | `check_release.py` passed on the final continuation package, 40 phases and 3,769 members. The five-family `verify_cert_replay.py` comparison agreed on 23 output pairs and the training length frequencies. |
| Context verifier | `reproduce.py verify` ran on the complete local study. It reported 708 jobs at each of the first five lengths, 444 at 16,384 and zero failures. It checks the development choices, raw trial fields, order, timing separation and digests. |
| Recovery checks, no writes | Three principal bundles, 7,321 historical files, 6,820 continuation files, 269 certificate files and 8,239 context files each passed verification in their respective views. Views overlap. The private relay is unnecessary in the last view. |
| Portable reconstruction | 30 earlier fits and 144 separate teacher-study fits accounted for. The original continuation has 1,453 distinct additional IDs. The length experiment contains 3,984 unique assignments. The verifier checked seed pairing, compute-grid bands, all 192 cost entries and 32 Holm adjustments. |
| Analysis correction during archiving | A draft verification assertion treated ties on the nominal cap like strictly negative measured-time savings. Reconstruction exposed 10 exact ties for the cap. Only the new check was corrected. Existing observations, estimates and protocols are unchanged. |
| Links and dependencies | Local Markdown references were compared with tracked files and the [offline reference list](withheld_links.md). The 30 local-only links in 13 historical documents point to 11 distinct targets. The Python import inventory distinguishes standard library, in-tree modules and five external numerical, input and plotting packages. |
| Disclosure controls | File allow-list, local and remote path checks, token and key patterns, paper text and metadata review, archive exclusions and source hashes. No live secret or private machine path was identified in the selected content. This is a screening result, not a guarantee of absence. |

[Reproduction steps](../reproducibility/README.md) describe what can be checked from Git and what requires offline files. Full training, arbitrary-platform dependency installation, formal proof verification and a fresh literature search were outside the archival checks.
