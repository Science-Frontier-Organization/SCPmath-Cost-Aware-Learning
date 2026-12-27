# Reproducing the release

The three paths below audit existing records. None launches training, schedules cloud work or changes a frozen protocol. Use a clean Git checkout, a sibling download directory and a new reconstruction directory. These examples use a POSIX shell. Keep Python assertions enabled.

## 1 · Check the repository alone

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/Science-Frontier-Organization/SCPmath-Cost-Aware-Learning.git
cd SCPmath-Cost-Aware-Learning
git rev-parse HEAD
python -B reproducibility/verify.py
```

Use Git with SHA-256 repository support, or download the tagged source archive. CPython 3.11 or 3.12 suffices for this step. The verifier checks payload hashes, proof references, the catalogue, prior receipts, paired confidence bands, 192 cost rows and the Holm adjustment. It uses the stored observations. The companion data are unnecessary for this step.

## 2 · Recompute the five certificate families

Use a separate environment outside the checkout. The numerical replay was checked with Python 3.12 and NumPy 2.3.5. Install the [Hub CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) separately if needed. The dataset is public. A single small catalogue volume suffices for the extra inputs.

```sh
python -m venv ../review-env
. ../review-env/bin/activate
python -m pip install -r reproducibility/requirements-analysis.txt huggingface_hub
repo=FishelKET/SCPmath-Cost-Aware-Learning-Artifacts
hf download "$repo" --repo-type dataset --revision v1.0.0 --include 'artifacts/certificates/*' --local-dir ../volumes
python -B reproducibility/artifacts.py ../volumes --groups certificates --git-files --out ../certificate-study
(
  set -e
  cd ../certificate-study/frontier
  for family in certificate_check switch_check mesh_check positive_check positive_repair
  do
    python -B "$family.py" --output "tmp/independent/$family"
  done
  python -B verify_cert_replay.py --path tmp/independent --write
)
```

The comparison expects 23 files across five families. It drops the recorded `seconds` fields only. The catalogue must have 9,500 entries, 11,460 segments and 4,078,929 positions. Reproducing the same implementation can preserve the same mistake. For an independent mathematical check, reconstruct the bounds from [§24](experiments/frontier/docs/24_有理数证书.md), [§38](experiments/frontier/docs/38_严格性审查.md) and the [working-model assumptions](theory/finite-batch.md).

## 3 · Rebuild the length tables and figures

Review [the upstream terms](THIRD_PARTY_NOTICES.md) first. The following download contains the development, test and gradient records. The input helper separately retrieves the seven source books using their recorded URLs, fails on a changed digest and accepts exact copies already present. It does not send local research files upstream.

```sh
repo=FishelKET/SCPmath-Cost-Aware-Learning-Artifacts
hf download "$repo" --repo-type dataset --revision v1.0.0 --include 'artifacts/context_scaling/*' --local-dir ../volumes
python -B reproducibility/artifacts.py ../volumes --groups context_scaling --git-files --out ../length-study
python -B reproducibility/inputs.py books ../length-study
(
  set -e
  cd ../length-study/context_length_scaling
  python -B reproduce.py verify
  python -B reproduce.py analyze ../rebuilt
)
python -B reproducibility/compare_findings.py ../length-study/rebuilt
```

The public reconstruction deliberately omits the obsolete connection relay. The original result seal and input freeze are checked independently. The interim four-length view is a subset. Compare the final 23 rebuilt files including `seeds.csv`, `savings.csv`, `gradient_checks.csv`, `TABLES.md` and seven SVGs. A byte difference warrants inspection of numerical libraries, formatting and file endings before interpreting it as a scientific change. Preserve both versions.

## Other stages and full verification

Consult [the asset map](ARTIFACTS.md) to choose groups. Omitting `--out` streams the checks without extraction. The following example verifies the whole dataset and then creates a working copy. Reserve space for both compressed and expanded bytes. Each output must be fresh. The verification utility never executes archive members or unpickles a model.

```sh
repo=FishelKET/SCPmath-Cost-Aware-Learning-Artifacts
hf download "$repo" --repo-type dataset --revision v1.0.0 --include 'artifacts/*' --local-dir ../volumes
python -B reproducibility/artifacts.py ../volumes --groups all
python -B reproducibility/artifacts.py ../volumes --groups all --git-files --portable --aliases --out ../study
```

- `--git-files` restores originals that match a Git blob byte for byte, including the historical directory names. `--portable` also writes the path-adjusted variants, checking the *published* hashes. They do not satisfy the original machine-specific locks. `--aliases` copies additional paths that shared a payload. Keep the historical, continuation and length-study trees separate.
- For TinyStories and stories260K, use `python -B reproducibility/inputs.py stories ../study` after checking the [source versions](experiments/gradient_test/复现.md). With the matching original PyTorch and SentencePiece environment, run `python -B ../study/frontier/corpus.py` to reconstruct local token blocks. Check `frontier/audit/splits.json` and the expected hashes in the asset register. The training catalogue, raw tokens and context books serve different experiments.
- For historical evaluation logs, review [the two source protocols](experiments/复现.md). Use `python -B reproducibility/inputs.py evaluation ../study` and `python -B ../study/prepare.py` with DuckDB installed. The historical `replay.py` derives the group table from the reduced inputs. Run derivations only in a disposable reconstruction. They may replace summary files there.
- For students, use the [distillation record](experiments/gradient_test/multifidelity/复现.md) and the recorded model versions. Treat serialised tensors as untrusted input. Verify bytes before use and use a supported, isolated runtime with weights-only loading where applicable. No complete final weight set is implied for runs which never saved one.
- For the main study retain `cloud_migration/project` as the base and `featurize/returns/r1/record/new` as a separate layer. Apply the [recorded environment and custody notes](reproducibility/README.md) to historical launchers. The public release supports numerical and receipt auditing. Machine-specific operational replay and remeasurement of historical seconds are outside this check.

Document the exact code and data revisions, interpreter, numeric libraries and any differences. See the [release checks](reports/VALIDATION.md) for the tested paths and [limitations](LIMITATIONS.md) for the inference boundaries.
