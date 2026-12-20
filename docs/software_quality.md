# Software Testing and Coverage

## 1. Scope

The automated suite validates language-code handling, source loading, manifest relationships, normalization, vocabulary and label mappings, tokenization, collation, datasets, DataLoaders and the character Transformer components. Unit tests use small controlled inputs. Integration tests exercise connected pipeline components and repository manifests. Synthetic end-to-end fixtures test the path from records to batches without downloading the corpus.

## 2. Test strategy

Tests check invalid input, Unicode behavior, deterministic ordering, serialization round trips, tensor types and shapes, padding masks, prefix truncation and partition isolation. Multiprocessing tests compare worker configurations and seeded loader behavior. Reproducibility is scoped to the tested environment and does not guarantee identical random sequences across platforms or PyTorch versions.

## 3. Coverage comparison

The reference coverage measurement covers production code in `src/language_identification/`. Tests and external libraries are outside the measured source scope. No production statements or branches were artificially excluded.

| Metric | Baseline | Consolidated | Change (percentage points) |
|---|---:|---:|---:|
| Statement coverage | 92.89% | 96.95% | +4.06 |
| Branch coverage | 85.15% | 93.75% | +8.60 |
| Combined coverage | 90.57% | 95.99% | +5.42 |

Statement coverage measures executed statements. Branch coverage measures exercised control-flow destinations. Combined coverage counts covered statements and branch opportunities together. The comparison corresponds to baseline `59f175fcabb987ff86f9c4893de0e5684153f830` and consolidated implementation `1ca37f0991711099d919a87f45c3eb920caae90c`. The suite gained 58 tests. The targets of at least 95% statement coverage and 90% branch coverage were achieved.

These are the recorded Stage 4.9 measurements. The original coverage archive and reports were not available during the documentation audit, so their bytes and checksum could not be independently verified here. No coverage report was reconstructed or remeasured.

### Stage 5 evidence

The [historical coverage table](../results/model_architecture/tables/historical_coverage.csv)
records identical counts for the baseline and post-consolidation Windows
CPU audits. Production code covered 1,476 of 1,509 statements and 627 of
660 branches. No lines were excluded.

| Scope | Statement coverage | Branch coverage |
|---|---:|---:|
| Production code | 97.81% | 95.00% |
| Model components | 100.00% | 97.96% |

Combined production coverage was 96.96%, calculated from covered statements
and branches together. Model coverage included 427 of 427 statements and
192 of 196 branches. These figures come from the historical CPU audit.

The post-consolidation audit collected 1,030 cases, with 1,022 passed and
8 CUDA-dependent cases skipped. The 8 selected cases passed separately on
a Colab Tesla T4. The [CUDA results](../results/model_architecture/tables/cuda_test_validation.csv)
and [validation metadata](../results/model_architecture/metadata/validation.json)
record the dedicated run. Together the executions cover the consolidated
case inventory. They do not represent a single full-suite run or a CUDA
coverage measurement.

The model tests include masking, numerical references, gradients,
serialization and seeded behavior. The [functional validation table](../results/model_architecture/tables/functional_validation.csv)
records the separate synthetic architecture checks. Predictive quality
and training convergence were outside the scope of the Stage 5 audit and
were evaluated in the subsequent training experiments.

## 4. Running tests

From the repository root in the existing virtual environment, run

```powershell
python -m pytest -p no:cacheprovider -q
```

The Stage 4 documentation audit passed all 531 tests on Python 3.12.10 and PyTorch 2.9.1+cpu. The audit used a temporary directory outside the checkout for pytest files. No tests were skipped or failed.

## 5. Interpretation

Coverage measures execution of code paths and does not prove correctness for all inputs. Real-data validation is documented separately in [Data Preprocessing and Validation](data_preprocessing.md).

## 6. Stage 6.8 training infrastructure validation

The final Kaggle CUDA execution passed 1,654/1,654 tests with no failures or
skips. Windows and independent Linux validation also completed. Coverage
over the production package was 94.54% for statements, 88.31% for branches
and 92.76% combined. These values describe the final Kaggle execution.
Earlier CPU coverage figures above refer to different source and test scopes.

The statement and branch results are below the historical 95% and 90%
targets, respectively. Coverage measures executed paths and does not establish
predictive quality. The audit used
synthetic training and evaluation fixtures. Checkpoint persistence and
epoch-boundary resumption across independent Kaggle sessions passed 14/14
equivalence checks over three synthetic epochs. The comparison covered
model and optimizer state, random state and numeric training history, excluding training and validation execution times. Exact
equivalence applies to the recorded configuration and environment. It does
not establish bitwise identity across hardware or library versions.

The checkpoint evidence is preserved in
`Stage-6.8-Kaggle-Checkpoint-Final-Audit.zip`. At that historical review
point, predictive training and held-out evaluation were still pending.

## 7. Final reproducibility audit

The owner-approved audit of 2026-12-20 covered the completed implementation
at revision `07548eab890cf113ac21a1b4caf73af96124ea34` on branch `main`.
The working tree was clean before and after the audit, with 822 tracked
files; the local `origin/main` reference agreed with HEAD. Git object
integrity (`git fsck --full`) and the applicable whitespace checks passed.
No raw dataset, large model binary, private archive or individual prediction
file was identified among tracked paths by the audit's exclusion checks.
No remote fetch was performed.

### 7.1 Test execution and environment

The local run used Windows 10 (build 19045), Python 3.12.10, PyTorch 2.9.1+cpu,
NumPy 2.5.5 and pytest 9.2.0. The Python suite was executed with
`python -B -m pytest -q -p no:cacheprovider --basetemp <external-directory>`
in the existing project environment. JavaScript used Node.js 24.22.0 and
verified synthetic fixtures from the original E06 synthetic audit archive.

| Test suite | Passed | Failed | Skipped | Errors |
|---|---:|---:|---:|---:|
| Complete local Python suite (200.17 s) | 1,744 | 0 | 17 | 0 |
| Targeted E05/E06 Python suite (5.39 s) | 25 | 0 | 0 | 0 |
| E06 JavaScript preprocessing and input-contract suite | 27 | 0 | 0 | 0 |

The targeted Python suite used the existing isolated ONNX environment
(ONNX 1.17.0, ONNX Runtime 1.23.2, PyTorch 2.9.1+cpu and NumPy 2.5.5),
with pytest imported from the project environment as documented in the
E05 protocol. It includes tests already exercised by the complete local
suite; the two Python pass counts are not additive. The local package
consistency check (`pip check`) reported no broken requirements.

| Reason for a reported local skip | Count | Interpretation |
|---|---:|---|
| CUDA unavailable | 12 | CPU-only local environment; not a new CUDA validation |
| ONNX or ONNX Runtime absent | 3 | Includes module-level import skips; targeted ONNX checks passed separately |
| Optional native FastText binding absent | 1 | Patched Linux CPython 3.13 build is not installed in the Windows environment |
| Windows symbolic-link creation unavailable | 1 | OS error 22, Windows error 1314; permission/platform limitation |
| Total | 17 | Environment-related skips, not failed tests |

The published E06 validation-audit test adds `pytest.importorskip("onnxruntime")`
relative to the archived test. This optional-dependency guard is the sole
source difference found in the direct E06 archive-to-current-source
comparison (13 of 14 compared files were byte-identical). It does not
change evaluator behavior or the archived results. The historical CUDA
and patched FastText native test evidence remains separate from the current
CPU run. No dependencies were installed or updated, no new coverage was
measured, and no experimental inference or training was repeated.

### 7.2 Artifact, documentation and demonstration integrity

| Audit check | Result |
|---|---|
| External ZIP archives checked | 25/25 structurally valid |
| ZIP member CRC checks | 2,105 passed |
| Internal archive inventory comparisons | 2,112 passed |
| Repository artifact fingerprint comparisons | 723 passed |
| Repository references resolved to external archive members | 28 passed |
| Freeze-reference fingerprint comparisons | 79 passed |
| Transformer checkpoint inventory | 122/122 verified |
| FastText candidate binaries | 3/3 verified |
| Frozen ONNX graphs | 3/3 verified |
| Training history checks from original logs | 9 histories, 122 epoch records verified |
| Documentation / notebooks checked | 27 Markdown files, 6 notebooks |
| Local documentation links | 368 checked, none broken |
| Scientific numerical cross-checks | 102/103 matched; one display-rounding erratum |
| E06 demo static assets | 15 verified; local HTTP startup and static routes passed |

Archive identities were compared with the available prior manifests and
sidecars; all available recorded checksums matched. Two auxiliary archives
had no independent outer reference in the consulted inventories or
sidecars (`Stage-6.12-FastText-Preflight-Audit.zip` and
`Stage-6.16-E04-Review.zip`); their internal integrity was verified and
SHA-256 computed, rather than claiming prior outer identity verification.
The archive checks count comparisons, not necessarily distinct files.
The original WiLI-2018 ZIP and some preliminary-stage external archives
were not located in the consulted locations; this audit does not claim a
new end-to-end reproduction from the raw corpus. Online availability of
external documentation links was not checked.

The one numerical display discrepancy is documented in the separate
[E05 erratum](onnx_e05_errata.md); the authoritative numerical CSV, E05
freeze and historical report are unchanged. The E06 demo server was
started from the verified synthetic bundle, served six static routes
successfully and rejected a prediction POST with HTTP 404. No model
inference was repeated in the browser. Firefox remains unvalidated.
See the [Stage 7 closure report](onnx_stage7_closure.md) and
[E06 reproduction instructions](onnx_e06_synthetic_results.md#local-demonstration-and-reproduction).

Full audit logs remain outside Git in the private temporary directory
`%TEMP%/Language-Final-Audit-31052519/` on the audit machine. The principal
files are `pytest-full.log`, `pytest-onnx.log`, `javascript-tests.log`,
`integrity.log`, `integrity-summary.json`, `documentation.log`,
`demo-smoke.log`, `e06-source-check.log` and `git-fsck.log`.
These paths are a local audit record, not a requirement for accessing the
repository or a guarantee of permanent temporary-directory retention.

**Conclusion:** the audit found no functional test failure or artifact
integrity mismatch requiring code remediation. The implementation and the
approved validation and held-out experimental scopes are ready for final
scientific reporting. At this audit boundary, quantized-model official/non-overlap evaluation had
not been performed and required separate authorization; no additional
experiment was started during that audit. See Section 8 for later evidence.

## 8. Post-audit implementation closure checks

The final reproducibility audit in Section 7 remains a historical record
at revision `07548ea`. The later [E07 results](diacritic_robustness_results.md),
[supplementary error analysis](diacritic_robustness_error_analysis.md) and
[frozen ONNX held-out results](onnx_held_out_results.md) preserve separately
authorized and audited evidence. The [browser presentation guide](browser_presentation.md)
records the UI-only follow-up and practical checks.

On 2026-12-21, the complete local Python suite was executed against HEAD
`04300f4` plus the uncommitted browser presentation implementation, using
Python 3.12.10 and the existing virtual environment, with `-B`,
`-p no:cacheprovider` and an external `--basetemp` directory. The private
E06 synthetic archive was verified by `scripts/prepare_browser_demo.py`,
which prepared 15 verified/current bundle files and 235 display names.
Node.js 24.22.0 ran both JavaScript test scripts on that bundle.

| Check | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Complete Python suite (98.57 s) | 1,770 | 0 | 17 |
| Presentation JavaScript suite | 16 | 0 | 0 |
| Frozen JavaScript preprocessing suite | 27 | 0 | 0 |

The 17 skips comprise 12 CUDA-dependent checks, three checks/modules
requiring optional ONNX/ONNX Runtime packages, one optional native
FastText check and one Windows symbolic-link permission check. `pip check`
reported no broken requirements. The presentation suite pins the approved
nine-example order and exact authored strings. The documented `--serve`
command started a local loopback server, but the restricted audit account
could not connect to it (`WinError 10013`); HTTP routes were not revalidated
in this run. The previously recorded interactive and HTTP verification
remains separate evidence. No packages, models, manifests, experimental
results or runtime assets were modified; no new real-data inference or
training was performed. No new coverage measurement was made.

Read-only integrity checks matched 729 local artifact entries across 24
selected export, publication, freeze and integrity manifests, and 17 entries
referencing intentionally external E05 and FastText archive members. An
additional 23 external archive/build/notebook identities matched their
recorded SHA-256 values; the original external WiLI-2018 ZIP matched its
published MD5 without reading the data partitions. No identity discrepancy
was found. The local documentation and notebook Markdown links resolved,
including anchors; the explicit local file references checked also resolved.
The tracked and untracked path inventory contained no missing tracked file
or prohibited model/archive/raw-data filename. These checks do not replace
an independent end-to-end rerun or constitute a security certification.
Direct GitHub access was unavailable; the local HEAD and cached `origin/main`
reference agreed, and no fetch or publishing operation was performed.
