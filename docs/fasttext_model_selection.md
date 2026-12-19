# Stage 6.13 - FastText Model Selection and Documentation

## Scope and evidence

Stage 6.12 completed the three approved supervised FastText candidates on the Kaggle CPU runtime. Stage 6.13 independently audits the preserved artifacts, consolidates the numerical evidence and records the owner's approval of `ft_base`. It does not retrain any model, deserialize the candidate binaries, run inference, or evaluate the official test or non-overlap test sets. The approved Full Tiny, seed 42 Transformer reference is unchanged.

The [Stage 6.12 plan](fasttext_training.md), [held-out protocol](held_out_evaluation_protocol.md) and [shared evaluator specification](held_out_evaluator_spec.md) remain the methodological references. Candidate training used the fixed 94,224 training and 23,276 validation examples, all 235 labels, NFC normalization, Python whitespace standardization and the same 512 Unicode-code-point input budget. There was no pretrained model or external training corpus. Stable source IDs, split membership and class order were preserved. No normalized-hash group crosses the development partitions.

## Executed configurations and validation results

All three candidates used dimension 64, learning rate 0.3, 25 epochs, character n-grams 2–5, softmax loss, one CPU thread and seed 42. The word n-gram and bucket settings are the only candidate-specific differences. The archived configurations and native argument readbacks record additional fixed options.

| Candidate | Word n-grams | Bucket | Accuracy (%) | Macro-F1 (%) | Training (s) | Model (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ft_base` (selected)** | 1 | 200,000 | **94.1571** | **94.2752** | 464.58 | **446,658,875** |
| `ft_word_bigram` | 2 | 200,000 | 94.0797 | 94.1997 | 454.46 | 446,658,875 |
| `ft_larger_bucket` | 1 | 500,000 | 94.0754 | 94.1780 | 466.87 | 523,458,875 |

Accuracy was independently reproduced from 21,916, 21,898 and 21,897 correct predictions, respectively, out of 23,276 validation examples per candidate. Full-precision aggregate metrics, per-language metrics, timings and model sizes are available in the [candidate table](../results/fasttext/tables/candidate_summary.csv), [per-language table](../results/fasttext/tables/per_language_validation.csv) and original run metrics. Training time is the recorded training wall-clock duration, not inference latency. The binary sizes exclude the fixed label mapping (2,655 bytes), which is required for inference and must be included separately in subsequent size reporting. The selected binary plus this mapping total 446,661,530 bytes; no compression or quantization is claimed.

## Selection decision

The owner approved `ft_base` on validation evidence. It has the highest observed macro-F1 and shares the smallest serialized binary size with `ft_word_bigram`. Its macro-F1 advantage is 0.0756 percentage points over the bigram candidate and 0.0973 percentage points over the larger-bucket candidate. The larger bucket increases the serialized size by 76,800,000 bytes without improving observed validation macro-F1. The bigram candidate is faster in the recorded training run, but training time is not the selection criterion.

These differences are small. Each candidate was evaluated on one fixed validation partition with one seed, and no significance test, confidence interval for the candidate differences, or FastText seed-stability study was performed. The observed ordering does not establish a statistically significant advantage, a global hyperparameter optimum, or a predictive or speed advantage over the Transformer on held-out data.

The [selection record](../results/fasttext/metadata/selected_model.json) identifies the exact selected artifact:

- Archive: `Stage-6.12-FastText-Candidate-Audit.zip` (external Kaggle artifact storage).
- Member: `runs/ft_base/model.bin`.
- Size: 446,658,875 bytes; SHA-256: `e24f3d11a2d777b8f592640a5191c014a4aeea2c2be2b2cf1b81783e8f813b19`.
- Required [full label encoder](../results/preprocessing/full/label_encoder.json): 2,655 bytes; SHA-256: `1151aa3ef3055738cb6bc8502cd63e72e8cec4fed583c354d910cf6eaa0fa30c`.

The two unselected candidate binaries remain preserved externally. Their sizes and complete hashes are in the [model inventory](../results/fasttext/tables/model_inventory.csv).

## Native FastText build and reproducibility

The actual experiments used a project-patched native build of FastText **0.9.3**, not an unmodified upstream install. The initial native synthetic suite recorded 52 passed and one failed (`RuntimeError: Encountered NaN`). Investigation identified incomplete native matrix initialization in `src/densematrix.cc`: `uniformThread` divides the matrix into ten blocks, but the original single-thread path initializes only block zero, and the original block boundaries omit the final remainder. The original multi-thread scheduling also depends on the thread count rather than ensuring coverage of all ten blocks.

The retained [native patch](../results/fasttext/metadata/audit/native_initialization_fix.diff) assigns every block to up to ten workers, initializes all ten sequentially for one worker and includes the final remainder in block nine. The block-indexed RNG and seed are retained. The candidate hyperparameters, input policy, partition, label mapping and seed were not changed. A temporary enlargement of the synthetic smoke fixture was reverted before candidate training; the archived smoke-restore and source verification records establish the restoration. It was not an experimental configuration change.

The corrected initialization probe produced finite matrices with identical SHA-256 digests under `MALLOC_PERTURB_` values 0, 85 and 165. The archived native test suites each passed all 53 tests under perturbation values 0 and 165; the final archived synthetic suite also passed 53/53. This is native preflight evidence for the recorded build, not a general guarantee of reproducibility across environments.

| Build identity | SHA-256 |
| --- | --- |
| Original 0.9.3 source distribution | `eb03f2ef6340c6ac9e4398a30026f05471da99381b307aafe2f56e4cd26baaef` |
| Original `src/densematrix.cc` | `e5692b0e0c49dc81022ea31bec42b5ab100e8376d5a57f5ef15b71ebc4ec32cb` |
| Native patch | `dc1ad1c1c4db59a7a03c8b9125803c4b9925891f41d2996eb2ca9a2ba5c914ea` |
| Patched `src/densematrix.cc` | `739b75cdd9da14707e4df80deb82f1aee1e095b1b4a853626dc70ed126f562c9` |
| `fasttext-0.9.3-cp313-cp313-linux_x86_64.whl` | `1cf0c2660a087419f7a97c5ae422084d2d97529066484a2f7dc76eaf9845fc41` |
| Patched native `.so` | `db8b48e3b42cdbdb7261b8a253b99704c722896257d4c218d021c504b0b8ea64` |

The wheel is 4,712,604 bytes and the native extension is 14,652,032 bytes. Its tag is `cp313-cp313-linux_x86_64`; it is not a Windows wheel. All three archived candidate configurations report the patched extension hash. The initial upstream binding reports a different hash and is not the candidate build. The [native build record](../results/fasttext/metadata/native_build.json) retains the complete provenance, test-gate and probe fingerprints. The wheel remains outside Git; the exact patch and supporting evidence are retained in the repository.

The actual candidate environment was Kaggle CPU, Linux 6.18.55+ x86_64 with glibc 2.39, Python 3.13.18 (GCC 13.3.0), Intel Xeon CPU at 2.20 GHz with four logical CPUs, NumPy 2.1.3, PyTorch 2.11.0+cpu, pybind11 3.1.0, pytest 8.4.2 and Unicode database 15.1.0. Training explicitly used one thread. NumPy and pytest were below the declared project minima; successful tests establish compatibility with the actual versions, not compliance with all declared dependency minima.

For subsequent authorized use, retain the exact external wheel, verify its byte size and SHA-256 before installation in a compatible isolated Linux CPython 3.13 environment, then check the imported native binding hash and rerun the synthetic native gate. Do not silently substitute a generic `fasttext==0.9.3` build. Rebuilding requires the verified source distribution, exact patch and recorded build environment; a byte-identical fresh rebuild has not been demonstrated. See also [Computational Environment](computational_environment.md). Stage 6.13 did not install or build FastText locally.

## Independent integrity and numerical verification

The full, compact and native-fix preflight archives were independently streamed and their external SHA-256 sidecars checked. Every indexed member was verified for size and SHA-256; the three exclusions in the compact audit are the model binaries, verified separately against the full archive. All three per-run manifests and the wheel's hashed `RECORD` members were verified. No model was extracted or deserialized. The archived transfer inventory matched 57 local payload files before documentation changes; each candidate matched all 38 recorded implementation source files. Earlier approved manifests and Transformer results were retained unchanged. The final protected-file audit verified 249/249 Transformer training artifacts byte-for-byte; 303/308 protected paths were unchanged, with the remaining five being the scoped documentation and artifact-attribute updates. The [local validation record](../results/fasttext/metadata/local_validation.json) records these checks and the regression test result.

Independent recalculation from the saved validation predictions checked 69,828 ordered records against the fixed manifest and class IDs, 165,675 confusion matrix cells and 705 per-language metric rows. Accuracy, macro-F1, macro precision/recall and weighted F1 matched the archived values. The checks are recorded in [independent_audit.json](../results/fasttext/metadata/independent_audit.json). The local raw WiLI-2018 files were unavailable; the archived Kaggle source hashes and development provenance matched the preserved references, rather than representing a new local raw-file verification. The official-test manifest fingerprints were preserved for future preflight without opening official test text or running test inference.

The Stage 6.13 Windows CPU regression run used the existing local virtual environment and checked the FastText baseline, repository manifests, metrics, labels and normalization: **315 passed, 1 skipped** in 18.23 s. The optional native FastText binding test was skipped because the binding is not installed locally. This complements, rather than replaces, the archived Kaggle native test evidence.

## Selection freeze and next stage boundary

The [freeze manifest](../results/fasttext/metadata/held_out_freeze_manifest.json) records both approved model identities, selection criteria, external artifact fingerprints, required preprocessing and label mapping fingerprints, fixed split identities, code provenance and the input, metric and bootstrap policies of Stage 6.11. It is a selection-stage snapshot; the actual held-out evaluator implementation, runtime and preflight checks remain pending. The archive members must be verified before subsequent use. No held-out execution is authorized by this record.

The [consolidated artifact inventory](../results/fasttext/README.md) provides the repository and external storage layout. Stage 6.13 ends at the recorded selection. Held-out inference, comparative assessment and deployment analyses are deferred to their approved stages.
