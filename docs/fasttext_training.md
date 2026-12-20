# Stage 6.12 - Supervised FastText Implementation and Training Plan

## Scope and status

This stage implements and prepares the supervised FastText development experiments for the approved [held-out protocol](held_out_evaluation_protocol.md) and [shared evaluator specification](held_out_evaluator_spec.md). It does not select a FastText model, perform held-out inference, or modify any Transformer artifact. The approved Transformer reference remains unchanged.

The candidate plan below was fixed before any WiLI-2018 FastText training. All three candidates were subsequently trained in Kaggle CPU, after a native FastText initialization correction and successful preflight. The original source dataset and native FastText binding remain unavailable locally. Stage 6.13 audited the results and recorded the owner-approved selection of `ft_base`; see [FastText Model Selection](fasttext_model_selection.md) and the [consolidated artifacts](../results/fasttext/README.md). No held-out evaluation has been performed.

## Candidate configurations

The project uses the supervised classification API of the Python binding, with the original version pin `fasttext==0.9.3` in [requirements-fasttext.txt](../requirements-fasttext.txt). The executed experiments used a project-patched 0.9.3 native build; the exact wheel and patch fingerprints are recorded in [native_build.json](../results/fasttext/metadata/native_build.json). The original version pin alone does not identify that build. The separate optional dependency avoids modifying the existing local Transformer environment. The machine-readable [candidate file](../configs/fasttext_candidates.json) defines the following limited comparison:

| Candidate | Dimension | Learning rate | Epochs | Word n-grams | Character n-grams | Bucket | Loss | Threads | Seed |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `ft_base` | 64 | 0.3 | 25 | 1 | 2-5 | 200,000 | softmax | 1 | 42 |
| `ft_word_bigram` | 64 | 0.3 | 25 | 2 | 2-5 | 200,000 | softmax | 1 | 42 |
| `ft_larger_bucket` | 64 | 0.3 | 25 | 1 | 2-5 | 500,000 | softmax | 1 | 42 |

The base configuration is a compact starting point, not an experimentally selected optimum. The second candidate isolates the addition of word bigrams; the third isolates the larger hash bucket, which may reduce collisions at the cost of model size. The common dimension, learning rate, epoch budget and softmax loss keep the comparison small and interpretable. One CPU thread and a fixed seed limit thread-dependent training variation. No claim is made that the choices optimize accuracy or that increasing the bucket or adding bigrams improves predictive performance.

All runs explicitly set `minCount=1`, `minCountLabel=1`, `ws=5`, `neg=5`, `lrUpdateRate=100`, `t=0.0001`, `verbose=2`, and the label prefix `__label__`. No pretrained vectors, validation-based native autotuning, or external language identifier is used. The native arguments exposed by the trained model are checked against the requested hyperparameters, including the seed. A binding that does not expose or honor these settings is a preflight failure, not grounds for silently substituting another implementation. Training uses the final model after the declared epochs; no validation-driven early stopping is applied in Stage 6.12.

## Development data and input contract

Use the original WiLI-2018 release from [Zenodo](https://zenodo.org/records/841984). The original ZIP MD5 is `3dc5bd41587811ad6b0d04ae2f235f84`. The required extracted source hashes are:

| File | SHA-256 |
| --- | --- |
| `x_train.txt` | `afac7e069450ec7ac2995c7b8203ae9445404a68dbc7a66fedb0f64d3720a12e` |
| `y_train.txt` | `bd0d63a9ab19cb15594588d1bb1b43c4b1b39d7f102656a391c259ca862e0753` |
| `data/splits/train_validation_manifest.csv` | `a4cfbe2e3c1aafa20d0f10994e7b049ed21792260723f6b6a4881f3c9c06c832` |

The runner verifies the archive MD5 before extracting its exact training members, then validates the two source hashes, manifest hash and size, saved preprocessing configuration and full label-encoder fingerprints against the existing preprocessing inventory. The archive's compressed bytes are hashed for provenance only; test members are not extracted, opened, parsed or used for fitting or selection. The alternate `--data-root` mode verifies the extracted training files and records that the archive MD5 was not recomputed.

The original records are reconstructed by stable one-based IDs, joined to the fixed manifest and restored to source order. The runner requires complete source membership, exact labels, disjoint IDs, no normalized-hash groups crossing development partitions, and matching full normalized text hashes. It requires exactly 94,224 training records, 23,276 validation records and 235 labels, with all labels present in both partitions. The saved label order is reused unchanged, including `nan`. No new split or learned preprocessing mapping is fitted.

Normalize each complete source string with the existing NFC and Python whitespace policy, then slice its first 512 Unicode code points. Preserve a final boundary space; never normalize again after slicing. Escape a space-delimited token by prepending `\` if it starts with `\` or `__label__`, or equals `</s>`. Add the true label as a separate field only in the training corpus. The escaped text is transport representation, not an expanded source-text budget. Training corpus files are temporary UTF-8/LF, in source order. Validation inputs do not contain their labels. Invalid Unicode and empty normalized text cause a failure. A NUL character in the effective prefix also causes an explicit stop: upstream FastText treats it as an additional separator that could bypass the approved token-escaping policy. If it is found in the real development data, report the sample ID and obtain methodological approval before changing the transport policy. Do not silently drop, replace or skip any record.

## Validation and artifacts

The native smoke check uses only synthetic examples. It verifies the installed binding, reserved-token handling, argument readback, full per-class score retrieval, and prediction equality after a binary model save/load. Candidate runs require this check to pass before fitting. The validation adapter requests the scores for all fixed classes via list prediction, resolves exact ties by lowest saved class ID and rejects an incomplete/unknown label set, mismatched counts or nonfinite scores. It reuses the project classification metrics, including Accuracy, Macro-F1, macro precision/recall, support and the complete fixed-class confusion matrix. No held-out evaluator or Stage 6.13 selection is implemented here.

Each candidate has a new external run directory with the following files:

| Artifact | Content |
| --- | --- |
| `configuration.json` | Explicit arguments, input policy, actual runtime, candidate-file identity, Git HEAD and source hashes |
| `effective_arguments.json` | Native argument readback |
| `data_provenance.json` | Archive and source fingerprints, fixed manifest, encoder, support and length/truncation summaries, temporary corpus fingerprint |
| `label_encoder.json` | Fixed full label mapping for inference |
| `model.bin` | Native unquantized supervised model |
| `validation_predictions.csv` | Ordered ID, true and predicted ID, normalized and effective lengths; no text |
| `validation_metrics.json` | Aggregate and per-class metrics and confusion matrix |
| `summary.json` | Validation accuracy/Macro-F1, training wall time, model path, size and SHA-256 |
| `run.log` | Python progress, native training output, and any errors |
| `integrity_manifest.json` | Completed/failed status, process exit code and byte sizes/SHA-256 of retained artifacts (excluding itself) |

Timing measures only the `train_supervised` call, including native dictionary construction and optimization, not preparation, serialization, or validation. Serialized model size is the observed `.bin` size in bytes; the required external label mapping size is recorded independently. Temporary extracted/source and corpus files are not retained within the run directory on normal exit; their hashes and source archive path allow regeneration. Failure logs and partial artifacts are retained and must not be interpreted as completed runs. The CLI refuses an existing output directory and repository-internal output paths. Retain all run directories outside Git and download them before stopping the Kaggle session. Do not publish raw data, binaries or large prediction tables.

## Environment and reproducibility

Local inspection: Windows 10, Python 3.12.10, PyTorch 2.9.1+cpu, NumPy 2.5.5, pytest 9.2.0 and Unicode database 15.0.0. No `fasttext` distribution/module is installed. A download-only attempt for version 0.9.3 returned no matching distribution in the restricted environment. The existing virtual environment, requirements and lockfile were not changed. The upstream PyPI release provides a source distribution and does not provide a Windows CPython 3.12 wheel. Native compilation and actual compatibility remain unverified locally. Use Kaggle CPU for the planned training, consistent with the Linux fallback in the research plan. The actual Kaggle Python, NumPy, binding, compiler/build dependencies, hardware and versions must be recorded; do not assume they equal the prior Transformer environment.

Local validation confirmed that all four preserved manifests match their recorded SHA-256 values and byte sizes. The full development manifest has 117,500 unique IDs, 94,224 training assignments and 23,276 validation assignments; both partitions contain all 235 saved language codes, including `nan`. No normalized-hash group crosses the two partitions. The saved full label encoder and preprocessing experiment configuration match their inventory fingerprints. The original source-file hashes and archive MD5 cannot be recomputed locally because the original raw dataset is unavailable. The synthetic and regression test results are reported below; the native save/load check must pass in Kaggle before candidate training.

| Local check | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| FastText synthetic/contract suite | 52 | 1 | 0 |
| Existing regression suite | 1,641 | 13 | 0 |
| Total | 1,693 | 14 | 0 |

The new skipped check requires the actual FastText binding. The existing suite skips 12 CUDA-dependent checks and one Windows symlink check. All 265 protected paths inventoried before implementation (including the existing training exports, prior documentation, notebooks, manifests, and `.gitattributes`) retained their SHA-256 hashes. The local test counts do not constitute measured candidate accuracy or evidence of native compatibility.

The upstream Python wrapper exposes `seed` and the required supervised arguments. Its scalar prediction path uses a NumPy `copy=False` conversion that may fail with NumPy 2; the adapter uses the upstream list API instead and requires a native smoke check on the actual installed version. A single thread reduces scheduling-related variation but a fixed seed is not a guarantee of byte-identical models across platforms, library builds or hardware. Repeatability is not claimed before measurement. If the official binding cannot be built or the smoke test fails, stop and document the failure rather than automatically changing packages, candidate settings, or dependency versions.

References: [upstream Python API](https://github.com/facebookresearch/fastText/blob/main/python/README.md), [native option definitions](https://github.com/facebookresearch/fastText/blob/main/docs/options.md), [Python wrapper source](https://github.com/facebookresearch/fastText/blob/main/python/fasttext_module/fasttext/FastText.py), [PyPI release 0.9.3](https://pypi.org/project/fasttext/0.9.3/).

## Original Kaggle execution plan (historical)

The commands below describe the initial Stage 6.12 plan, not the final native-fix environment. The completed run used the executed external Kaggle notebook and the verified patched wheel. For exact build identity and compatibility requirements, consult the [Stage 6.13 selection report](fasttext_model_selection.md). Do not rerun candidate training or substitute the unpatched binding based on these historical instructions.

1. Use a fresh **CPU** Kaggle Notebook with Internet access, or attach a private copy of the original WiLI ZIP. Do not use a pretrained FastText model. After approval, transfer the reviewed Stage 6.12 code, candidate JSON, fixed manifests and preprocessing inventory to Kaggle (for example by cloning the exact subsequently published commit). Do not use the old Transformer training commit alone: it does not contain this implementation. Do not edit the academic notebooks. Set the working directory to the reviewed checkout; confirm its HEAD and file contents. The commands below are for that checkout, not for modifying the local Windows environment.

2. Record the native Kaggle environment and install only the optional FastText dependency. Inspect any installation failures or unexpected dependency changes. In Kaggle Python notebook cells:

   ```python
   import importlib.metadata as md
   import platform
   import subprocess
   import sys
   from pathlib import Path

   output = Path('/kaggle/working/stage-6.12-fasttext')
   output.mkdir(exist_ok=False)
   def capture_environment(filename):
       (output / filename).write_text(
           sys.version + '\n' + platform.platform() + '\n' +
           subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True),
           encoding='utf-8',
       )
   capture_environment('environment_before.txt')
   with (output / 'fasttext_install.log').open('w', encoding='utf-8') as log:
       subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements-fasttext.txt'],
                      stdout=log, stderr=subprocess.STDOUT, check=True)
   capture_environment('environment_after.txt')
   import fasttext
   assert md.version('fasttext') == '0.9.3'
   subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/test_fasttext_baseline.py'], check=True)
   ```

   Verify that the native save/load check specifically passed (not skipped), and review the test report before continuing. A candidate is not valid if the environment check, smoke test or provenance preflight fails.

3. Obtain the original ZIP without extracting its test members. A private attached copy is preferable if available; otherwise download the exact documented archive to external scratch:

   ```python
   import hashlib
   import urllib.request

   archive = Path('/kaggle/working/wili-2018.zip')
   urllib.request.urlretrieve(
       'https://zenodo.org/records/841984/files/wili-2018.zip?download=1', archive
   )
   with archive.open('rb') as stream:
       assert hashlib.file_digest(stream, 'md5').hexdigest() == '3dc5bd41587811ad6b0d04ae2f235f84'
   ```

   If attached privately, set `archive` to its actual path and run the same MD5 check. Do not add the archive to the experiment export. The CLI rechecks the archive and extracted training file hashes independently.

4. Only after owner approval and successful preflight, execute the three declared candidates independently. The following code is **not executed by the local implementation stage**:

   ```python
   for candidate in ('ft_base', 'ft_word_bigram', 'ft_larger_bucket'):
       subprocess.run([
           sys.executable, 'scripts/train_fasttext.py',
           '--archive', str(archive),
           '--candidate', candidate,
           '--output-dir', str(output / candidate),
       ], check=True)
   ```

   Native progress is in each run directory's `run.log`. Use a separate terminal/cell or Kaggle file viewer to inspect it if needed. If a candidate fails, inspect the log and integrity manifest; retain the partial run and do not overwrite it. A justified rerun uses a fresh directory, records the failure, and retains the same declared configuration. No automatic candidate selection follows this loop.

5. Before ending the Kaggle session, inspect `summary.json`, compare each retained file's SHA-256 and size with its `integrity_manifest.json`, and export the three candidate directories plus the before/after environment snapshots and the installation log to private storage. Exclude the raw WiLI ZIP. Check that each completed run contains exactly 23,276 validation predictions and 235 fixed-class metric entries. Present the measured validation metrics, training durations, model byte sizes and provenance for approval; selection is reserved for Stage 6.13.

## Executed native-fix environment and consolidated reproduction procedure (E03)

The historical plan above does not describe the successful native build. The initial upstream FastText 0.9.3 installation produced 52 passed and one failed native test (`RuntimeError: Encountered NaN`). The native initialization defect in `src/densematrix.cc` was corrected before candidate training, and the temporary synthetic smoke-fixture modification was reverted to the original source. No candidate setting, seed, label mapping, input budget or partition changed. The [native initialization patch](../results/fasttext/metadata/audit/native_initialization_fix.diff), [native build record](../results/fasttext/metadata/native_build.json) and [selection report](fasttext_model_selection.md) identify the original source, exact patch and successful build.

The actual CPU environment was Kaggle Linux 6.18.55+ x86_64, glibc 2.39, Python 3.13.18 (GCC 13.3.0), NumPy 2.1.3, PyTorch 2.11.0+cpu, pybind11 3.1.0, pytest 8.4.2 and Unicode database 15.1.0. The native FastText version string remained **0.9.3**, but the patched native extension differs from the upstream binary. Candidate training used one thread.

| External reference (original file) | SHA-256 |
| --- | --- |
| `Stage-6.12-FastText-Kaggle.ipynb` | `056b4b926c987546a109e387e96d9390d5a78601733f006593ee0c1359d470c9` |
| `Stage-6.12-FastText-Kaggle-Transfer.zip` | `ad6c1c3e9828c3ffc5164ff79bac741e693ea30211a1b6b5d85c6bd6ae02fe5c` |
| `fasttext-0.9.3-cp313-cp313-linux_x86_64.whl` | `1cf0c2660a087419f7a97c5ae422084d2d97529066484a2f7dc76eaf9845fc41` |
| `fasttext_pybind.cpython-313-x86_64-linux-gnu.so` within that wheel | `db8b48e3b42cdbdb7261b8a253b99704c722896257d4c218d021c504b0b8ea64` |
| `Stage-6.12-FastText-Preflight-NativeFix-Audit.zip` | `a504e3a8e8a25c2b2b8fc0d5b4b25b606f6352725c886d7763d99c1224bc073a` |

These hashes identify the original preserved files or the indicated wheel member, not the current repository or a new build. The wheel is 4,712,604 bytes. The original notebook built it using the SHA-256-verified 0.9.3 source distribution and exact retained patch, with `CC=gcc`, `CXX=g++`, and `python -m pip wheel --no-deps --no-cache-dir --wheel-dir <wheel-dir> <patched-source-dir>`. It installed the resulting wheel into an isolated target using `pip install --no-index --no-deps --target <fixed-target> <wheel>`. A fresh build has not been demonstrated to be byte-identical; reuse the verified original wheel for this reproduction rather than building or installing a generic upstream distribution.

For a separately authorized reproduction, follow this consolidated procedure based on the executed notebook:

1. Create a fresh private Kaggle CPU workspace (original root: `/kaggle/working/stage-6.12-fasttext`). Restore and verify the original transfer ZIP against the hash above and its `transfer_manifest.json`. The original notebook restored the base Git bundle at revision `9f5ceb4b5fd5dfcbbe5e917bda9868a1b5d04d06` and overlaid the exact Stage 6.12 working-tree payload (57 verified local payload files); this base revision alone did not contain the new FastText implementation. Verify the transferred source, candidate configuration, preprocessing artifacts and all four fixed manifest hashes, as recorded in [code_verification.json](../results/fasttext/metadata/audit/code_verification.json). The original project directory was `stage-6.12-fasttext/project`.

2. Use the compatible CPU runtime and install only the verified original wheel into a new isolated target. The following consolidated installation and binding check reuse the original notebook's target and import strategy. Set `wheel` to the verified wheel's actual private input path, and use the fresh workspace from step 1.

   ```python
   from pathlib import Path
   import hashlib
   import os
   import platform
   import subprocess
   import sys

   work = Path("/kaggle/working/stage-6.12-fasttext")
   project = work / "project"
   target = work / "native_fasttext_init_fixed"
   assert sys.version_info[:2] == (3, 13)
   assert platform.system() == "Linux" and platform.machine() == "x86_64"
   assert not target.exists()
   assert wheel.stat().st_size == 4712604
   with wheel.open("rb") as stream:
       assert hashlib.file_digest(stream, "sha256").hexdigest() == (
           "1cf0c2660a087419f7a97c5ae422084d2d97529066484a2f7dc76eaf9845fc41"
       )
   subprocess.run([sys.executable, "-m", "pip", "install", "--no-index",
                   "--no-deps", "--target", str(target), str(wheel)],
                  check=True)
   env = dict(os.environ, PYTHONPATH=os.pathsep.join(
       [str(target), str(project / "src")]), PYTHONDONTWRITEBYTECODE="1")
   probe = """
   import hashlib, importlib.metadata as md, sys
   from pathlib import Path
   import fasttext, fasttext_pybind
   target = Path(sys.argv[1]).resolve()
   assert md.version("fasttext") == "0.9.3"
   for module in (fasttext, fasttext_pybind):
       assert Path(module.__file__).resolve().is_relative_to(target)
   with Path(fasttext_pybind.__file__).open("rb") as stream:
       assert hashlib.file_digest(stream, "sha256").hexdigest() == (
           "db8b48e3b42cdbdb7261b8a253b99704c722896257d4c218d021c504b0b8ea64"
       )
   """
   subprocess.run([sys.executable, "-c", probe, str(target)],
                  cwd=project, env=env, check=True)
   ```

3. Reproduce the original native gate before any authorized candidate run. Use the unchanged synthetic fixture and the original notebook's full suite commands, retaining the JUnit evidence separately:

   ```python
   for perturb in ("0", "165"):
       test_env = dict(env, MALLOC_PERTURB_=perturb)
       subprocess.run([
           sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
           "--basetemp", str(work / ("pytest-native-fixed-" + perturb)),
           "--junitxml", str(work / ("native_fixed_tests_" + perturb + ".xml")),
           "tests/test_fasttext_baseline.py",
       ], cwd=project, env=test_env, check=True)
   ```

   Require 53 passed, zero failed/errors and zero skipped for each setting, including native train/predict/save/load. The original native-fix audit records 53/53 for both settings and the synthetic initialization probe recorded finite matrices with identical SHA-256 under `MALLOC_PERTURB_` values 0, 85 and 165. The original probe is available in the external operational notebook; the saved [native test gate](../results/fasttext/metadata/audit/native_fixed_test_gate.json) and native build record preserve its associated evidence. The archived results are observations of the original run, not results from this documentation update.

4. Obtain the verified original `wili-2018.zip` (MD5 `3dc5bd41587811ad6b0d04ae2f235f84`, SHA-256 `727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f`). Follow the notebook's development-only preflight: verify both archive hashes, use `extract_training_files` and `prepare_development` from `language_identification.baselines.fasttext_runner` in external scratch, verify the two training source hashes and fixed development membership, and require 94,224 training examples, 23,276 validation examples, 235 labels including `nan`. Do not extract official test sources. The original [development preflight](../results/fasttext/metadata/audit/development_preflight.json) records these checks with no real model trained or official test used.

5. Only after explicit owner authorization and successful native and development gates, use the actual command structure executed for each of the three declared candidates. The original notebook reverified the project and archive fingerprints before each run and refused existing run directories. Set `archive` to the verified WiLI ZIP path.

   ```python
   for candidate in ("ft_base", "ft_word_bigram", "ft_larger_bucket"):
       subprocess.run([
           sys.executable, "scripts/train_fasttext.py",
           "--archive", str(archive),
           "--candidate", candidate,
           "--output-dir", str(work / "runs" / candidate),
       ], cwd=project, env=env, check=True)
   ```

   The unchanged [candidate configurations](../configs/fasttext_candidates.json) use dimension 64, learning rate 0.3, 25 epochs, character n-grams 2-5, softmax, one thread and seed 42. Word n-grams/bucket are (1, 200,000), (2, 200,000) and (1, 500,000), respectively. Verify each candidate's completed integrity manifest, effective native argument readback, binding hash, aggregate validation scores, timings and model identity against the [preserved candidate evidence](../results/fasttext/README.md). Export private outputs separately. The owner-approved `ft_base` selection remains frozen; do not perform automatic reselection or held-out evaluation in this procedure.

The procedure is a consolidated reproduction guide, not a claim that a new native installation, synthetic probe, training or evaluation was run during this documentation audit. All original archives, the executed operational notebook, wheel and model binaries remain external.
