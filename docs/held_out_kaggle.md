# Stage 6.14 preparation and Kaggle procedure

## Scope

The evaluator is prepared against the [approved protocol](held_out_evaluation_protocol.md) and [specification](held_out_evaluator_spec.md). The frozen identities are recorded in [held_out_freeze_manifest.json](../results/fasttext/metadata/held_out_freeze_manifest.json). The selected models are Full Tiny seed 42, epoch 18, and supervised `ft_base` seed 42. Stage 6.14 execution requires the owner's approval. The default CLI operation verifies artifacts without opening any source data.

## Transfer

Build a new portable package from the current checkout using `python scripts/package_held_out.py --output <new-path-outside-repository>.zip`. The command verifies every archived file and prints the package SHA-256. It includes the source, tests, frozen references, fixed manifests and documentation. It excludes raw data, model binaries, the wheel, the virtual environment and Git metadata. Preserve the printed digest separately.

Attach the package, the original `Stage-6.10-Full-Tiny-Seed42-Run001.zip`, `Stage-6.12-FastText-Candidate-Audit.zip`, the verified `fasttext-0.9.3-cp313-cp313-linux_x86_64.whl` and the original `wili-2018.zip` as private Kaggle datasets. Keep the original filenames. Enable a CPU notebook with enough disk space for the archives, temporary extracted model files and outputs. The wheel requires Linux x86_64 CPython 3.13. No installation of a generic FastText build is appropriate.

## Notebook cells

### 1. Locate and verify the transfer

```python
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, zipfile

def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def locate(name):
    matches = list(Path('/kaggle/input').rglob(name))
    assert len(matches) == 1, (name, matches)
    return matches[0]

package = locate('Stage-6.14-Held-Out-Transfer.zip')
expected_package_sha256 = 'REPLACE_WITH_PRINTED_PACKAGE_SHA256'
assert sha256(package) == expected_package_sha256
work = Path('/kaggle/working/stage-6.14-preparation')
work.mkdir(exist_ok=False)
repo = work / 'project'
repo.mkdir()
with zipfile.ZipFile(package) as z:
    manifest = json.loads(z.read('transfer_manifest.json'))
    expected_names = {r['path'] for r in manifest['files']} | {'transfer_manifest.json'}
    assert len(z.namelist()) == len(expected_names) and set(z.namelist()) == expected_names
    for row in manifest['files']:
        p = (repo / row['path']).resolve()
        assert repo.resolve() in p.parents
        data = z.read(row['path'])
        assert len(data) == row['size_bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f:
            f.write(data)

transformer = locate('Stage-6.10-Full-Tiny-Seed42-Run001.zip')
fasttext_archive = locate('Stage-6.12-FastText-Candidate-Audit.zip')
wheel = locate('fasttext-0.9.3-cp313-cp313-linux_x86_64.whl')
wili = locate('wili-2018.zip')
```

Use the ZIP filename printed when packaging or rename the package to `Stage-6.14-Held-Out-Transfer.zip` before uploading. Verify the digest remains unchanged.

### 2. Verify and install the native build in an isolated target

```python
import platform, numpy
assert sys.version_info[:2] == (3, 13)
assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
assert sha256(wheel) == '1cf0c2660a087419f7a97c5ae422084d2d97529066484a2f7dc76eaf9845fc41'
target = work / 'native'
assert not target.exists()
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(target), str(wheel)], check=True)
env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(target), str(repo / 'src')]),
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           PYTHONDONTWRITEBYTECODE='1')
common = [sys.executable, str(repo / 'scripts/evaluate_held_out.py'),
          '--transformer-archive', str(transformer), '--fasttext-archive', str(fasttext_archive),
          '--wheel', str(wheel)]
subprocess.run(common + ['--require-native'], cwd=repo, env=env, check=True)
subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                'tests/test_fasttext_baseline.py', '-k', 'native_save_load_and_reserved_tokens'],
               cwd=repo, env=env, check=True)
```

The last check runs a synthetic native smoke test. Confirm it reports one passed test and zero skipped tests. Check the printed preflight result for `native_import_checked: true`. Installation uses existing dependencies. If imports fail, inspect the environment and resolve the dependency issue before proceeding. Record Python, NumPy, PyTorch and native binding versions. The verified wheel contains the documented native initialization patch.

### 3. Extract development files only

```python
assert sha256(wili) == '727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f'
data_root = work / 'wili'
data_root.mkdir(exist_ok=False)

def copy_member(archive, name, destination):
    matches = [i for i in archive.infolist() if Path(i.filename).name == name and not i.is_dir()]
    assert len(matches) == 1, name
    with archive.open(matches[0]) as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst)

with zipfile.ZipFile(wili) as z:
    for name in ('x_train.txt', 'y_train.txt'):
        copy_member(z, name, data_root / name)
```

The archive digest verifies its compressed bytes. Only the two training members are opened in this cell.

### 4. Validate both frozen adapters on the development validation split

```python
validation_output = work / 'validation-run001'
subprocess.run(common + ['--validate', '--data-root', str(data_root),
                         '--output', str(validation_output)], cwd=repo, env=env, check=True)
print((validation_output / 'validation_summary.json').read_text())
```

This verifies the original training source hashes, fixed split membership and normalized hashes, then predicts the 23,276 validation examples with each frozen model. FastText should reproduce its archived validation scores. Transformer CPU scores can differ slightly from the original CUDA run. Investigate discrepancies without changing model selection or preprocessing. This run does not read official test text.

### 5. Held-out execution after approval only

Keep this cell disabled until the owner explicitly approves execution. It extracts the two official test members only after the switch is set. Use a fresh output directory for each authorized run. A failure is recorded and requires review before any repeat.

```python
RUN_HELD_OUT = False
if RUN_HELD_OUT:
    with zipfile.ZipFile(wili) as z:
        for name in ('x_test.txt', 'y_test.txt'):
            copy_member(z, name, data_root / name)
    subprocess.run(common + ['--execute-held-out', '--data-root', str(data_root),
                             '--output', str(work / 'held-out-run001')], cwd=repo, env=env, check=True)
```

The evaluator measures CPU efficiency on the first 1,000 sorted validation IDs, then performs one prediction pass per model on the official source. The non-overlap results are derived from those same paired predictions. The output contains aggregate and per-language scores, confusion matrices and rankings, paired bootstrap differences and intervals, and a hash inventory. Preserve the full output privately with the runtime logs. The paired predictions contain IDs and labels without raw text. Do not publish the prediction table or models without reviewing the artifact distribution plan.

## Interpretation and limitations

The 2,000 paired, class-stratified bootstrap replicates use the frozen scope-specific PCG64 seeds and linear quantiles. Intervals are conditional on observed class counts and the selected models. They do not measure training-seed variation or account for dependence among related texts. The official and non-overlap scopes overlap. No held-out scores have been produced during preparation.

## Preparation evidence

The local Windows CPU run passed 327 tests and skipped one optional native FastText test because the binding is absent locally. The approved Transformer archive, checkpoint, generation identity and strict CPU state load were verified. Synthetic input passed through the loaded Transformer. The wheel and its native extension were verified by SHA-256, and the archived Kaggle native test evidence was reviewed. The Linux wheel could not be imported in the local Windows Python 3.12 environment.

The evaluator aligned all 23,276 saved FastText validation predictions with the fixed validation manifest and reproduced accuracy 0.9415707166179756 and macro-F1 0.9427522076654887. The alignment check used the same saved predictions on both sides to verify the evaluator. Actual paired model inference on the original validation texts requires the Kaggle validation cell. The raw development source was unavailable locally. No official source file was opened and no held-out run was started.

## Executed Kaggle validation preflight and original artifact identities (E01/E03)

The preparation instructions above describe the approval gates. The actual Stage 6.14 Kaggle preflight, completed before the separately authorized held-out run, is recorded in the external `Stage-6.14-Preflight-Audit.zip`. Its three members are `preflight.json`, `validation_summary.json` and `native-smoke.xml`. The archived `preflight.json` reports `status: preflight_passed`, and its embedded validation record matches the standalone validation summary exactly. Both frozen adapters executed on the fixed **23,276-example validation split**, with the original development text, fixed 235-label mapping and approved input policy. The recorded scope is `validation` and device is CPU.

| Frozen model | Samples | Accuracy (%) | Macro-F1 (%) |
| --- | ---: | ---: | ---: |
| Full Tiny Transformer, seed 42, best epoch 18 | 23,276 | 88.5333 | 88.6172 |
| Supervised FastText `ft_base`, seed 42 | 23,276 | 94.1571 | 94.2752 |

The full-precision fractions in the archived validation summary are 0.8853325313627771 and 0.8861724539053022 for Transformer, and 0.9415707166179756 and 0.9427522076654887 for FastText, respectively (Accuracy and Macro-F1). The FastText values matched the frozen validation metrics to the notebook's absolute tolerance of 1e-12. These are **validation preflight scores**, not official or non-overlap held-out results; they did not change model selection.

The notebook verified all **157 indexed transfer files** against the byte sizes and SHA-256 values in `transfer_manifest.json` (158 ZIP members including the manifest itself). It checked the native import (`native_import_checked: true`) using the verified patched wheel. The archived `native-smoke.xml` records one passed synthetic native save/load and reserved-token test, zero failures, zero errors and zero skips. The final documentation audit independently rechecked the 157 transfer member sizes and hashes, the preflight archive and its checksum sidecar, and the agreement of the two saved validation summaries without running model inference or tests.

The preflight reports `official_source_accessed: false` and `held_out_executed: false`; its native preflight also records `official_source_accessed: false`. The original WiLI ZIP was hashed in full as compressed bytes for integrity. Only `x_train.txt` and `y_train.txt` were opened as dataset members/extracted during the preflight; neither `x_test.txt` nor `y_test.txt` was opened or used for inference. Verifying the transfer fingerprint, including frozen official-test manifest references, is not accessing the original official-test text or evaluating it. These assertions apply to the **preflight only**. The preserved operational notebook also contains the subsequent explicitly authorized held-out execution and export; the [final held-out results](held_out_results.md) document that separate run.

### Original transfer and operational notebook references

The reference files remain in private external Kaggle storage (currently `D:\Kaggle`). The following SHA-256 values were computed from the actual preserved bytes during the final documentation audit:

| File or specific archive member hashed | SHA-256 |
| --- | --- |
| `Stage-6.14-Held-Out-Transfer.zip` (entire original ZIP) | `fee41d6f7be952ad37e4f2203da719e90f72f89a6ec7a39ab0911623e5af71ce` |
| `transfer_manifest.json` (uncompressed bytes of the member within that original ZIP) | `e8806929b3c09446813f81e7091cbca651153b199ae146a179854ef25af8b817` |
| `Stage-6.14-Preflight-Audit.zip` (entire original ZIP) | `519cf303dc6c3ffa46ae6d93e6dd607c4dfe0aae8e36b5be40d9191402bae350` |
| `stage-6-14-held-out-evaluation.ipynb` (entire saved operational notebook, including outputs) | `939f4ad9a6ecc0cb7a57fdf609b18f79bacaec107e88bc3f470fb5f360ce3531` |

The original transfer ZIP digest agrees with its external `.sha256` sidecar and the input fingerprint recorded in the preflight evidence and operational notebook. The manifest digest identifies the original archived member, not a new local manifest. The preflight ZIP digest agrees with its sidecar and the later authorized execution's recorded preflight fingerprint. The notebook's saved preflight export cell contains a `FileExistsError` on an existing audit ZIP; the following cell verified that existing archive and its SHA-256 successfully. The later held-out execution and export cells report success separately. This retained execution history is provenance, not an instruction to rerun the notebook.

When reusing the original transfer package, verify its specific digest above rather than the placeholder for a newly generated package in the preparation instructions. Newly packaged content (including updated documentation) can have a different digest and manifest; do not replace the original archived references. The original notebook, transfer and audit ZIPs, model binaries, dataset and individual predictions remain outside Git. No experiment was rerun for this documentation update.
