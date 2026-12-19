# Stage 6.16 preparation - E04 Kaggle CPU procedure

This procedure was used for the approved Kaggle validation Run 001. See the [results](text_length_results.md). Preparation alone does not authorize another run. Audit the saved archive with the analysis script without repeating inference.
Use a new private Kaggle CPU notebook, Linux x86_64 CPython 3.13, the same patched FastText wheel, and existing dependencies.
Local Windows CPython 3.12.10 cannot import that wheel, and the raw development dataset was not located locally.
Do not install an alternative FastText build or change local dependencies. If the Kaggle runtime fails compatibility checks,
record the discrepancy and stop for review. Keep raw data, model binaries, per-ID membership/prediction files and packages private.

## 1. Package and attach inputs

From the repository root, build a new transfer (or use the verified package prepared for this stage):

```powershell
.\.venv\Scripts\python.exe scripts/package_text_length.py --output "$env:TEMP\Stage-6.16-E04-Transfer.zip"
```

Attach the ZIP and its `.sha256` sidecar, `Stage-6.10-Full-Tiny-Seed42-Run001.zip`,
`Stage-6.12-FastText-Candidate-Audit.zip`, `fasttext-0.9.3-cp313-cp313-linux_x86_64.whl`, and the original
`wili-2018.zip` as private Kaggle datasets. Reuse the original dataset attached for Stage 6.14 or retrieve the
original archive from its documented source (WiLI-2018, Zenodo record 841984) separately, verify its digest and attach it.
Do not extract any official test members. The transfer includes the fixed manifests for freeze verification but no raw texts,
model binaries, held-out predictions or held-out result directories.

## 2. Cell 1 - verify transfer and locate inputs

```python
from pathlib import Path
import hashlib, json, os, platform, shutil, subprocess, sys, zipfile

def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def locate(name):
    matches = list(Path('/kaggle/input').rglob(name))
    assert len(matches) == 1, (name, matches)
    return matches[0]

package = locate('Stage-6.16-E04-Transfer.zip')
expected = locate(package.name + '.sha256').read_text().split()[0]
# Independently compare expected with the digest in the local preparation report.
assert sha256(package) == expected
work = Path('/kaggle/working/stage-6.16-e04')
work.mkdir(exist_ok=False)
repo = work / 'project'
repo.mkdir()
with zipfile.ZipFile(package) as z:
    index = json.loads(z.read('transfer_manifest.json'))
    assert index['experiment'] == 'E04'
    names = {r['path'] for r in index['files']} | {'transfer_manifest.json'}
    assert len(z.namelist()) == len(names) and set(z.namelist()) == names
    for r in index['files']:
        dest = (repo / r['path']).resolve()
        assert repo.resolve() in dest.parents
        data = z.read(r['path'])
        assert len(data) == r['size_bytes'] and hashlib.sha256(data).hexdigest() == r['sha256']
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            f.write(data)
transformer = locate('Stage-6.10-Full-Tiny-Seed42-Run001.zip')
fasttext_archive = locate('Stage-6.12-FastText-Candidate-Audit.zip')
wheel = locate('fasttext-0.9.3-cp313-cp313-linux_x86_64.whl')
```

## 3. Cell 2 - isolated native install and metadata preflight

```python
import numpy, torch
assert sys.version_info[:2] == (3, 13)
assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
assert sha256(wheel) == '1cf0c2660a087419f7a97c5ae422084d2d97529066484a2f7dc76eaf9845fc41'
print(sys.version, platform.platform(), numpy.__version__, torch.__version__)
target = work / 'native'
assert not target.exists()
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                '--target', str(target), str(wheel)], check=True)
env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(target), str(repo / 'src')]),
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           PYTHONDONTWRITEBYTECODE='1')
common = [sys.executable, str(repo / 'scripts/evaluate_text_length.py'),
          '--transformer-archive', str(transformer), '--fasttext-archive', str(fasttext_archive),
          '--wheel', str(wheel), '--require-native']
subprocess.run(common, cwd=repo, env=env, check=True)
subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                'tests/test_text_length.py', 'tests/test_held_out_evaluation.py'],
               cwd=repo, env=env, check=True)
```

Check that `native_import_checked` is true and both source-access flags are false. This checks the verified imported
native extension and Python wrapper bytes. E04 synthetic tests use fake adapters, not trained weights or real data.
For optional native API confirmation, use a synthetic training/predict/save/load smoke test only if separately authorized;
no training is required by E04. Any test failure or native mismatch blocks further execution.

## 4. Cell 3 - development cohort audit after approval only

```python
RUN_COHORT_AUDIT = False  # Enable only after the owner authorizes validation data inspection.
if RUN_COHORT_AUDIT:
    wili = locate('wili-2018.zip')
    assert sha256(wili) == '727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f'
    data = work / 'wili-development'
    data.mkdir(exist_ok=False)
    with zipfile.ZipFile(wili) as z:
        for name in ('x_train.txt', 'y_train.txt'):
            matches = [i for i in z.infolist() if Path(i.filename).name == name and not i.is_dir()]
            assert len(matches) == 1
            with z.open(matches[0]) as src, (data / name).open('xb') as dst:
                shutil.copyfileobj(src, dst)
    audit = work / 'cohort-audit001'
    subprocess.run(common + ['--inspect-validation', '--data-root', str(data), '--output', str(audit)],
                   cwd=repo, env=env, check=True)
    print((audit / 'cohort_summary.json').read_text())
```

Review and preserve the cohort audit before inference. The archive digest verifies compressed bytes; only original
training members are opened. The runner verifies development source and split hashes and selects the existing validation set.
This command does not load either model or perform inference. Check 23,276 source rows, 235 labels, word-script
exclusions of 5,087 records/52 classes before length filtering, and the exhaustive final class/script/sample counts.
If transport or eligibility validation fails, stop rather than silently alter the cohort.

## 5. Cell 4 - run validation prefix experiments after explicit approval

```python
RUN_E04 = False  # Enable only when the owner approves experimental execution and the cohort audit.
if RUN_E04:
    audit = work / 'cohort-audit001'
    data = work / 'wili-development'
    assert (audit / 'run_manifest.json').is_file()
    run = work / 'validation-e04-run001'
    log = work / 'validation-e04-run001.log'
    with log.open('x') as stream:
        subprocess.run(common + ['--execute-validation', '--data-root', str(data),
                                 '--cohort-audit', str(audit), '--output', str(run)],
                       cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print((run / 'cohort_summary.json').read_text())
```

The runner checks that the cohort audit reproduces byte-for-byte, verifies and temporarily extracts only the two frozen model
members, then executes six word conditions and six character conditions. No model is retrained. The log gives runtime progress;
this CPU job may take significant time depending on cohort sizes and runtime resources. No timing threshold or GPU fallback
is preapproved. Do not retry a failed run automatically or reuse its output directory.

## 6. Cell 5 - verify and export audit evidence

```python
EXPORT_E04 = False  # Enable for an explicitly authorized successful run.
if EXPORT_E04:
    audit = work / 'cohort-audit001'
    run = work / 'validation-e04-run001'
    for folder in (audit, run):
        manifest = json.loads((folder / 'run_manifest.json').read_text())
        assert manifest['provenance']['scope'] == 'validation'
        assert manifest['provenance']['official_source_accessed'] is False
        for row in manifest['artifacts']:
            p = folder / row['path']
            assert p.stat().st_size == row['size_bytes'] and sha256(p) == row['sha256']
    assert json.loads((run / 'run_manifest.json').read_text())['provenance']['execution'] == 'inference'
    export = work / 'Stage-6.16-E04-Run001-Audit.zip'
    with zipfile.ZipFile(export, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for folder in (audit, run):
            for p in sorted(folder.rglob('*')):
                if p.is_file():
                    z.write(p, p.relative_to(work).as_posix())
        z.write(work / 'validation-e04-run001.log', 'validation-e04-run001.log')
    export.with_suffix('.zip.sha256').write_text(f'{sha256(export)}  {export.name}\n')
    print(export, sha256(export))
```

Download the private audit ZIP and checksum. Do not publish individual predictions or raw source data. Review cohort counts,
paired metrics, scripts and integrity before integrating compact numerical outputs in the repository. No E05 work is authorized.
