# E07 - private Kaggle CPU execution

The [approved protocol](diacritic_robustness_protocol.md) and
[local cohort audit](diacritic_robustness_cohort_audit.md) precede inference.
The Windows environment cannot import the frozen Linux CPython 3.13 FastText
wheel. No installation or alternative native build is authorized.

## Transfer

Create a new external ZIP using:

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -B scripts/package_diacritic_robustness.py "$env:TEMP\Stage-E07-Transfer.zip"
```

The corrected revision 002 transfer (175 indexed files plus the manifest)
is identified by SHA-256
`62e7e7613bef72f548eec2a72e14a006950938b02e57afea72a9b3cde37770f8`.
Its internal `transfer_manifest.json` has SHA-256
`7e09b0c5a6d6017b0b82c72781e7f348cb5560d3e15809ccee901e521b210069`.
The corresponding [operational notebook](../scripts/kaggle/Stage-E07-Kaggle.ipynb)
has SHA-256 `1365b57eb40365fcaa994567a88802a6c08e89b8714c18c95542a14b2262e1f0`.
A freshly generated ZIP may have different ZIP data and manifest hashes;
use the audited ZIP with this exact notebook.

Revision 001 omitted `configs/text_length_e04.json` and
`scripts/evaluate_text_length.py`, which the unchanged E04 synthetic tests
read directly. Revision 002 adds both files and explicitly indexes the
three test modules and their project configuration. All 175 indexed
files were verified byte-for-byte against the repository and extracted
into a new external directory. The three historical test modules were
unchanged. The full targeted preflight passed **38/38 tests** from the
clean extraction (Windows CPython 3.12.10, PyTorch 2.9.1+cpu,
NumPy 2.5.5, pytest 9.2.0); 25 project modules were loaded only from the
extraction, and 76 indexed files were opened including the freeze
metadata. No raw dataset or real model was read. The Linux native wheel
check remains a separate required Kaggle preflight step.

In Kaggle, create a **private** dataset named Stage-E07-Transfer-Rev002
from the corrected audited ZIP. Detach the earlier Stage-E07-Transfer
dataset. Attach this new dataset and the existing private
Stage-6.14-Inputs dataset (owner-confirmed private visibility in the UI)
to a new private notebook imported from the operational notebook.
Use CPU, Internet off and a fresh Linux x86_64 CPython 3.13 session.
The older dataset contains the extracted original WiLI and model archives
and the exact wheel. Kaggle automatically unpacks ZIP uploads.
The original archive MD5/SHA-256 and frozen model archives were verified
locally; in Kaggle verify the exact extracted training members and frozen
checkpoint/model member SHA-256. Do not recreate archives or access any
official test source. Only original training members and validation rows
are loaded. The source transfer includes approved split-manifest hashes
for freeze verification, not raw test texts.

## Notebook cells

1. Check Python, platform, dependency availability, verify transfer manifest,
   training-member hashes, model-member hashes, and the patched wheel.
2. Verify all 175 transferred files, extract the patched wheel into an
   isolated import directory without installing packages, verify the loaded
   native build, and run the targeted synthetic tests.
3. Reconstruct the fixed validation cohort without inference. Require
   complete equality to the local summary, including membership SHA-256
   `57b8631b636bf7937e0c968246d874a7e10a4fa5ceeb6bb8cba6e159dddff234`.
4. Execute the owner-authorized paired E07 experiment on validation only.
   The inference command rechecks the cohort hash before loading models.
5. Verify the run manifest and export `Stage-E07-Run001-Audit.zip` and
   `Stage-E07-Run001-Audit.zip.sha256`. Download both to private external
   storage, e.g. `D:\Kaggle`; do not commit per-example predictions.

Stop at any checksum, version, native binding or cohort mismatch. No
dependency installation, retraining or official test evaluation is allowed.
Run001 completed with the corrected revision 002 notebook and passed the
native check and all 38 targeted synthetic tests. The resulting archive has
since been verified independently; see the
[results and integration audit](diacritic_robustness_results.md).
The following repair-verification instructions are retained as historical
reproduction guidance, not a request to repeat inference.

For transfer repair verification, execute only the first two code cells
in a fresh session. Stop before the cohort and inference cells; do not
use Run All for this verification.
