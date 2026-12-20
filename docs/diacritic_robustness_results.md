# E07 - diacritic robustness: validation results and independent audit

## Experimental scope and cohort

Run001 completed in Kaggle CPU using the previously approved
[protocol](diacritic_robustness_protocol.md). The frozen Full Tiny Transformer
(seed 42, epoch 18, PyTorch FP32) and supervised FastText `ft_base` were
evaluated on identical original/stripped pairs; there was no retraining,
model selection or official-test access. The execution used Linux x86_64,
CPython 3.13.18, Unicode 15.1.0, PyTorch 2.11.0+cpu, NumPy 2.1.3,
the corrected FastText 0.9.3 native build, one CPU thread and batch size 32.

All 23,276 validation IDs and true labels were aligned with the approved
split manifest and frozen 235-class encoder. Dominant scripts were
independently determined from the approved EDA table. The class criterion
(Latin-dominant and at least 20 effectively modified 512-code-point
prefixes) yielded 120 eligible classes and 12,056 examples. The changed-only
cohort includes 10,541 examples in the same 120 classes; 1,515 eligible
examples were unchanged. The excluded 115 classes (84 non-Latin-dominant,
31 below the threshold) contain 11,220 examples. There were 2,040 eligible
original texts exceeding the 512-code-point limit and 473 eligible prefixes
that became shorter after stripping. Original windows were not refilled.
The precise per-class exclusions and supports are in the
[cohort table](../results/diacritic_robustness/run001/cohort_by_language.csv).

The [local cohort audit](diacritic_robustness_cohort_audit.md), Kaggle
preflight and inference run agree; the portable membership table is
byte-identical across all three, with SHA-256
`57b8631b636bf7937e0c968246d874a7e10a4fa5ceeb6bb8cba6e159dddff234`.
The class CSVs also match byte-for-byte; the local summary JSON differs only
in CRLF versus LF serialization and has identical parsed content.

## Global results

Accuracy and macro-F1 over the supported true classes are percentages;
changes are stripped minus original in percentage points (pp).
All predictions remain unrestricted over the 235 labels. The
[aggregate CSV](../results/diacritic_robustness/run001/aggregate_metrics.csv)
also reports the fixed-235 macro-F1 (absent classes contribute zero), which
is not interchangeable with supported-class macro-F1. Values below are
rounded from the archived full-precision values.

| Cohort | Model | Original Acc. (%) | Stripped Acc. (%) | Delta Acc. (pp) | Original F1 (%) | Stripped F1 (%) | Delta F1 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Eligible (12,056) | Transformer | 86.4300 | 47.6526 | -38.7774 | 87.1665 | 46.1010 | -41.0655 |
| Eligible (12,056) | FastText | 93.5883 | 89.4409 | -4.1473 | 94.1368 | 89.8018 | -4.3349 |
| Changed-only (10,541) | Transformer | 88.4356 | 44.0850 | -44.3506 | 87.7516 | 43.9657 | -43.7859 |
| Changed-only (10,541) | FastText | 94.5546 | 89.8112 | -4.7434 | 94.4833 | 89.7871 | -4.6961 |

FastText retained substantially higher predictive performance under this
specific perturbation in both cohorts. On the changed-only cohort, its
accuracy decline was 4.7434 pp compared with 44.3506 pp for the Transformer.
Including unchanged inputs reduces the observed aggregate decline. These
are paired descriptive measurements, not claims of statistical significance.

![Eligible validation metrics](../results/diacritic_robustness/run001/eligible_metrics.png)

[Vector PDF](../results/diacritic_robustness/run001/eligible_metrics.pdf)

![Changed-only validation metrics](../results/diacritic_robustness/run001/changed_only_metrics.png)

[Vector PDF](../results/diacritic_robustness/run001/changed_only_metrics.pdf)

## Paired correctness and language-level effects

| Cohort | Model | Both correct | Original only | Stripped only | Both wrong |
|---|---|---:|---:|---:|---:|
| Eligible | Transformer | 5,592 | 4,828 | 153 | 1,483 |
| Eligible | FastText | 10,750 | 533 | 33 | 740 |
| Changed-only | Transformer | 4,494 | 4,828 | 153 | 1,066 |
| Changed-only | FastText | 9,434 | 533 | 33 | 541 |

No prediction differed between original and stripped for either model among
the 1,515 unchanged inputs. In each scope, the accuracy delta equals
100 times (stripped-only minus original-only) divided by the cohort size.
[Paired CSV](../results/diacritic_robustness/run001/paired_changes.csv).

For the changed-only cohort, Transformer F1 declined in 117 classes,
was unchanged in one and increased in two. FastText F1 declined in 104,
was unchanged in seven and increased in nine. Selected measured changes
are shown below (language codes follow the frozen encoder):

| Model | Language | Modified support | F1 change (pp) |
|---|---|---:|---:|
| Transformer | vie | 105 | -100.00 |
| Transformer | gle | 111 | -99.10 |
| Transformer | sgs | 110 | -99.10 |
| Transformer | cdo | 90 | -97.80 |
| Transformer | ces | 88 | -97.70 |
| Transformer | ron | 102 | -96.19 |
| FastText | csb | 98 | -60.23 |
| FastText | ces | 88 | -46.62 |
| FastText | sgs | 110 | -32.53 |
| FastText | nan | 94 | -22.09 |
| FastText | pol | 95 | -20.96 |
| FastText | ron | 102 | -2.06 |

For Romanian (ron), the Transformer F1 changes from 96.1905% to 0%
and FastText from 97.5369% to 95.4774% on the 102 changed examples.
The results are heterogeneous even within the Latin-dominant cohort.
The [full per-language CSV](../results/diacritic_robustness/run001/per_language_metrics.csv)
contains support, modified count, original/stripped precision, recall and F1,
plus recall/F1 deltas for each model and cohort. Recall equals accuracy
conditional on the true language.

![Fifteen largest observed F1 decreases](../results/diacritic_robustness/run001/language_f1_changes.png)

[Vector PDF](../results/diacritic_robustness/run001/language_f1_changes.pdf).
The figure ranks classes by the more negative of the two model-specific
F1 deltas, breaking ties by language code; it is not the top 15 for each
model independently. The six archived figure files were retained
byte-for-byte, opened as PNGs and rendered as PDFs. Global annotations
match the independently recalculated scores at two decimal places; the
language ordering and bars agree with the recalculated deltas. The legend
partially overlays the first bar in the historical language figure but
does not obscure its language label or scale.

## Interpretation and limitations

A possible explanation is that the character Transformer learned strong
associations with marked characters, whereas the FastText subword
representation retains more useful features after mark removal. This is
a hypothesis; E07 does not isolate a causal architectural mechanism or
measure internal feature reliance. The two frozen models differ in
architecture, parameterization and training procedures.

The cohort is selected on validation eligibility and is not representative
of all 235 languages or arbitrary real-world texts. Non-Latin-dominant
classes and low-change classes are excluded; their robustness is unknown.
The Unicode rule removes only canonical nonspacing marks associated with
Latin letter bases, not all visually marked characters or linguistic
diacritics. Removed marks may distinguish words or languages. Same-window
truncation avoids adding context but can split combining sequences and
produce shorter effective inputs. The two scopes share examples and are
not independent samples. No confidence interval, hypothesis test,
retraining, held-out robustness evaluation or deployment-policy change
was performed. The results should not be extrapolated to quantized
browser variants.

## Audit and reproduction (without inference)

The private source archive `Stage-E07-Run001-Audit.zip` and sidecar remain
outside the repository in `D:\Kaggle`. The independently computed SHA-256
equals the user-approved digest and sidecar:

`1163b66ad4566313aab22c777bf5fdc01defaa9216df854249aec1226cd4539a`

The audit verified ZIP CRC, exact manifest coverage (23 indexed members
plus the manifest), 13 run artifacts, three preflight artifacts and all
175 transferred files against the local source revision. The saved
notebook's five code cells match the corrected operational notebook;
preflight output confirms the exact training-member, model-member,
transfer manifest and native wheel hashes. The Kaggle runner explicitly
records verified extracted inputs, rather than claiming the original ZIPs
were hashed inside the notebook. The original source archive was verified
before transfer, as documented in the cohort audit. During this integration,
both external model archives, their frozen members and the external native
wheel were rehashed without deserializing them. No raw WiLI input was
opened. The corrected wheel SHA-256 is
`1cf0c2660a087419f7a97c5ae422084d2d97529066484a2f7dc76eaf9845fc41`
and the loaded binding SHA-256 is
`db8b48e3b42cdbdb7261b8a253b99704c722896257d4c218d021c504b0b8ea64`.

The independent counter-based audit recalculated every numeric field in
8 aggregate rows, 480 per-language rows and 4 paired rows from the saved
predictions, at absolute tolerance 1e-12. It checked the original IDs,
label alignment, eligibility, support, prefix lengths and membership
fingerprints against the approved validation metadata, without model
imports or inference. Both Kaggle and the local environment passed all
38 targeted synthetic tests (E07, E04, held-out evaluator). Three additional
synthetic audit-script tests passed locally, giving 41 passed, zero failed,
skipped or errors for the targeted integration suite. Use a new external
output directory to repeat this audit only:

```powershell
& .\.venv\Scripts\python.exe -B scripts/audit_diacritic_robustness.py `
  D:\Kaggle\Stage-E07-Run001-Audit.zip `
  "$env:TEMP\E07-independent-audit" --external-inputs D:\Kaggle
```

Omit `--external-inputs` if the external model archives, wheel or executed
notebook are unavailable; the archived provenance is still checked but
those specific external checks are not performed. The audit exports only
the allowlisted aggregate files, original figures and integrity records.
Do not place the private ZIP, executed notebook outputs, paired predictions,
membership rows or raw source texts in Git.

Integrated audit records:
[summary](../results/diacritic_robustness/run001/independent_audit.json),
[publication inventory](../results/diacritic_robustness/run001/integrity_manifest.json),
[run manifest](../results/diacritic_robustness/run001/source_run_manifest.json),
[preflight manifest](../results/diacritic_robustness/run001/source_preflight_manifest.json),
[source audit manifest](../results/diacritic_robustness/run001/source_audit_manifest.json),
[transfer manifest](../results/diacritic_robustness/run001/source_transfer_manifest.json).
The source inventories retain file-level digest references to private
artifacts, not individual records. E07 integration is complete and awaits
owner approval; the scientific report and presentation are not started.
