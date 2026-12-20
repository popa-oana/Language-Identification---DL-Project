# E07 - paired error analysis and untruncated sensitivity check

This post-hoc analysis uses only the saved Run001 validation predictions
and membership records from the independently audited E07 archive
(SHA-256 `1163b66ad4566313aab22c777bf5fdc01defaa9216df854249aec1226cd4539a`).
It retains the original frozen models, labels, cohort eligibility and
transformation; no inference was repeated. See the [original results and
limitations](diacritic_robustness_results.md).

## Removing the effect of original-window truncation

The additional filter is original **normalized length <= 512 Unicode
code points**, not stripped length or effective length. The filter is
applied to the same paired rows for both conditions and models. Class
eligibility is not reselected after this restriction.

| Scope | Examples | Classes | Modified |
|---|---:|---:|---:|
| Eligible | 12,056 | 120 | 10,541 |
| Changed-only | 10,541 | 120 | 10,541 |
| Eligible, untruncated | 10,016 | 120 | 8,669 |
| Changed-only, untruncated | 8,669 | 120 | 8,669 |

Accuracy and supported-class macro-F1 remain defined as in E07.
Deltas are stripped minus original percentage points.

| Scope | Model | Original Acc. (%) | Stripped Acc. (%) | Delta Acc. (pp) | Original F1 (%) | Stripped F1 (%) | Delta F1 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Eligible, untruncated | Transformer | 85.6929 | 46.5555 | -39.1374 | 86.0808 | 45.1306 | -40.9501 |
| Eligible, untruncated | FastText | 93.1310 | 88.7580 | -4.3730 | 93.5059 | 89.0280 | -4.4779 |
| Changed-only, untruncated | Transformer | 87.8879 | 42.6693 | -45.2186 | 86.7084 | 42.7920 | -43.9164 |
| Changed-only, untruncated | FastText | 94.2093 | 89.1568 | -5.0525 | 93.9218 | 89.0482 | -4.8737 |

The large Transformer decrease persists in the absence of truncation:
-43.9164 pp vs -43.7859 pp on all changed-only rows. FastText retains
higher F1 and a substantially smaller absolute decline (-4.8737 pp).
This checks whether the observed effect is confined to long/truncated
examples; it is not a causal isolation of architectural factors. The
restriction changes language supports and text composition, and the scopes
are nested rather than independent. Stripped text may still become shorter
after canonical mark removal.

## Directed confusions

Rows count true-to-predicted language errors. Each directed pair has
original and stripped counts, net change, newly introduced, resolved
and persistent errors, original/stripped rates within the true class,
and true support. An introduced error includes switches from another
wrong label as well as switches from correct to wrong. A resolved
directed error can switch to another wrong label. These are not identical
to paired correctness transitions.

On changed-only rows, the largest original Transformer confusions were
hrv -> hbs (59), bos -> hbs (54) and spa -> cbk (28); FastText's were
bos -> hrv (24), bos -> hbs (23) and cbk -> spa (21).
The highest stripped counts were gle -> gla (94), slk -> kok (70)
and szl -> pol (66) for Transformer, and csb -> pol (46),
ces -> slk (39) and bos -> hbs (29) for FastText.

| Model | Directed pair | Original errors | Stripped errors | Net increase |
|---|---|---:|---:|---:|
| Transformer | gle -> gla | 0 | 94 | 94 |
| Transformer | slk -> kok | 0 | 70 | 70 |
| Transformer | szl -> pol | 1 | 66 | 65 |
| Transformer | vol -> ido | 0 | 65 | 65 |
| Transformer | hun -> eus | 0 | 60 | 60 |
| FastText | csb -> pol | 0 | 46 | 46 |
| FastText | ces -> slk | 2 | 39 | 37 |
| FastText | csb -> szl | 0 | 24 | 24 |
| FastText | sgs -> ltg | 0 | 15 | 15 |
| FastText | gle -> gla | 3 | 16 | 13 |

In the changed-only untruncated subset, the largest Transformer increases
include gle -> gla (+70), vol -> ido (+65), szl -> pol (+57), slk -> kok
(+47) and gag -> tur (+44). For FastText they include ces -> slk (+35),
csb -> pol (+33), csb -> szl (+22), sgs -> ltg (+15) and cdo -> nan (+11).
Some errors involve closely related languages; other large shifts cannot
be explained by language relatedness alone. Loss of distinctive character
evidence is an explanatory hypothesis, not a measured internal mechanism.

![Net directed-error increases](../results/diacritic_robustness/error_analysis001/confusion_increases.png)

[PDF](../results/diacritic_robustness/error_analysis001/confusion_increases.pdf).
A shared horizontal scale supports comparison; the ten pairs are specific
to each model and ranked by net increase.

The [presentation-only F1 figure](../results/diacritic_robustness/error_analysis001/language_f1_changes_presentation.png)
([PDF](../results/diacritic_robustness/error_analysis001/language_f1_changes_presentation.pdf))
retains the original changed-only ranking and values, moving the legend
outside the plotting area. Both original archived figure files remain
unchanged.

## Reproduction and integrity

Use `scripts/analyze_diacritic_errors.py <private E07 audit ZIP> <new output directory>`.
The script verifies the archive, member inventory and paired IDs, then
computes metrics and confusion transitions from stored labels only.
See the [aggregate metrics](../results/diacritic_robustness/error_analysis001/aggregate_metrics.csv),
[per-language metrics](../results/diacritic_robustness/error_analysis001/per_language_metrics.csv),
[paired changes](../results/diacritic_robustness/error_analysis001/paired_changes.csv),
[full nonzero directed confusions](../results/diacritic_robustness/error_analysis001/directed_confusions.csv),
[top-20 rankings](../results/diacritic_robustness/error_analysis001/top20_directed.csv),
[scope summary](../results/diacritic_robustness/error_analysis001/analysis_summary.json)
and [integrity manifest](../results/diacritic_robustness/error_analysis001/integrity_manifest.json).
The archive, per-example predictions and detailed cohort membership remain
outside Git. This is supplementary descriptive analysis, not a new experiment.
