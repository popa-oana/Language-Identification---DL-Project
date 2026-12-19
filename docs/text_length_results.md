# Stage 6.16 — E04 Text Length Sensitivity Results

## 1. Scope and evidence

Run 001 evaluates the frozen Full Tiny Transformer (seed 42, best epoch 18) and supervised FastText `ft_base`
on the fixed WiLI-2018 validation split. The models receive the same normalized prefixes in the same order.
No training or official-test access was reported by the Kaggle run. This report was computed from its saved
predictions without loading either model for inference. The [approved protocol](text_length_protocol.md) defines
the cohorts, preprocessing and reference conditions.

The original `Stage-6.16-E04-Run001-Audit.zip` remains outside Git. Its SHA-256 is
`a099ca4a8bd632e16dc3286b2b52dc86526052bf9a4ff13e6370fd79414391c7`.
The nested approved cohort archive has SHA-256
`e631dab148d9efedda3a7eb0d0b4662359010cc77e56f6225cee3b6fd315e768`.
Individual predictions and cohort membership remain in that private archive. The
[aggregate exports](../results/text_length/e04/run001/) include the source manifests and integrity inventory.

| Cohort | Eligible examples | Supported classes | Excluded examples |
|---|---:|---:|---:|
| Whitespace units | 7,140 | 182 | 16,136 |
| Unicode code points | 16,546 | 235 | 6,730 |

Of 23,276 validation examples, the word cohort excludes 5,087 for script, 11,046 for fewer than 50 units and
three for exceeding the 512-point budget at 50 units. The character cohort excludes 6,730 sources shorter than
200 points. Word eligibility covers 150 Latin, 31 Cyrillic and one Greek class. Character eligibility includes
all 235 classes. Each experiment uses one fixed cohort across all six lengths and both models.

## 2. Global results

Values are percentages. Macro scores average over classes with positive true support in the cohort. The
fixed-235-class versions, effective lengths and paired correctness counts are in the exported tables.
Predictions to unsupported classes remain errors.

### Whitespace-delimited units

| Units | Transformer accuracy | F1 | Precision | Recall | FastText accuracy | F1 | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.78 | 6.33 | 14.98 | 6.61 | 2.20 | 3.79 | 17.25 | 2.75 |
| 3 | 17.21 | 18.89 | 35.76 | 19.66 | 27.00 | 30.71 | 43.51 | 29.49 |
| 5 | 27.82 | 30.00 | 45.16 | 31.27 | 50.69 | 52.80 | 57.71 | 53.50 |
| 10 | 49.94 | 51.50 | 60.27 | 53.66 | 76.13 | 77.09 | 77.54 | 78.39 |
| 20 | 74.33 | 75.15 | 76.29 | 76.86 | 89.26 | 89.61 | 89.56 | 90.10 |
| 50 | 88.47 | 88.96 | 89.94 | 88.90 | 95.14 | 95.31 | 95.76 | 95.08 |

### Unicode code points

| Points | Transformer accuracy | F1 | Precision | Recall | FastText accuracy | F1 | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 18.90 | 19.48 | 32.44 | 18.94 | 8.68 | 10.92 | 29.17 | 9.27 |
| 25 | 32.01 | 31.49 | 48.40 | 32.87 | 43.99 | 46.19 | 54.75 | 44.64 |
| 50 | 51.00 | 51.06 | 62.07 | 52.01 | 72.07 | 72.05 | 73.71 | 72.30 |
| 100 | 72.80 | 72.73 | 76.00 | 73.67 | 87.50 | 87.38 | 87.59 | 87.52 |
| 200 | 86.03 | 86.21 | 86.89 | 86.31 | 93.71 | 93.68 | 93.92 | 93.59 |
| Full budget | 90.05 | 90.21 | 90.99 | 90.09 | 95.38 | 95.41 | 95.77 | 95.22 |

All four global metrics increase at each successive length for both models in both cohorts. At five versus fifty
units, accuracy changes by −60.66 percentage points for Transformer and −44.45 for FastText. Macro-F1 changes
by −58.95 and −42.51 points, respectively. At 200 points versus the full-budget reference, macro-F1 changes by
−4.00 and −1.73 points. The full-budget reference averages 366.3 points and ranges from 200 to 512.

Transformer has higher accuracy and macro-F1 at one unit and ten points. FastText leads both measures at every
other reported length. At one unit FastText has higher macro precision, while Transformer has higher recall.
These are descriptive paired differences on the respective cohorts.

## 3. Language and script variation

At five units, both models have lower F1 than at fifty units for all 182 supported languages. At 200 points,
Transformer has lower, higher and tied F1 relative to full budget in 188, 15 and 32 languages. The corresponding
FastText counts are 161, 20 and 54. Ties use an absolute tolerance of 10⁻¹² on the fractional F1 scale.
For example, Transformer F1 at 200 points exceeds its reference by 8.09 points for `ind` (88 examples), while
`cbk` (82 examples) is 21.61 points below. FastText is 2.35 points above its reference for `kom` (43 examples)
and 9.41 points below for `pdc` (61 examples). These examples illustrate variation and do not establish causes.

At ten points, the character-cohort macro-F1 differences against full budget are −79.15 and −86.16 points
for Latin (10,739 examples), and −69.94 and −81.08 for Cyrillic (1,960), for Transformer and FastText respectively.
For Han (239 examples), full-budget macro-F1 is 96.50% for Transformer and 82.83% for FastText. For Greek
(71 examples, one class), the corresponding values are 100.00% and 99.29%. Small groups can yield unstable scores.
Script assignments follow the true language's EDA-dominant script; mixed-script fragments are possible.

The complete [language sensitivity](../results/text_length/e04/run001/tables/language_sensitivity.csv),
[script sensitivity](../results/text_length/e04/run001/tables/script_sensitivity.csv) and
[language model outcomes](../results/text_length/e04/run001/tables/language_model_outcomes.csv) retain all supported
groups and lengths. The original per-language table also includes all 235 labels, including zero-support labels.

## 4. Figures

Each figure is available as PNG and PDF.

| Figure | PNG | PDF |
|---|---|---|
| Word-cohort metrics | [PNG](../results/text_length/e04/run001/figures/01_words_metrics.png) | [PDF](../results/text_length/e04/run001/figures/01_words_metrics.pdf) |
| Character-cohort metrics | [PNG](../results/text_length/e04/run001/figures/01_characters_metrics.png) | [PDF](../results/text_length/e04/run001/figures/01_characters_metrics.pdf) |
| Paired model differences | [PNG](../results/text_length/e04/run001/figures/02_model_differences.png) | [PDF](../results/text_length/e04/run001/figures/02_model_differences.pdf) |
| Language F1 distributions | [PNG](../results/text_length/e04/run001/figures/03_language_sensitivity.png) | [PDF](../results/text_length/e04/run001/figures/03_language_sensitivity.pdf) |
| Script F1 differences | [PNG](../results/text_length/e04/run001/figures/04_script_sensitivity.png) | [PDF](../results/text_length/e04/run001/figures/04_script_sensitivity.pdf) |
| Word results table | [PNG](../results/text_length/e04/run001/figures/05_words_results_table.png) | [PDF](../results/text_length/e04/run001/figures/05_words_results_table.pdf) |
| Character results table | [PNG](../results/text_length/e04/run001/figures/06_characters_results_table.png) | [PDF](../results/text_length/e04/run001/figures/06_characters_results_table.pdf) |

Length positions are categorical. The full-budget point uses each source's actual length up to 512 points.
Language boxplots show shortest-prefix F1 minus reference F1, with each supported language weighted equally.
The script plot shows ten-point minus full-budget macro-F1 for each represented script.

## 5. Interpretation and limitations

The global curves support H3 descriptively on these validation cohorts. A possible explanation is that longer
prefixes provide more discriminative evidence. The experiment does not isolate a causal mechanism or establish
statistical significance. Language-level F1 can increase at a shorter length, as the 200-point counts show.

The word cohort is restricted to sufficiently long whitespace-delimited texts in selected scripts. The character
cohort uses different examples and covers all scripts, so the two curves do not isolate segmentation effects.
Code points can split graphemes and words. Whitespace units are an approximation of linguistic words. Validation
data contributed to model selection, so these results describe development-set sensitivity. They do not provide
an independent held-out estimate or authorize a new model or length selection.

## 6. Reproduction and integrity

The [analysis script](../scripts/analyze_text_length.py) verifies the archive, nested cohort manifest, frozen model
archives and native wheel, source-code fingerprints and fixed validation membership. It independently recomputes
all aggregate, per-language, per-script and paired metrics from saved predictions with absolute tolerance 10⁻¹².
It does not load model weights for prediction. Source data, individual predictions and the archive stay outside Git.
The audit compares the Kaggle-recorded development-source hashes with the freeze manifest. It does not rehash
the raw WiLI files locally. Prefix construction is supported by the verified runner fingerprints and recorded
lengths; raw prefix text is not present in the audit archive.

From the repository root, with the original private artifacts in the indicated folder, choose a new output directory.

```powershell
.\.venv\Scripts\python.exe scripts/analyze_text_length.py `
  --archive "C:\Users\Oana\Desktop\Kaggle\Stage-6.16-E04-Run001-Audit.zip" `
  --artifact-dir "C:\Users\Oana\Desktop\Kaggle" `
  --output-dir "$env:TEMP\e04-reproduction-new"
```

The [export manifest](../results/text_length/e04/run001/export_manifest.json) records output sizes and SHA-256 hashes.
The [provenance](../results/text_length/e04/run001/metadata/provenance.json) records source manifests, runtime versions
and verification tolerances. Plot bytes may vary with library versions, fonts and platform. Numeric outputs can be
checked independently of those rendering differences.
