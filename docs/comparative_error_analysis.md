# Stage 6.15 - Comparative and Error Analysis

## Scope and reproducibility

This analysis extends experiment E03 (Transformer versus FastText) in the [research plan](research_plan.md), using the approved [Stage 6.14 results](held_out_results.md). The frozen Full Tiny Transformer (seed 42, best epoch 18) and supervised FastText `ft_base` (seed 42, patched 0.9.3 native build) remain unchanged. The official scope contains 117,500 samples (500 per language). The non-overlap scope is an ordered subset of 114,353 samples (51–500 per language) with the same fixed 235 labels. Both models used the common 512-code-point budget. No inference, retraining, model reselection, raw-text inspection or input-length experiment was performed.

All new metrics are deterministic descriptions of the saved, ID-aligned paired predictions in the external `Stage-6.14-Held-Out-Run001-Audit.zip`. Its SHA-256 is `56f88120e8d05339d07d45a24094ea865d26a3ed8d4428b3a97ee89ac8772d08`. The script verifies the archive, all 27 indexed members, local aggregate copies, frozen identities, model code fingerprints, source sample ordering, literal overlap flags and fixed label mapping. It independently reconstructs both confusion matrices and checks aggregate and per-language scores, deterministic top-20 rankings and percentile intervals against the integrated run. The 2,000 saved bootstrap replicate differences per scope are used unchanged; their percentiles are verified from those stored values. No additional bootstrap sampling is performed.

## 1. Aggregate predictive performance

| Scope | Model | Accuracy (%) | Macro-F1 (%) | Macro precision (%) | Macro recall (%) |
|---|---|---:|---:|---:|---:|
| Official | Transformer | 88.9089 | 88.9676 | 89.4547 | 88.9089 |
| Official | FastText | 94.3021 | 94.4073 | 94.6333 | 94.3021 |
| Non-overlap | Transformer | 88.7384 | 88.7274 | 89.2534 | 88.6687 |
| Non-overlap | FastText | 94.2197 | 94.3217 | 94.5913 | 94.1770 |

FastText has higher observed aggregate scores for all four metrics in both scopes. The equal class support in the official scope makes macro recall equal to accuracy for each model. Non-overlap support is unequal, so accuracy and macro recall need not coincide. The fixed-class average gives each language equal weight throughout.

**Paired primary differences (Transformer minus FastText, percentage points):**

| Scope | Metric | Difference | Pointwise 95% interval |
|---|---|---:|---|
| Official | Accuracy | -5.3932 | [-5.5541, -5.2383] |
| Official | Macro-F1 | -5.4397 | [-5.6003, -5.2847] |
| Non-overlap | Accuracy | -5.4813 | [-5.6439, -5.3256] |
| Non-overlap | Macro-F1 | -5.5944 | [-5.7625, -5.4311] |

The saved paired stratified bootstrap intervals exclude zero in both scopes for both primary metrics. They are conditional on the observed true-class counts and the two frozen models, not estimates of training-seed or domain variability. Related-text dependence and multiplicity are unaccounted for. The two scopes share observations, so their intervals are not independent. Macro precision and recall have descriptive point differences in the [aggregate table](../results/comparative_analysis/tables/overall_metrics.csv); intervals were specified only for accuracy and Macro-F1.

Figures: [absolute scores](../results/comparative_analysis/figures/01_aggregate_scores.pdf), [paired intervals](../results/comparative_analysis/figures/02_paired_intervals.pdf), [formatted results table](../results/comparative_analysis/figures/11_results_table.pdf).

## 2. Distribution and language-specific performance

Each language contributes one observation to these descriptive F1 distributions. Scores are fractions internally and converted to percentages for display. Wins are strict model differences, with an absolute tolerance of 1e-14 in fractional scores to treat numerical roundoff as a tie. They are descriptive rankings, not per-language significance tests.

| Scope | Model | Minimum F1 (%) | Q1 (%) | Median (%) | Q3 (%) | F1 >= 90% | F1 < 80% |
|---|---|---:|---:|---:|---:|---:|---:|
| Official | Transformer | 22.97 | 85.83 | 93.14 | 96.98 | 146 | 38 |
| Official | FastText | 52.59 | 93.82 | 96.69 | 98.30 | 207 | 13 |
| Non-overlap | Transformer | 23.04 | 85.58 | 92.83 | 96.84 | 144 | 37 |
| Non-overlap | FastText | 52.64 | 93.73 | 96.57 | 98.25 | 206 | 13 |

The empirical distribution and fixed-class scatter plots show that FastText's aggregate advantage is broad rather than restricted to a few languages. Its median F1 is higher and its population standard deviation lower (official: 7.46 versus 12.43 percentage points). These summaries do not establish equal performance across writing systems or unrelated domains.

| Scope | Metric | Transformer wins | FastText wins | Ties |
|---|---|---:|---:|---:|
| Official | Precision | 44 | 181 | 10 |
| Official | Recall | 37 | 190 | 8 |
| Official | F1 | 34 | 198 | 3 |
| Non-overlap | Precision | 44 | 181 | 10 |
| Non-overlap | Recall | 38 | 189 | 8 |
| Non-overlap | F1 | 36 | 196 | 3 |

The complete 470-row [per-language table](../results/comparative_analysis/tables/per_language.csv) identifies every winning model for each of the 235 classes in each scope and includes scores, true support, TP/FP/FN counts and paired outcomes. In both scopes, F1 ties occur for `ckb`, `div` and `mya`.

| Scope | Largest Transformer F1 advantages (pp) | Largest FastText F1 advantages (pp) |
|---|---|---|
| Official | `wuu` +23.28; `zho` +23.14; `zh-yue` +20.96 | `msa` +31.53; `bos` +31.11; `ind` +30.44 |
| Non-overlap | `wuu` +23.28; `zho` +23.07; `zh-yue` +21.26 | `msa` +31.85; `pam` +31.68; `ind` +31.43 |

For `pam`, the non-overlap support drops from 500 to 210. Its change in ranking therefore also reflects the different composition of the retained examples. The three Chinese-associated label codes above retain substantial Transformer advantages after overlap removal. Their observed scores motivate investigation of representation and writing-system effects in future research. They do not prove a specific architectural mechanism. Language codes are reproduced as strings from the approved encoder, including `nan`.

Figures: [F1 distributions and scatter](../results/comparative_analysis/figures/03_per_language_f1_distribution.pdf), [largest advantages](../results/comparative_analysis/figures/04_largest_language_advantages.pdf). Full precision/recall/F1 quantiles and counts are in [performance_distribution.csv](../results/comparative_analysis/tables/performance_distribution.csv).

## 3. Effect of removing normalized overlap

Exactly 3,147 official samples (2.6783%) were excluded, affecting 127 true language classes. All 235 classes remain represented in the non-overlap scope. No additional predictions were generated. The table gives non-overlap minus official in percentage points.

| Metric | Transformer | FastText |
|---|---:|---:|
| Accuracy | -0.1706 | -0.0825 |
| Macro-F1 | -0.2402 | -0.0855 |
| Macro precision | -0.2013 | -0.0419 |
| Macro recall | -0.2403 | -0.1251 |

Both models score slightly lower after filtering, with a larger descriptive reduction for the Transformer on these four aggregate metrics. The FastText advantage increases by approximately 0.0881 pp in accuracy and 0.1547 pp in Macro-F1. On the excluded stratum, accuracy is 95.1065% for the Transformer and 97.2990% for FastText. That stratum has only 127 classes with positive support; its fixed-235-class macro metrics, recorded for completeness, include zero contributions from absent classes and are not directly comparable to the primary scopes. Differences between nested scopes are descriptive and cannot isolate a causal memorization effect. Filtering normalized matches does not eliminate semantic, source-level or truncation-induced overlap.

See [overlap_effect.csv](../results/comparative_analysis/tables/overlap_effect.csv), [language-level changes](../results/comparative_analysis/tables/overlap_per_language.csv) and [overlap figure](../results/comparative_analysis/figures/06_overlap_effect.pdf).

## 4. Paired error analysis

### 4.1 Correctness, disagreement and complementarity

| Outcome | Official | Non-overlap |
|---|---:|---:|
| Both correct | 102,554 | 99,571 |
| Transformer only correct | 1,914 | 1,904 |
| FastText only correct | 8,251 | 8,172 |
| Both wrong, same predicted label | 1,992 | 1,955 |
| Both wrong, different predicted labels | 2,789 | 2,751 |
| Both wrong (total) | 4,781 | 4,706 |

The first five rows are mutually exclusive and exhaustive. On the official scope, the models agree on 104,546 predictions (88.98%) and disagree on 12,954. On non-overlap, they agree on 101,526 (88.78%) and disagree on 12,827. FastText corrects many more examples that Transformer misses, but the reverse also occurs. The difference between exclusive correct counts exactly equals the difference in total correct predictions: 6,337 official and 6,268 non-overlap. This complementarity is an observed property of the frozen predictions; no ensemble, routing strategy or new threshold has been selected using test outcomes.

See [paired outcomes](../results/comparative_analysis/tables/paired_outcomes.csv), [agreement summary](../results/comparative_analysis/tables/paired_agreement_summary.csv) and [outcome visualization](../results/comparative_analysis/figures/05_paired_outcomes.pdf).

### 4.2 Languages with the most errors

An error attributed to a true language is a false negative for that language. Counts measure burden; the rate is false negatives divided by true support. Since non-overlap support varies, both count and rate ranking are provided.

| Scope | Model | Total errors | Five highest false-negative counts |
|---|---|---:|---|
| Official | Transformer | 13,032 | `bos` 422; `hrv` 380; `ind` 326; `msa` 316; `spa` 268 |
| Official | FastText | 6,695 | `bos` 242; `hbs` 226; `hrv` 222; `cbk` 151; `wuu` 148 |
| Non-overlap | Transformer | 12,878 | `bos` 420; `hrv` 374; `ind` 323; `msa` 316; `spa` 268 |
| Non-overlap | FastText | 6,610 | `bos` 241; `hbs` 226; `hrv` 221; `cbk` 151; `wuu` 148 |

`bos` has the highest false-negative count for both models in both scopes. Transformer F1 is lowest for `bos` (22.97% official), while the minimum FastText F1 is for `hbs` (52.59% official). The ten highest count languages account for 20.71% of Transformer errors and 23.81% of FastText errors on the official set. FastText makes fewer absolute errors, but some persistent difficulties are concentrated in the same labels. The rate plot and [top error table](../results/comparative_analysis/tables/top_error_languages.csv) report both scopes and both rankings, including denominators.

### 4.3 Confusion pairs and matrix differences

Directed pairs retain true → predicted orientation; unordered pairs sum both directions. Counts are combined only to rank shared areas of difficulty, with each model's count preserved. The leading combined directed pair is `hrv` → `hbs` in both scopes (282 versus 125 official, 276 versus 124 non-overlap). The strongest combined unordered pair is `hbs`/`hrv` (366 versus 225 official, 360 versus 224 non-overlap).

| Directed pair | Official T | Official FT | Non-overlap T | Non-overlap FT |
|---|---:|---:|---:|---:|
| `bos` → `hbs` | 269 | 106 | 267 | 106 |
| `hrv` → `hbs` | 282 | 125 | 276 | 124 |
| `msa` → `map-bms` | 173 | 17 | 173 | 17 |
| `ind` → `map-bms` | 177 | 24 | 177 | 24 |
| `wuu` → `zho` | 19 | 91 | 19 | 91 |
| `zh-yue` → `zho` | 7 | 76 | 7 | 76 |
| `zho` → `wuu` | 9 | 75 | 9 | 75 |

These are illustrative large signed count differences, not a complete list. In the official scope, the largest positive directed difference is `bos` → `hbs` (+163 errors for Transformer), and the largest negative difference is `wuu` → `zho` (-72). In the non-overlap scope they are +161 and -72, respectively. The unordered `wuu`/`zho` pair has 28 Transformer versus 166 FastText errors in both scopes. These differences are consistent with the language-specific F1 advantages recorded above.

Full signed 235 × 235 difference matrices are exported for each scope in count units and row-normalized percentage points. Rows use identical true support within a scope; signed row totals are zero before rounding. Diagonal entries describe correct predictions and off-diagonal entries describe confusion differences. The [focused heatmap](../results/comparative_analysis/figures/08_confusion_differences.pdf) masks diagonals and uses the same class selection and symmetric color scale in both panels. Classes are selected from the largest absolute off-diagonal count differences in the official scope until at least 12 distinct labels are present; the complete matrices prevent this illustrative selection from hiding the other classes. All nonzero directed/unordered pairs, original per-model top-20 rankings and top signed differences are in [confusion_pairs.csv](../results/comparative_analysis/tables/confusion_pairs.csv), [top_confusion_pairs.csv](../results/comparative_analysis/tables/top_confusion_pairs.csv) and [top_confusion_changes.csv](../results/comparative_analysis/tables/top_confusion_changes.csv).

**Explanatory hypotheses (not established by this analysis):** Shared orthography, vocabulary, related language varieties or aspects of benchmark labeling could contribute to persistent clustered confusions. Character-context representations could assist some distinctions for which the observed Transformer scores are stronger. The present analysis has no raw-text inspection, linguistic annotation, controlled architecture ablation or independent corpus evidence with which to distinguish these explanations. No individual error is assigned a linguistic cause.

## 5. Efficiency and recorded artifact sizes

The measured CPU comparison used the same Kaggle Intel Xeon CPU at 2.20 GHz, one inference/interop thread, the first 1,000 sorted validation IDs, 50 warm-up examples and five timed passes per setting. Timing includes shared normalization and model-specific encoding, prediction and label mapping; model loading is excluded.

| Model | Batch 1 median (ms) | Batch 1 p95 (ms) | Batch 1 examples/s | Batch 32 examples/s |
|---|---:|---:|---:|---:|
| Transformer | 3.629 | 6.806 | 240.52 | 88.62 |
| FastText | 9.593 | 10.101 | 103.74 | 1,118.51 |

FastText's median single-example latency is 2.64 times that of Transformer, while the Transformer has 2.32 times its batch-one throughput. FastText has 12.62 times the Transformer batch-32 throughput. The simple expectation in H2 of lower FastText CPU inference latency is unsupported for the recorded batch-one setting. The observed Transformer throughput decreases at batch 32; a possible explanation is dynamic batch padding and the implementation-specific cost of attention, but this was not isolated or measured. Timing comparisons are conditional on this CPU, batch settings, software and complete adapter paths. Five passes do not characterize variability across devices or sessions. The full recorded pass-duration summaries are in [efficiency.csv](../results/comparative_analysis/tables/efficiency.csv).

| Artifact component | Transformer (bytes) | FastText (bytes) |
|---|---:|---:|
| Selected training checkpoint / native model | 8,619,504 | 446,658,875 |
| Shared label encoder | 2,655 | 2,655 |
| Character vocabulary | 112,918 | — |
| Preprocessing configuration | 598 | — |
| Recorded components total | 8,735,675 | 446,661,530 |

The binary sizes are 8.22 and 425.97 MiB, respectively (1 MiB = 1,048,576 bytes). The Transformer archive member is a full training checkpoint including optimizer and training state; FastText is a native unquantized supervised model with its native dictionary and subword matrices. The recorded totals are descriptive inventories, not a like-for-like deployment size or memory consumption comparison. Native runtime libraries and future inference-only ONNX export sizes are excluded. The Transformer training history totals 2266.031 s of recorded epoch wall time (including validation, Tesla T4), while FastText training took 464.576 seconds (Kaggle CPU). The different hardware and timing definitions preclude a controlled training-speed claim.

Figures: [CPU efficiency](../results/comparative_analysis/figures/09_cpu_efficiency.pdf), [source artifact sizes](../results/comparative_analysis/figures/10_artifact_sizes.pdf). Exact component hashes and bytes are in [artifact_sizes.csv](../results/comparative_analysis/tables/artifact_sizes.csv).

## 6. Reproduction and verification

The [analysis script](../scripts/analyze_held_out.py) reads the original audit ZIP directly without extracting individual predictions to the repository. It creates a new output directory; this protects earlier exports from accidental overwrite. From the project root, using the existing Python environment:

```powershell
python scripts/analyze_held_out.py --audit-archive 'C:\Users\Oana\Desktop\Kaggle\Stage-6.14-Held-Out-Run001-Audit.zip' --output-dir 'C:\Users\Oana\AppData\Local\Temp\stage-6.15-reproduction'
```

Use a new directory for each reproduction. Python 3.12.10, NumPy 2.5.5, pandas 3.1.2 and Matplotlib 3.11.2 were used on Windows CPU. [Provenance](../results/comparative_analysis/metadata/provenance.json) records the source fingerprints, analysis code hash, environment and policies. All 41 generated artifacts (18 CSV tables, 11 PNG/PDF pairs and one provenance JSON) are indexed in the [export manifest](../results/comparative_analysis/export_manifest.json), excluding the inventory itself. Regeneration in a separate directory produced identical SHA-256 hashes for all 41 files and an identical manifest on the recorded environment. Cross-version font and plotting differences may affect binary figure reproducibility. PNG exports use 300 dpi; PDF exports use embedded fonts and vector graphics where supported.

The targeted CPU suite (`tests/test_held_out_analysis.py`, `tests/test_held_out_evaluation.py`, `tests/unit/test_evaluation_metrics.py`) passed 90/90 tests, including three new synthetic tests for fixed-class scoring, exhaustive paired outcomes and confusion deltas. Real-input integration checks reconcile the archived predictions with approved results, without model execution. Earlier training, preprocessing, EDA, architecture, FastText and Stage 6.14 artifact inventories were checked and preserved. The original prediction archive and model binaries remain external.

## Conclusion and limitations

The experiment establishes a consistent measured FastText advantage in aggregate predictive performance and batch-32 throughput, alongside lower Transformer single-example latency and distinct language-specific strengths. Persistent shared and asymmetric confusions remain after normalized-overlap removal. These results do not establish generalization beyond this corpus, statistical stability across trained seeds, or a mechanism for individual errors. The model-size comparison is limited by differing serialization contents. The held-out scores must not be used for model selection, threshold tuning or preprocessing changes. Input-length sensitivity and trained-model quantization/browser investigations remain separate subsequent experiments.
