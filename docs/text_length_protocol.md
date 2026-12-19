# Stage 6.16 preparation - E04: Text Length Sensitivity

**Status: approved protocol executed on validation in Run 001; see the [results](text_length_results.md).**
The owner approved the conservative cohort rules and the validation execution separately.
This document operationalizes E04 and RQ3/H3 in the [research plan](research_plan.md).
The owner's validation-only instruction supersedes the earlier prospective test cohort in Section 5.2.
The already approved Stage 6.14 held-out scores and Stage 6.15 analysis are not inputs to this experiment.

## 1. Models, source and design

Use the unchanged Full Tiny Transformer (seed 42, best epoch 18) and supervised FastText `ft_base`
(seed 42, patched FastText 0.9.3), as identified by the [freeze manifest](../results/fasttext/metadata/held_out_freeze_manifest.json).
Use only the original `x_train.txt` and `y_train.txt` and the fixed
[train/validation manifest](../data/splits/train_validation_manifest.csv).
The development source contains 117,500 records; 94,224 are training records and 23,276 are validation records.
Verify source SHA-256, labels, fixed split membership and normalized validation hashes using `development_records`.
Only the 23,276 validation records can enter E04. No fitting, model selection, test source access, held-out
prediction access, checkpoint modification, or unrestricted-input experiment is authorized.
The output space remains the identical 235 classes, even when a cohort represents fewer classes.

Normalize each source once using NFC and the existing whitespace standardization. The budget is 512 Unicode
code points, not bytes, grapheme clusters, tokens or UTF-16 code units. For every condition, both models receive
exactly the same nested prefix of the same normalized source, in the same manifest order. The existing frozen
vocabulary, PAD mask, label encoder and FastText reserved-token transport are retained. The E04 adapter consumes
prebuilt prefixes directly: it does not normalize or strip trailing boundary spaces again. FastText receives the
existing reversible escaping of reserved tokens; unsupported transport (e.g. NUL) fails before any inference.
No unknown-character deletion, language-specific tokenization, padding of text content, sample replacement or
sampling with replacement is allowed. FP32 CPU, batch size 32, one PyTorch intra/inter-op thread and deterministic
algorithms are specified; top-1 ties use the fixed lowest class ID. Native FastText returns the full label scores.

## 2. Word-based paired cohort

The unit is a nonempty substring separated by a single space after normalization, not a linguistic word segmentation.
Eligibility uses the official-training EDA [language/script letter counts](../results/eda/tables/language_script_distribution.csv)
(SHA-256 `f2acc221069a38e49bbfcb5e3a778fb4e5bf866e444ca4759e2ad575a345d8a3`).
Assign each class the script with the largest letter frequency; break exact ties by lexicographic script name.
Include only classes assigned Latin, Cyrillic or Greek, a conservative proxy for commonly whitespace-delimited orthographies.
No language is included or excluded using predictive results. EDA covers all 235 labels, including `nan` as a literal string.

Apply the following mutually exclusive exclusion checks in order:

1. Dominant script not in Latin, Cyrillic or Greek.
2. Fewer than 50 whitespace-delimited units in the normalized source.
3. The first 50 units joined with single spaces exceed 512 Unicode code points.
4. Otherwise eligible (the entire source may be longer than 512).

The first criterion yields 183 eligible classes (151 Latin, 31 Cyrillic, 1 Greek), excluding 52 classes.
The fixed validation manifest contains 18,189 records in these classes and 5,087 outside them (before length checks).
These are metadata-only preparation counts. The measured final cohorts are reported in the [results](text_length_results.md).
Use the exact same final cohort for **1, 3, 5, 10, 20 and 50** units. Join the first k units with single spaces;
no secondary truncation is permitted. The 50-unit condition is the word-cohort reference. A record with fewer than
50 units or a 50-unit prefix above the budget is excluded from every word condition, including the shortest.
This prevents a varying sample mix from masquerading as a length effect. Results are restricted to the eligible cohort.

## 3. Character-based paired cohort

All script groups and all 235 label codes are eligible in principle. Use all normalized validation sources with at least
200 Unicode code points and evaluate exact prefixes of **10, 25, 50, 100 and 200** code points. The sixth condition,
`full_budget`, is the same normalized source prefix up to 512 points (200-512 points in this cohort).
A text shorter than 200 points is excluded from all character conditions, not padded, repeated or reassigned.
A source of 200-511 points remains eligible and uses its actual length for the reference. A longer source is truncated
at 512 only for the reference. The 200-point condition may equal the reference; this is intentional.
A prefix may split a word, a combining-mark sequence or a displayed grapheme; this is intrinsic to the fixed code-point design.
Script is assigned by the true language's EDA dominant script, not inferred individually from each fragment; mixed-script
texts are possible. Report all script groups with nonzero eligible support, and explicitly report absent groups.
The character and word cohorts differ; their metric levels are not a controlled comparison of word versus character segmentation.

## 4. Metrics, comparisons and audit outputs

At each condition, report accuracy, macro-F1, macro precision and macro recall as fractions (percentages for presentation).
The supported-class macro means are the primary cohort-specific summaries, averaging over true classes with positive
support within the fixed cohort. The fixed-235-label macro means are exported alongside them, with zero division = 0.
All predictions may target any of the 235 classes; predictions to an absent class remain errors, never remapped.
Report true support and TP/FP/FN/precision/recall/F1 for all classes, even absent ones, and the same aggregate summaries
for each represented EDA dominant-script group. Group macro scores are descriptive and small groups may be unstable.
Report mean, minimum and maximum actual prefix length. Compare models within each condition (Transformer minus FastText),
and each model against its own same-cohort reference (condition minus reference), in percentage points.
For accuracy comparisons, retain exhaustive paired correctness counts (both correct, condition/model only, reference/other
model only, both wrong). These differences are descriptive; no significance test, confidence claim or post-hoc optimal
length selection is planned. The complete ID-linked predictions allow later audit without rerunning inference.
No hyperparameter or deployment selection may use E04 outcomes without a separate approved protocol.

Before inference, export and review `cohort_membership.csv` (ID, class, length and status only), `cohort_by_language.csv`,
`cohort_by_script.csv` and `cohort_summary.json` for both cohorts. These record mutually exclusive exclusion counts,
class and script support, excluded samples/classes and exclusion fraction. Record the SHA-256 inventory. The execution
command requires that separate audit and verifies byte-identical fresh cohort outputs before loading model weights.
The final output further contains `paired_predictions.csv`, `aggregate_metrics.csv`, `per_language_metrics.csv`,
`per_script_metrics.csv`, `paired_differences.csv`, `model_paired_correctness.csv` and `run_manifest.json`.
Per-ID data stay outside Git; integrate only reviewed compact aggregate results after execution approval.
A failed stage must not produce a success manifest or retry automatically. No raw text is exported.

## 5. Methodological limitations

The length-based conditions are nested and paired on selected cohorts, not independent samples. Long-source eligibility
changes the population, may exclude entire classes and biases results toward longer source texts. Dominant script is a
corpus-level approximation, and whitespace units are not universally linguistic words; the conservative word set trades
coverage for interpretability. Unicode code points are not grapheme clusters or linguistic units of equivalent complexity.
The character reference has variable actual length within its fixed budget. These validation data contributed to model
selection; E04 estimates development-set sensitivity, not new independent generalization evidence. No causal mechanism,
statistical significance, generalization beyond WiLI-2018 or comparative deployment speed is inferred from this experiment.
The design tests H3 descriptively without assuming a monotonic curve or a superior model in advance.

## 6. Preparation and execution gate

The exact configuration is [text_length_e04.json](../configs/text_length_e04.json).
Implementation: [text_length.py](../src/language_identification/evaluation/text_length.py) and
[evaluate_text_length.py](../scripts/evaluate_text_length.py). Synthetic checks are in
[test_text_length.py](../tests/test_text_length.py). No prior evaluator or model code is changed.
Default CLI mode reads only artifact metadata and verifies model archives, the corrected wheel, frozen mappings,
configuration and EDA table. It cannot load validation or official text. `--inspect-validation` creates only the
cohort audit; `--execute-validation` requires an audited cohort and the exact native build. No official-test mode exists.
See the [Kaggle procedure](text_length_kaggle.md) for controlled transfer, preflight and approval gates.
