# Stage 6.14 — Held-Out Evaluation Results

## Scope and frozen models

The approved Full Tiny Transformer (seed 42, best epoch 18) and supervised FastText `ft_base` (seed 42) were evaluated on the WiLI-2018 official test partition. Model identities and the evaluation policy were frozen before inference. No test-based model selection or retraining was performed.

The non-overlap scope filters the same paired predictions using the fixed normalized-overlap manifest. It excludes matches to the original official training partition and is not an independent test set. Residual semantic, source-level or truncation-induced overlap may remain.

Both adapters used the first 512 Unicode code points after NFC normalization and whitespace normalization. Metrics use the fixed 235-class label encoder and assign zero to undefined ratios.

## Predictive performance

| Scope | Samples | Model | Accuracy | Macro-F1 | Macro precision | Macro recall |
|---|---:|---|---:|---:|---:|---:|
| Official | 117,500 | Transformer | 88.9089% | 88.9676% | 89.4547% | 88.9089% |
| Official | 117,500 | FastText | 94.3021% | 94.4073% | 94.6333% | 94.3021% |
| Non-overlap | 114,353 | Transformer | 88.7384% | 88.7274% | 89.2534% | 88.6687% |
| Non-overlap | 114,353 | FastText | 94.2197% | 94.3217% | 94.5913% | 94.1770% |

## Paired differences

Differences below are Transformer minus FastText in percentage points (pp). Negative values favor FastText. Intervals use 2,000 paired, class-stratified bootstrap replicates and linear 2.5th and 97.5th percentiles.

| Scope | Metric | Difference (pp) | 95% interval (pp) |
|---|---|---:|---:|
| Official | Accuracy | -5.3932 | [-5.5541, -5.2383] |
| Official | Macro-F1 | -5.4397 | [-5.6003, -5.2847] |
| Non-overlap | Accuracy | -5.4813 | [-5.6439, -5.3256] |
| Non-overlap | Macro-F1 | -5.5944 | [-5.7625, -5.4311] |

FastText achieved higher accuracy and Macro-F1 in both scopes. These pointwise intervals are conditional on the observed class counts and the frozen models. They do not capture training-seed variation, dependence among related texts or multiplicity. The scopes share observations.

## CPU efficiency

The same 1,000 lexicographically first validation IDs were used for both models on an Intel Xeon CPU at 2.20 GHz, with one inference thread and one interop thread. Each setting used 50 warm-up examples and five timed passes. Timing includes normalization, encoding, prediction and label mapping, and excludes model loading.

| Model | Batch 1 median (ms) | Batch 1 p95 (ms) | Batch 1 examples/s | Batch 32 examples/s |
|---|---:|---:|---:|---:|
| Transformer | 3.629 | 6.806 | 240.52 | 88.62 |
| FastText | 9.593 | 10.101 | 103.74 | 1118.51 |

The Transformer had lower single-example latency in this run. FastText had higher batch-32 throughput. These measurements describe the recorded CPU environment and implementation. They should not be generalized to other hardware or batch settings.

## Reproducibility and artifacts

The original external audit archive and its SHA-256 sidecar preserve the paired predictions, full run manifest, preflight evidence and execution log. The repository tables under [run001](../results/held_out/run001/) contain aggregate summaries, per-language metrics, confusion matrices, top confusion pairs, paired differences and bootstrap replicates. The original source manifest is preserved as `source_run_manifest.json` and also references the external paired predictions.

The external audit archive SHA-256 is `56f88120e8d05339d07d45a24094ea865d26a3ed8d4428b3a97ee89ac8772d08`. The source preflight archive SHA-256 is `519cf303dc6c3ffa46ae6d93e6dd607c4dfe0aae8e36b5be40d9191402bae350`.

The source audit was checked for file integrity, fixed sample alignment, model and code fingerprints, and metric consistency. The saved metrics, confusion tables and all 4,000 bootstrap replicates were independently recomputed from the stored predictions without rerunning inference. The recorded model identities were checked against the freeze manifest. The independent audit did not execute either model or re-read the official test texts.
