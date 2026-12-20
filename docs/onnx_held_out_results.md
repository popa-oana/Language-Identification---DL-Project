# Frozen ONNX held-out extension - Run001 results

## Scope and verified identities

This post-selection evaluation was separately authorized on 2026-12-20.
It follows the [frozen ONNX held-out protocol](onnx_held_out_protocol.md)
and the approved Stage 6.11 data and paired-metric definitions. No graph,
checkpoint, candidate selection, deployment policy, hyperparameter or
training result changed.

The local Python environments lacked native ONNX Runtime. The owner
explicitly approved Node.js v24.22.0 with the archived ONNX Runtime Web
1.23.2 WASM SIMD runtime, one thread, proxy false, graph optimization all,
and batch size one. This is a Node.js WASM experiment, not native
CPUExecutionProvider, Chrome, Edge or Firefox evaluation. No dependency
installation was performed.

| Frozen graph | Bytes | SHA-256 |
|---|---:|---|
| ONNX FP32 | 3,003,895 | `b53ea06697797fc2ffa6af06657231ff1bec23055249789f74f67cdfbba2d2ef` |
| INT8 B | 889,982 | `62ebdcb59e475830450bfc5ed0490bffeacf425d637b5a0444b92d448983dfde` |

INT8 B is 70.3724% smaller. The E05 freeze SHA-256 is
`b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e`.
The archived E06 runtime, both graphs and mappings were verified. Before
accessing the official source, five known BS1 cases (lengths 1, 512 and
three PAD cases) were evaluated for both models. All ten matched archived
Chrome logits exactly, with full Top-1 and Top-5 set agreement. All also
matched the archived CPU Top-1; the maximum observed B-vs-archived-CPU
logit discrepancy in these synthetic cases was 0.0696516. This is a
limited synthetic validation against stored evidence, not a new browser
or native CPU measurement. The runtime emitted a CPU-vendor detection
warning but all predictions were finite and contract-valid.

The WiLI-2018 original ZIP SHA-256 and MD5, official source member hashes,
frozen overlap manifest and labels were verified. All 117,500 prepared
IDs, true labels, flags, normalized and effective lengths matched the
approved Stage 6.14 private prediction archive. Both graphs received
identical Python-prepared, NFC/whitespace-normalized prefixes (maximum
512 Unicode code points, natural BS1 length). One complete Official pass
per model finished. Non-overlap (114,353 rows) was derived by filtering
the saved Official pairs, without additional inference.

## Predictive results

All macro metrics use the fixed 235 labels, with undefined ratios zero.

| Scope | Model | Accuracy (%) | Macro-F1 (%) | Macro precision (%) | Macro recall (%) |
|---|---|---:|---:|---:|---:|
| Official | FP32 | 88.9089 | 88.9676 | 89.4547 | 88.9089 |
| Official | INT8 B | 88.9013 | 88.9592 | 89.4715 | 88.9013 |
| Non-overlap | FP32 | 88.7384 | 88.7274 | 89.2534 | 88.6687 |
| Non-overlap | INT8 B | 88.7323 | 88.7180 | 89.2661 | 88.6641 |

The change in global quality is small: on Official, B minus FP32 is
-0.0077 pp accuracy and -0.0084 pp macro-F1; on Non-overlap, it is
-0.0061 pp accuracy and -0.0094 pp macro-F1. Macro precision is slightly
higher for B in both scopes. These are descriptive post-selection
measurements and do not establish equivalence or justify altering the
frozen selection.

## Paired prediction comparison

| Scope | Top-1 agreement | Top-5 set agreement | Both correct | FP32 only | B only | Both wrong |
|---|---:|---:|---:|---:|---:|---:|
| Official | 116,835/117,500 (99.4340%) | 104,529/117,500 (88.9609%) | 104,250 | 218 | 209 | 12,823 |
| Non-overlap | 113,696/114,353 (99.4255%) | 101,693/114,353 (88.9290%) | 101,260 | 215 | 208 | 12,670 |

Top-1 agreement is high, but Top-5 set agreement is lower. The latter is
equality of unordered five-label sets, not Top-5 accuracy or rank-order
agreement. The net accuracy change equals the difference between
B-only-correct and FP32-only-correct counts divided by sample size.
Official has 665 Top-1 disagreements and Non-overlap has 657.

| Scope | Metric | B - FP32 (pp) | 95% paired percentile interval (pp) |
|---|---|---:|---:|
| Official | Accuracy | -0.0077 | [-0.0417, +0.0281] |
| Official | Macro-F1 | -0.0084 | [-0.0430, +0.0270] |
| Non-overlap | Accuracy | -0.0061 | [-0.0411, +0.0297] |
| Non-overlap | Macro-F1 | -0.0094 | [-0.0470, +0.0266] |

The paired, class-stratified 2,000-replicate percentile intervals per
scope follow Stage 6.11 (PCG64 seed sequences [2026,0] and [2026,1]).
All four intervals include zero. They are conditional on these observed
texts and fixed models and do not prove equivalence, cover training-seed
variation, or establish statistically independent results across scopes.
There was no pre-defined equivalence margin; no test-based candidate
selection was performed.

## Per-language results and supplementary visualization

The 940 per-language metric rows report support, TP/FP/FN, precision,
recall and F1 (235 classes x two models x two scopes). Among the 235
languages, B had higher/lower/equal F1 for 80/90/65 on Official and
81/89/65 on Non-overlap. On Non-overlap, the largest decrease was hrv
(-3.1857 pp, support 493); the largest increase was bel (+2.0440 pp,
support 500). For che, the Non-overlap support is only 51 and F1 shifts
by -0.8757 pp despite no changed prediction on its own true-language
rows: false positives from other classes also affect F1. The very small
global delta therefore does not imply uniform class-level parity.

![Language-level F1 changes](../results/onnx_held_out/run001/figures/language_f1_deltas.png)

[PDF](../results/onnx_held_out/run001/figures/language_f1_deltas.pdf).
The 15 largest absolute Non-overlap F1 changes are displayed for both
scopes, sorted by signed Non-overlap change; the ranking is descriptive,
not a new selection rule. No redundant global-score graph is generated.

## Audit and reproducibility

Complete, aligned pairs were saved externally in
`Stage-7-ONNX-Held-Out-Run001-Audit.zip` (2,120,872 bytes), with SHA-256
`f011c5b5ad33781df725cfe8d0ae1a8ccb3f3bbce69733d34a7aca10c6592279`.
The external archive contains 8 indexed members and its manifest;
the private per-example Top-5 predictions are never integrated. ZIP CRC,
coverage, hashes and sidecar agree. An independent counter-based audit
recalculated 4 global, 940 per-language, 470 per-language difference
and 2 paired rows from the archived individual predictions at absolute
tolerance 1e-12; 4,000 saved bootstrap replicate differences reproduce
all four percentile intervals. The historical Stage 6.14 IDs and
metadata were independently aligned.

The full paired execution wall time was 1566.684 s, including Node
tensor construction, two sequential graph calls per example and ranking.
This is a run duration, not a controlled latency benchmark; no CPU/WASM
or cross-browser timing comparison is claimed. Historical E05/E06
validation timing and batch-sensitivity evidence remains unchanged.

To reproduce the **audit only**, without inference, use:

```powershell
& .\.venv\Scripts\python.exe -B scripts/audit_onnx_held_out_predictions.py <private-ONNX-audit.zip> <private-Stage-6.14-audit.zip> <new-external-audit.json>
```

The execution entrypoints are `scripts/evaluate_onnx_held_out.py` and
`scripts/run_onnx_held_out.mjs`; the preparation requires explicit
authorization and verified synthetic preflight. The external raw bundle
and encoded inputs are not included in the repository or audit ZIP.
Do not rerun inference simply to inspect metrics or regenerate figures.
The aggregate directory contains [global metrics](../results/onnx_held_out/run001/global_metrics.csv),
[per-language metrics](../results/onnx_held_out/run001/per_language_metrics.csv),
[per-language differences](../results/onnx_held_out/run001/per_language_differences.csv),
[paired changes](../results/onnx_held_out/run001/paired_changes.csv),
[paired intervals](../results/onnx_held_out/run001/paired_intervals.csv),
[bootstrap differences](../results/onnx_held_out/run001/bootstrap_differences.csv),
[provenance](../results/onnx_held_out/run001/provenance.json),
[independent audit](../results/onnx_held_out/run001/independent_onnx_audit.json)
and [publication inventory](../results/onnx_held_out/run001/publication_manifest.json).

The two added analysis tests and the existing relevant tests yielded
47 passed and three environment-related skips (onnx/onnxruntime absent);
27 JavaScript tests passed with the verified E06 bundle. No packages
were installed. The frozen INT8 B deployment policy remains BS1, with
ONNX FP32 as the alternative. Firefox remains unvalidated. Neither the
scientific report nor presentation has been started.
