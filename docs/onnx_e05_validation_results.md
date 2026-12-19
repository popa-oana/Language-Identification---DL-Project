# E05 validation experiment — Run 001

**Status:** validation evaluation and independent audit complete. On 2026-12-19,
the owner approved INT8 B (`linear_embedding`) as the primary quantized candidate
for future E06, with ONNX FP32 as reference and INT8 A as documented alternative.
No official-test evaluation or E06 was performed. See the
[selection freeze](../results/onnx_e05/selection/freeze_manifest.json) and
[E06 plan](onnx_e06_plan.md).
The [predeclared protocol](onnx_e05_validation_protocol.md) was approved before
inference (SHA-256 `6d177648aa525c25e3be445d12467232e2f1961e75ce0df66ac7bc5dee8c540f`).

## Provenance and environment

The original WiLI-2018 archive (62,403,646 bytes; SHA-256
`727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f`)
was available locally in `Desktop/Stage-6.14-Inputs`. Only `x_train.txt` and
`y_train.txt` were extracted to a temporary directory, independently verified,
and joined to the fixed split manifest. All four frozen manifest fingerprints
matched; validation contained exactly 23,276 unique examples and 235 classes.
The train partition was needed only for split reconstruction, not inference.
Neither official-test member was opened. The approved Full Tiny Seed 42
epoch-18 checkpoint and all ten original synthetic artifacts were verified
against the frozen references, not regenerated. See the [synthetic report](onnx_e05_protocol.md).

The isolated runtime was Windows 10 (build 19045), AMD64 Family 23 Model 104
(16 logical CPUs), Python 3.12.10, PyTorch 2.9.1+cpu, NumPy 2.5.5,
ONNX 1.17.0, ONNX Runtime 1.23.2, Unicode 15.0.0, single-thread CPU,
CPUExecutionProvider, sequential ORT execution and ORT_ENABLE_ALL.
No package was installed and the project environment was unchanged.
The original synthetic runtime versions matched exactly.

## Classification quality

All scores are percentages, macro-averaged over the fixed 235 classes where
applicable. Accuracy and Macro-F1 are computed independently for every condition.

| Batch | Model | Accuracy | Macro-F1 | Macro precision | Macro recall |
|---:|---|---:|---:|---:|---:|
| 1 | PyTorch | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| 1 | ONNX FP32 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| 1 | INT8 A | 88.4989 | 88.5675 | 89.1923 | 88.5057 |
| 1 | INT8 B | 88.5075 | 88.5881 | 89.2197 | 88.5148 |
| 32 | PyTorch | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| 32 | ONNX FP32 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| 32 | INT8 A | 88.4602 | 88.5360 | 89.1679 | 88.4697 |
| 32 | INT8 B | 88.4903 | 88.5733 | 89.2050 | 88.5038 |

PyTorch and ONNX FP32 agreed on every predicted label at both batch sizes
(23,276/23,276), including 20,607 correct predictions. This is classification
parity, not a claim of bitwise logit equivalence on all validation records.

| Batch | Candidate | Accuracy delta (pp) | Macro-F1 delta (pp) | Agreement with FP32 (%) | Changed labels | Candidate-only correct | FP32-only correct |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | A | -0.0344 | -0.0498 | 99.5403 | 107 | 28 | 36 |
| 1 | B | -0.0258 | -0.0291 | 99.4286 | 133 | 35 | 41 |
| 32 | A | -0.0730 | -0.0813 | 99.4973 | 117 | 26 | 43 |
| 32 | B | -0.0430 | -0.0439 | 99.3212 | 158 | 41 | 51 |

A and B agree with each other on 99.5790% (BS1) and 99.4458% (BS32)
of predictions. B has slightly higher measured Accuracy, Macro-F1, macro
precision and macro recall than A at both sizes; A agrees more often with FP32.
Neither variation should be interpreted as statistically significant.

### Per-language effects

The [per-language table](../results/onnx_e05/validation/run001/per_language_metrics.csv)
contains 1,880 rows (8 conditions × 235 classes), including support, precision,
recall, F1, TP/FP/FN and batch-size prediction changes. The counts below compare
per-language F1 with FP32 at the same batch size (equal within 1e-12).

| Batch | Candidate | Higher | Equal | Lower | Largest F1 decrease (pp) | Largest F1 increase (pp) |
|---:|---|---:|---:|---:|---|---|
| 1 | A | 40 | 142 | 53 | hrv: -2.4420 (n=83) | bho: +1.4337 (n=91) |
| 1 | B | 54 | 124 | 57 | hrv: -2.4420 (n=83) | lat: +1.8197 (n=92) |
| 32 | A | 40 | 137 | 58 | hrv: -2.4420 (n=83) | map-bms: +1.1677 (n=101) |
| 32 | B | 48 | 114 | 73 | hrv: -2.4420 (n=83) | glg: +1.8635 (n=92) |

Aggregate losses are small but do not imply that every language is unaffected.
The class-level changes are descriptive and depend on limited per-language support.

## Batch-composition sensitivity

On all validation examples, naturally padded BS1 and BS32 predictions were compared
by exact sample ID. The signed differences are BS32 minus BS1.

| Model | Agreement (%) | Changed labels | Accuracy delta (pp) | Macro-F1 delta (pp) |
|---|---:|---:|---:|---:|
| PyTorch | 100.0000 | 0 | 0.0000 | 0.0000 |
| ONNX FP32 | 100.0000 | 0 | 0.0000 | 0.0000 |
| A | 99.7121 | 67 | -0.0387 | -0.0315 |
| B | 99.6692 | 77 | -0.0172 | -0.0148 |

This comparison combines a batch-composition change and a possible padded-width
change. The separate 1,000-ID control held the padded width and each target's
token IDs and mask fixed, comparing mixed BS32 inputs with singleton rows.

| Model | Max absolute logit difference | Mean absolute difference | RMSE | Top-1 agreement | Top-5 set agreement |
|---|---:|---:|---:|---:|---:|
| PyTorch | 9.537e-6 | 4.516e-7 | 6.670e-7 | 1000/1000 | 1000/1000 |
| ONNX FP32 | 9.537e-6 | 8.839e-7 | 1.169e-6 | 1000/1000 | 1000/1000 |
| A | 0.895331 | 0.037609 | 0.048506 | 995/1000 | 936/1000 |
| B | 1.035513 | 0.037833 | 0.048984 | 998/1000 | 939/1000 |

Both FP32 models passed the original numerical tolerance; neither INT8 variant
passed it in this control. Quantized predictions can therefore depend on other
batch members even without a change in padding width. Dynamic quantization
scales depending on batch activations are a plausible explanation; the kernel
mechanism was not isolated. A has fewer full-cohort batch-dependent top-1 changes;
B has fewer changes in the smaller fixed-width control and smaller aggregate
metric shifts. These observations refer to different matched comparisons.

## Size and CPU efficiency

| Model | Serialized bytes | Reduction vs ONNX FP32 (%) |
|---|---:|---:|
| PyTorch training checkpoint | 8,619,504 | Not comparable; includes training state |
| ONNX FP32 | 3,003,895 | 0.00 |
| A | 2,879,145 | 4.15 |
| B | 889,982 | 70.37 |

The vocabulary is 112,918 bytes and label encoder 2,655 bytes, external to the
graphs. Actual operator coverage remains unchanged from synthetic preparation:
both INT8 variants have seven MatMulInteger operations; B additionally quantizes
the character embedding Gather. Neither is fully integer.

The timing benchmark uses 1,000 fixed validation IDs, two warmup and five timed
passes (5,000 measured examples per model per batch size). The boundary is
preencoded tensors through checked inference, excluding encoding, loading and I/O.

| Batch | Model | Median batch latency (ms) | P95 batch latency (ms) | Throughput (examples/s) |
|---:|---|---:|---:|---:|
| 1 | PyTorch | 5.2168 | 11.1449 | 162.76 |
| 1 | ONNX FP32 | 2.7907 | 7.1130 | 280.69 |
| 1 | A | 2.8152 | 6.8417 | 290.05 |
| 1 | B | 2.7979 | 6.9029 | 289.36 |
| 32 | PyTorch | 406.3306 | 427.3966 | 78.22 |
| 32 | ONNX FP32 | 213.3150 | 230.2794 | 148.65 |
| 32 | A | 212.0332 | 248.4445 | 149.08 |
| 32 | B | 212.0892 | 219.9928 | 150.96 |

ONNX FP32 substantially reduces measured latency relative to PyTorch. Neither
INT8 variant delivers a large additional throughput or median-latency improvement
over ONNX FP32 on this CPU. BS32 gives lower throughput than BS1 for this fixed
cohort, consistent with increased padding and attention cost at the maximum
length of each batch; that mechanism was not separately measured. The last batch
has eight examples and participates in the benchmark. Timings are not controlled
cross-platform or browser measurements, and no significance claim is made.
The full four-model classification passes took 789.447 s (BS32) and 410.284 s (BS1),
excluding the separate benchmark and composition control.

## Pareto review and owner-approved selection

The independent review of the predeclared axes found that neither candidate
dominates the other. B offers the much smaller graph and marginally better
measured classification quality; A has better agreement with FP32 and higher
full-validation batch agreement. B has smaller global batch deltas; the timing
advantages are mixed and comparatively small. On 2026-12-19 the owner selected
B, prioritizing the size-quality trade-off: 889,982 bytes (70.3724% reduction
relative to FP32), with observed macro-F1 of 88.5881% and 88.5733% at BS1 and BS32,
respectively (decreases of 0.0291 and 0.0439 percentage points from FP32).
The selection does not imply statistical superiority, lower latency on every
workload, or proven browser compatibility.

The selected binary is `transformer_linear_embedding.onnx` in the original
synthetic audit, SHA-256
`62ebdcb59e475830450bfc5ed0490bffeacf425d637b5a0444b92d448983dfde`.
Its identity and the roles and identities of FP32 and A are recorded in the
[new freeze manifest](../results/onnx_e05/selection/freeze_manifest.json).
Both alternatives and the original source manifests remain byte-identical.
The independent audit's `selected_variant: null` is intentionally preserved:
that audit records the pre-decision state, not the subsequent owner decision.
The original predeclared validation protocol also remains byte-identical.

B's batch dependence remains a deployment limitation (77/23,276 changed labels
for naturally padded BS1 vs BS32, and 2/1,000 in the fixed-width control).
The proposed E06 singleton-inference policy and WASM compatibility checks
require a separate owner approval before implementation. No inference on the
official test or E06 execution is authorized by this report.

## Audit and reproduction

The [aggregate evidence](../results/onnx_e05/validation/run001/) retains the
global and language metrics, provenance, source inventory, independent audit and
compact checksum inventory. The full audit is private and external:

- `Stage-7-E05-Validation-Run001-Audit.zip`, 8,300,135 bytes;
- SHA-256 `c02d193f6cc318c18c5df49cc5f62904c25c3624533eefeb694b2cda6baf7cd0`;
- original run inventory SHA-256 `6593f247371080053f627010b50d79ad23d7feb160d87ca5038e673e9c3a46ec`.

The auditor independently reconstructed every confusion matrix and metric from
saved predictions, verified sample ID/label alignment, all 1,880 CSV rows,
pairwise and batch agreement, timing statistics and controlled top-1/logit
max-difference values. All 13 listed run artifacts and archive members passed
size, SHA-256 and/or CRC verification. The original synthetic archive and a
retained copy of the training archive matched their original hashes after
execution. Thirty isolated-runtime tests passed, including E05 and held-out
evaluator regressions. All individual predictions and controlled logits remain
outside the repository.

To audit existing results without repeating inference, run from the project root
with the isolated Python environment and a fresh external output filename:

```powershell
$python = Join-Path $env:TEMP 'Language-Identification-ONNX-Feasibility-4c17cc38\venv\Scripts\python.exe'
& $python -B scripts/audit_onnx_e05_validation.py `
  --run "$env:TEMP\Stage-7-E05-Validation-Run001" `
  --output "$env:TEMP\Stage-7-E05-Validation-Reaudit.zip"
```

The evaluation entry point supports `--wili-archive` as an alternative to an
already verified training-source directory, with `--preflight-only` available
for membership and identity checks without inference. The current run used
`--authorize-validation`, the verified WiLI archive, the original training
archive, the frozen synthetic-run directory, the original manifest SHA-256 and
a fresh external output location. The `compact_onnx_e05_validation.py` script
can reproduce the compact evidence from the verified audit ZIP by providing its
SHA-256 and a new destination. Do not rerun inference merely to audit the saved
results. Keep the external archive and sidecar in durable private storage.
