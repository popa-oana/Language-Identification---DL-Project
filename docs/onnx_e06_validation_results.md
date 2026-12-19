# E06 - CPU and browser validation: Run 001

## Scope and integrity

The owner authorized real-validation E06 following review of the synthetic results. The
[execution protocol](onnx_e06_validation_protocol.md), [E05 freeze](../results/onnx_e05/selection/freeze_manifest.json)
and [synthetic report](onnx_e06_synthetic_results.md) define the conditions. No model was
trained, exported again or modified; no official-test text was opened or evaluated.
The original WiLI-2018 archive matched SHA-256
`727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f`
and MD5 `3dc5bd41587811ad6b0d04ae2f235f84`. Only the two original training
members were extracted and verified. Exactly 23,276 validation examples and 235
classes were reconstructed in the fixed manifest order. Independent Python
reconstruction and each browser's normalized SHA-256 and token-ID verification
matched the source and frozen mappings for every row in both batch conditions.
The first 1,000 sorted validation IDs match E05 exactly (SHA-256
`c88e8cfcd204b27dc912a53c98de9af3b7a70c9bd9176d408bc04075836e34eb`).
Batch size 1 is the primary unpadded interactive policy; BS32 is a separate
controlled sensitivity condition, including the final smaller batch.

## Runtime and model identities

| Asset | Bytes | SHA-256 |
|---|---:|---|
| ONNX FP32 | 3,003,895 | `b53ea06697797fc2ffa6af06657231ff1bec23055249789f74f67cdfbba2d2ef` |
| INT8 B | 889,982 | `62ebdcb59e475830450bfc5ed0490bffeacf425d637b5a0444b92d448983dfde` |

CPU: Windows 10 build 19045, Python 3.12.10, NumPy 2.5.5, ONNX Runtime 1.23.2,
AMD64 (16 logical CPUs), CPUExecutionProvider, one intra-op and one inter-op thread,
sequential execution, all graph optimizations. Chrome and Edge executed the frozen
ONNX Runtime Web 1.23.2 WASM SIMD runtime with one thread, proxy disabled,
cross-origin isolation, and all graph optimizations. Their reduced user agents
reported respectively Chrome/159.0.0.0 and Edg/159.0.0.0. Native Chrome and Edge
windows were independently observed. Installed executable versions observed after
the run were Chrome 159.0.8154.108 and Edge 159.0.4402.55. Both browser runs used
verified local assets on 127.0.0.1. No remote inference was used. No new packages
were installed. The browsers were run sequentially after CPU, with one fresh
document per model; OS/browser process cache, temperature and background workloads
were not experimentally controlled.

## Classification results

All metrics below are percentages; fixed macro averaging across the 235 classes.
Each row has 23,276 examples. Per-language precision, recall and F1 (including
support and error counts) are available in the [per-language CSV](../results/onnx_e06/validation/run001/per_language_metrics.csv).

| Runtime | Model | BS | Accuracy | Macro-F1 | Macro precision | Macro recall |
|---|---|---:|---:|---:|---:|---:|
| CPU | FP32 | 1 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| CPU | FP32 | 32 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| CPU | B | 1 | 88.5075 | 88.5881 | 89.2197 | 88.5148 |
| CPU | B | 32 | 88.4903 | 88.5733 | 89.2050 | 88.5038 |
| Chrome | FP32 | 1 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| Chrome | FP32 | 32 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| Chrome | B | 1 | 88.5075 | 88.5870 | 89.2147 | 88.5147 |
| Chrome | B | 32 | 88.4903 | 88.5738 | 89.2060 | 88.5038 |
| Edge | FP32 | 1 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| Edge | FP32 | 32 | 88.5333 | 88.6172 | 89.2373 | 88.5403 |
| Edge | B | 1 | 88.5075 | 88.5870 | 89.2147 | 88.5147 |
| Edge | B | 32 | 88.4903 | 88.5738 | 89.2060 | 88.5038 |

## Same-graph CPU-WASM numerical and prediction agreement

Top-5 compares sets of five labels with stable class-ID tie breaking. Allclose uses
`atol=2e-5, rtol=1e-4` relative to the reference CPU logits. The table shows each
CPU-to-browser comparison; both browsers yielded exactly equal float32 logits
for both graphs at each batch size. Agreement is not accuracy.

| Graph | BS | Browser | Top-1 agreement | Top-5 set agreement | Allclose rows | Max abs. | MAE | RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | Chrome | 23,276/23,276 | 23,276/23,276 | 23,276/23,276 | 9.5367432e-06 | 5.0729124e-07 | 6.8493926e-07 |
| FP32 | 1 | Edge | 23,276/23,276 | 23,276/23,276 | 23,276/23,276 | 9.5367432e-06 | 5.0729124e-07 | 6.8493926e-07 |
| FP32 | 32 | Chrome | 23,276/23,276 | 23,276/23,276 | 23,276/23,276 | 1.5258789e-05 | 9.0067175e-07 | 1.1850419e-06 |
| FP32 | 32 | Edge | 23,276/23,276 | 23,276/23,276 | 23,276/23,276 | 1.5258789e-05 | 9.0067175e-07 | 1.1850419e-06 |
| B | 1 | Chrome | 23,260/23,276 | 22,964/23,276 | 8,128/23,276 | 1.3968434 | 0.0095729512 | 0.019564668 |
| B | 1 | Edge | 23,260/23,276 | 22,964/23,276 | 8,128/23,276 | 1.3968434 | 0.0095729512 | 0.019564668 |
| B | 32 | Chrome | 23,271/23,276 | 23,183/23,276 | 17,818/23,276 | 1.1796684 | 0.0027116949 | 0.009895685 |
| B | 32 | Edge | 23,271/23,276 | 23,183/23,276 | 17,818/23,276 | 1.1796684 | 0.0027116949 | 0.009895685 |

INT8 B changes 16 Top-1 predictions between CPU and either browser at BS1;
three CPU-only correct and three browser-only correct predictions leave global
accuracy unchanged. At BS32, five Top-1 predictions change without a change in
correctness counts. The small macro-F1 changes are not claims of statistical
significance. Full paired comparisons (including B versus FP32 within each
runtime, correctness transitions and percentage-point deltas) are available in
[paired_comparisons.csv](../results/onnx_e06/validation/run001/paired_comparisons.csv).

## Batch sensitivity

| Runtime | Graph | BS1-to-BS32 Top-1 changes / 23,276 | Top-5 set changes | Max abs. | Macro-F1 delta (pp) |
|---|---|---:|---:|---:|---:|
| CPU | FP32 | 0 | 0 | 1.1444092e-05 | +0.000000 |
| CPU | B | 77 | 1446 | 1.494621 | -0.014803 |
| Chrome | FP32 | 0 | 0 | 7.6293945e-06 | +0.000000 |
| Chrome | B | 75 | 1421 | 0.44199324 | -0.013253 |
| Edge | FP32 | 0 | 0 | 7.6293945e-06 | +0.000000 |
| Edge | B | 75 | 1421 | 0.44199324 | -0.013253 |

The fixed-width benchmark comparison isolates co-batch composition from increased
padding length; singleton and mixed inputs retain the same padded width and mask.

| Runtime | Graph | Top-1 changes / 1,000 | Top-5 set changes | Max abs. | RMSE |
|---|---|---:|---:|---:|---:|
| CPU | FP32 | 0 | 0 | 9.5367432e-06 | 1.1685701e-06 |
| CPU | B | 2 | 61 | 1.0355129 | 0.048984244 |
| Chrome | FP32 | 0 | 0 | 0 | 0 |
| Chrome | B | 1 | 55 | 0.36897063 | 0.047474739 |
| Edge | FP32 | 0 | 0 | 0 | 0 |
| Edge | B | 1 | 55 | 0.36897063 | 0.047474739 |

No specific quantization kernel is established as the sole cause. BS1 remains
the approved interactive policy, not a guarantee of CPU-WASM equivalence.

## Efficiency measurements

Loading phases are reported separately (ms). CPU reads the graph from disk;
browser fetches from the local server. Mapping load is recorded for browsers
only. Each graph has a new session; OS cache is not guaranteed cold.

| Runtime | Graph | Read/fetch | SHA-256 | Session creation | Mapping load | First inference |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | FP32 | 2.869 | 3.388 | 39.897 | N/A | 4.583 |
| CPU | B | 0.790 | 1.000 | 53.333 | N/A | 4.847 |
| Chrome | FP32 | 35.300 | 7.215 | 459.480 | 20.275 | 75.200 |
| Chrome | B | 30.115 | 1.850 | 207.225 | 16.705 | 8.910 |
| Edge | FP32 | 69.660 | 7.150 | 513.420 | 36.290 | 87.730 |
| Edge | B | 15.785 | 1.885 | 258.520 | 34.420 | 17.885 |

Model-only warm timing uses two complete warmups and five timed passes over the
same 1,000-example cohort: 5,000 BS1 or 160 BS32 batch observations (including
five final smaller batches). The end-to-end BS1 condition includes raw-input
normalization/tokenization, checked inference and Top-5 decoding, excluding
loading, transport and page rendering. Throughput is total examples / summed
timed latency, not end-to-end wall-clock throughput. P95 uses nearest rank.

| Runtime | Graph | Condition | Median (ms/batch) | P95 (ms/batch) | Examples/s |
|---|---|---|---:|---:|---:|
| CPU | FP32 | model_bs1 | 2.792 | 7.199 | 284.18 |
| CPU | FP32 | model_bs32 | 216.400 | 228.524 | 147.52 |
| CPU | FP32 | end_to_end_bs1 | 3.458 | 8.234 | 236.81 |
| CPU | B | model_bs1 | 2.757 | 6.708 | 294.03 |
| CPU | B | model_bs32 | 212.679 | 219.782 | 151.15 |
| CPU | B | end_to_end_bs1 | 3.382 | 7.864 | 243.22 |
| Chrome | FP32 | model_bs1 | 6.043 | 16.685 | 127.90 |
| Chrome | FP32 | model_bs32 | 470.085 | 518.710 | 68.15 |
| Chrome | FP32 | end_to_end_bs1 | 5.652 | 14.240 | 139.96 |
| Chrome | B | model_bs1 | 4.817 | 12.585 | 161.66 |
| Chrome | B | model_bs32 | 388.105 | 396.820 | 82.24 |
| Chrome | B | end_to_end_bs1 | 5.032 | 12.895 | 155.89 |
| Edge | FP32 | model_bs1 | 7.065 | 18.750 | 110.38 |
| Edge | FP32 | model_bs32 | 523.055 | 545.705 | 60.82 |
| Edge | FP32 | end_to_end_bs1 | 7.025 | 17.260 | 112.94 |
| Edge | B | model_bs1 | 2.180 | 6.190 | 342.49 |
| Edge | B | model_bs32 | 205.750 | 212.110 | 154.87 |
| Edge | B | end_to_end_bs1 | 2.325 | 6.400 | 326.11 |

Edge FP32 reported a hidden-to-visible interval of about 1.54 s near the end
of its run; Edge B reported an approximately 0.285 ms interval early in its
run. Chrome reported no visibility change. The markedly lower Edge B latency
and the fact that some separately measured end-to-end medians are below
model-only medians demonstrate the limits of these non-interleaved timing
passes: background scheduling, runtime and thermal/cache state may differ.
No general browser ranking, hardware-independent speed-up, isolated cold
load estimate or final deployment decision is inferred. The raw timing
observations and visibility event records are preserved in the audit.

## Reproducibility and audit

The aggregate files are in [results/onnx_e06/validation/run001/](../results/onnx_e06/validation/run001/).
Reconstruct the private input bundle from the verified original WiLI archive
with `scripts/evaluate_onnx_e06_validation.py --authorize-validation --bundle <fresh-external-directory> prepare --wili <original-archive> --synthetic <verified-E06-synthetic-audit>`.
Under separate execution approval, use the same script's `cpu --model FP32`
and `cpu --model B` commands, followed sequentially by
`node scripts/run_onnx_e06_validation.mjs --authorize-validation --bundle <bundle> --browser Chrome`
and the corresponding Edge command. Use the printed loopback address in the
specified native browser and leave its page visible. Each browser automatically
executes FP32 then B. Preserve completed evidence rather than repeating
experiments. Recalculate metrics without inference using
`scripts/audit_onnx_e06_validation.py --bundle <bundle> --compact <fresh-repository-output> --archive <fresh-external-zip>`.

| External audit artifact | Value |
|---|---|
| Filename | `Stage-7-E06-Validation-Run001-Audit.zip` |
| Size | 254,554,496 bytes |
| SHA-256 | `a8f7a301834c86babb0e3ee3ea063dead6b266c3bb372a0233567819440f63bb` |

The archive retains per-example logits, membership, raw timing samples, request
logs, environment reports, source fingerprints, aggregate CSV/JSON and its
internal integrity inventory. Raw texts and encoded input files remain outside
the repository and audit ZIP. The compact inventory records the external
archive identity and the SHA-256 of every aggregate artifact. All 12 conditions
completed, all six runtime/model reports were error-free, and audit recalculation
did not rerun inference. The archive and its sidecar must remain outside Git.
Only the authorized E06 validation experiment and evidence export have been
completed. Final deployment interpretation, quantized held-out evaluation and
later experiments remain pending owner review.
