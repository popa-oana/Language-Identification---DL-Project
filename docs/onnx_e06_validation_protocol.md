# E06 - Validation-only CPU and browser execution protocol

Owner approval: 2026-12-19, following synthetic Run 001 and explicit review
of the INT8 B numerical and batch-composition limitations. The historical
[E06 plan](onnx_e06_plan.md) and [synthetic report](onnx_e06_synthetic_results.md)
remain unchanged. No official-test evaluation, training, graph changes,
alternative quantization, or final deployment decision is authorized.

## Conditions and data

- Verify the original WiLI-2018 ZIP SHA-256 and MD5, and open only the original
  `x_train.txt` and `y_train.txt` members. Verify their hashes and the frozen
  training/validation manifest. Select exactly the 23,276 validation examples,
  235 fixed classes, in manifest order; verify each normalized text hash.
- Verify the E05 freeze and final E06 synthetic audit and all used assets.
  Reuse the exact FP32 and B graphs, mappings, and ONNX Runtime 1.23.2 CPU
  and Web assets. Use CPUExecutionProvider (one intra/inter-op thread,
  sequential execution, all graph optimizations), or WASM SIMD (one thread,
  proxy disabled, all graph optimizations). Record actual browser identity,
  versions, OS and hardware. No silent fallback or remote inference.
- Primary interactive condition: BS1, natural effective length 1–512
  Unicode code points, no extra padding. As a secondary batch-sensitivity
  condition, evaluate BS32 (last smaller batch retained) in the same fixed
  order using natural right padding. The same tensors and labels are used
  for all runtimes and graphs. Validate browser-produced token IDs against
  independently prepared Python rows before inference. Masks are IDs != 0.
- Report accuracy, macro-F1, macro precision/recall with all 235 labels
  (zero division = 0), support and per-language precision/recall/F1; same-
  graph CPU-WASM and within-runtime B-vs-FP32 paired correctness counts,
  Top-1 and stable Top-5 set agreement, max/mean absolute differences, RMSE
  and allclose using `atol=2e-5, rtol=1e-4` (reference on the right-hand side
  of the tolerance expression). Report the fraction of sample rows meeting
  tolerance, not only a whole-corpus Boolean. First class wins ties.

## Timing and batch-composition control

Use the fixed first 1,000 lexicographically sorted validation IDs, as in E05.
Report per-model file read/fetch, SHA-256 verification, session initialization,
and first inference separately. Use a fresh browser document for each graph
and no-store HTTP responses; this measures a new document/runtime session,
not a guaranteed cold OS filesystem or browser process cache. Avoid concurrent
benchmarks. Record browser visibility; timer resolution and scheduling remain
limitations. CPU loading uses verified in-memory model bytes.

For BS1 and BS32, time checked inference on preencoded IDs/masks, using two
complete warmup passes and five timed passes over the benchmark cohort.
Separately time BS1 raw-input encoding, checked inference and Top-5 decoding
in the same session and cohort (two warmups, five timed passes). Report raw
batch latency distributions (median and nearest-rank p95) and aggregate
throughput, excluding transfer, persistence and page rendering. These are
descriptive platform-specific measurements, not controlled hardware-independent
speed-up estimates.

Compare BS1 versus BS32 over the full validation split. On the same benchmark
cohort, additionally compare mixed BS32 outputs with singletons held at the
exact same padded width and mask for both graphs and all runtimes. This separates
padding-width changes from the co-batch effect, without attributing differences
to a particular kernel. Preserve paired outputs for independent recalculation.

## Evidence and stopping rule

Run each browser/graph separately with verified browser identity; record
partial, invalid or failed runs without relabeling them as successes. Require
complete aligned logits before calculating a comparison. Retain private
per-example logits, IDs, timings, source fingerprints, configuration, integrity
manifests and ZIP sidecar outside Git. Keep raw text and encoded fixtures in the
private temporary execution directory only; the audit records their hashes
and reconstruction procedure rather than redistributing the dataset. Integrate
only aggregate metrics and timing summaries. No final candidate conclusion
or official held-out evaluation is permitted by this approval.
