# E05 validation execution and candidate review protocol

Approved before real-data inference on 2026-12-19. The owner authorized
validation-only execution and a descriptive Pareto review without arbitrary
acceptance margins. The [synthetic protocol](onnx_e05_protocol.md), frozen
checkpoint, graph bytes, preprocessing and runtime settings are unchanged.

## Predeclared conditions and selection criteria

- Use only the 23,276 fixed validation examples (235 classes) in manifest
  order. Verify the WiLI-2018 original archive and extract only its original
  training members; verify their independent SHA-256 values and the frozen
  manifests. No official-test member is opened, read or extracted.
- Compare the frozen PyTorch FP32 checkpoint, ONNX FP32, INT8 A (`linear`)
  and INT8 B (`linear_embedding`) on the same encoded batches at sizes 1
  and 32. The final short batch is retained. Use one CPU thread for each
  runtime and the previously validated versions. Fixed 235-label macro
  averaging, zero division = 0, first maximum on ties.
- ONNX FP32 is the candidate-review reference. Report Accuracy, Macro-F1,
  macro precision/recall, support and language-level precision/recall/F1,
  all pairwise prediction agreements and paired correctness counts, and
  percentage-point differences relative to FP32. Compare FP32 with PyTorch.
- Review A and B on the following independent Pareto axes: maximize Accuracy
  and Macro-F1 at both batch sizes; maximize prediction agreement with FP32
  at both sizes; maximize within-variant agreement between batch sizes and
  minimize absolute Accuracy and Macro-F1 changes across sizes; minimize
  serialized ONNX bytes and median/p95 batch latency at both sizes; maximize
  throughput. Macro precision/recall, per-language effects and paired error
  changes provide additional descriptive context rather than hidden weights.
  No single weighted score, numerical acceptance margin, significance claim
  or automatic selection is used. A candidate is Pareto-dominated only if
  another is no worse on every stated axis and strictly better on at least
  one. Small differences in measured timings are empirical, not proof of a
  true hardware-independent advantage. Final selection requires owner review.
- Use the first 1,000 lexicographically sorted validation IDs for efficiency:
  two complete warmup passes, five timed passes, rotating execution order;
  report raw batch times, median and p95 batch latency and throughput. Timing
  starts immediately before checked inference on preencoded tensors; excludes
  encoding, loading, disk I/O. It describes this CPU/runtime only, not a
  browser or end-to-end system. The checkpoint includes training state and is
  not a valid ONNX compression denominator; report it and mapping sizes separately.
- Assess batch composition separately: compare naturally padded singleton
  and batch-32 predictions across the full validation split. On the fixed
  1,000-ID efficiency cohort, additionally compare each naturally padded BS32
  tensor with its individual rows at exactly the same padded width, holding
  IDs and PAD masks constant. All four models serve as controls; report paired
  top-1 changes and numeric logit drift. This distinguishes the width change
  from the singleton-versus-mixed-batch effect, without asserting a unique
  causal kernel mechanism. No change to graph or runtime policy is made.
- Export private predictions, metrics, timing samples, controlled logits,
  data/model/code/runtime provenance, protocol fingerprint, and an integrity
  manifest and SHA-256 archive sidecar. Retain the original synthetic audit.

No training, official evaluation, selection of an INT8 variant, or E06 work
is authorized under this protocol.
