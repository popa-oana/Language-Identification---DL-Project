# Frozen ONNX held-out extension - owner-authorized protocol

Authorization: 2026-12-20, after E05/E06 selection and E07 integration.
This is a new post-selection evaluation, not a selection or tuning round.
The E05 freeze SHA-256 is
`b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e`.
Use the frozen FP32 graph (3,003,895 bytes) and INT8 B graph (889,982
bytes), with the original 235-class vocabulary/label mappings and no model
or deployment-policy changes.

The owner approved Node.js with the exact archived ONNX Runtime Web 1.23.2
WASM SIMD assets, one thread, proxy disabled, graph optimization all, BS1,
because the installed Python environments lack native ONNX Runtime. This
is neither native ORT CPU nor Chrome/Edge execution. Before opening the
official source, verify both graph and runtime fingerprints and run the
archived BS1 synthetic cases: require finite outputs, identical Top-1 to
archived Chrome for both graphs and report numerical drift and Top-5 set
agreement. The archived CPU comparison is context, not a new CPU run.
Stop on incompatibility.

Verify the original WiLI ZIP SHA-256 and MD5, the two official source
member hashes, frozen manifests, source order, labels and overlap flags
using the approved held-out loader. Normalize with the frozen Python NFC
and whitespace policy and encode the first 512 Unicode code points with
the frozen vocabulary; no extra padding at BS1. Each graph receives the
same tensors for every Official record. Evaluate exactly 117,500 rows once
per graph; derive Non-overlap (114,353) by filtering the saved pairs, not
repeating inference. No new validation/official optimization or candidate
selection. Tie-break by ascending label ID.

Report accuracy, macro-F1, macro precision/recall over all 235 labels
(undefined ratios zero), per-language scores/support, Top-1 and Top-5
set agreement, correctness transitions and signed B-minus-FP32 pp changes.
Use the paired class-stratified 2,000-replicate percentile procedure of
Stage 6.11 for the two primary metrics, with B as the first model and
FP32 as the second. Intervals are descriptive and conditional on the
observed samples; the scopes are nested. No latency ranking or browser
parity claim from this run. Preserve private IDs and Top-5 predictions
in an external audit ZIP with its checksum; do not include raw sources,
encoded input tensors, per-example predictions or model binaries in Git.
Only aggregate outputs and provenance/integrity manifests are integrated.
