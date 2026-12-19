# E06 - ONNX Runtime Web deployment plan

**Status (2026-12-19): prepared for owner review; execution not authorized or started.**
This plan follows the [research plan](research_plan.md), the completed
[E05 validation experiment](onnx_e05_validation_results.md), and the
[owner-approved E05 model freeze](../results/onnx_e05/selection/freeze_manifest.json).
It does not authorize inference, installation, browser execution, an official-test
evaluation, a re-export, or a new quantization experiment.

## 1. Frozen candidates and experimental scope

Use the exact original single-file ONNX opset-18 graphs from the E05 synthetic
archive. Verify archive and member SHA-256 values and lengths against the freeze
before use. The checkpoint, vocabulary (10,363 tokens including PAD and UNK),
235-class label encoder, and normalization policy are unchanged.

| Role | ONNX member | Bytes | SHA-256 |
|---|---|---:|---|
| Primary E06 quantized candidate | `transformer_linear_embedding.onnx` | 889,982 | `62ebdcb59e475830450bfc5ed0490bffeacf425d637b5a0444b92d448983dfde` |
| Numerical and deployment reference | `transformer_fp32.onnx` | 3,003,895 | `b53ea06697797fc2ffa6af06657231ff1bec23055249789f74f67cdfbba2d2ef` |
| Documented alternative, not selected | `transformer_linear.onnx` | 2,879,145 | `4549d6d6f48e1fccdf2c6d171e75cf9c330af6b9d11defcce4eced7190db2f65` |

Start with FP32 and B. A is retained for diagnosis or an explicitly approved
alternative evaluation if B fails; no automatic replacement or graph modification.
The E05 decision is based on validation quality and size, not on proven browser
support. The remaining E05 official/non-overlap evaluation is pending separate
authorization. E06 synthetic checks and any subsequent validation evaluation
must be approved separately; neither may access official-test text.

## 2. Runtime baseline and operator compatibility gate

Propose ONNX Runtime Web **1.23.2** with WASM SIMD, one thread and explicitly
requested WASM execution provider, matching the preliminary Stage 6.8.1.4
environment as closely as possible. Pin the exact JavaScript package and WASM
assets, record their SHA-256, runtime/build, browser and OS versions, CPU,
hardware concurrency, SIMD capability and cross-origin isolation state. Use
local HTTP serving on loopback and local dependencies, with no silent CDN
replacement, no GPU-provider fallback and no remote prediction service.
The previously tested Chrome 158.0.8127.109 version is historical evidence,
not an assumption about the current browser. Chrome is the first proposed
browser, Edge is a required portability attempt (previously unverified), and
Firefox is an additional portability target if available. Record unavailable
browsers as such, not as passes. Any runtime or configuration change requires
a documented compatibility assessment and owner approval before adoption.

### Static compatibility checklist (based on E05 inventory)

The preserved [B graph inventory](../results/onnx_e05/preparation/run001/linear_embedding_graph.json)
identifies critical serialized operators below. It does not prove that the
trained graph can execute those kernels in the pinned WASM build.

| Operator or path | Recorded property in B | Planned check |
|---|---|---|
| `MatMulInteger` | 7 nodes; quantized linear projections | Confirm version-specific WASM kernel/type support (including UINT8 activations, INT8 weights, zero points and INT32 accumulations); execute complete model |
| `DynamicQuantizeLinear` | 5 nodes | Confirm UINT8 dynamic activation quantization, scale and zero-point handling; compare CPU and WASM outputs |
| `Gather` + `DequantizeLinear` | 1 quantized embedding Gather with UINT8 initializer, followed by dequantization | Confirm supported Gather index/initializer types and dequantization; test ordinary, UNK and maximum valid IDs |
| `MatMul`, `LayerNormalization`, `Softmax`, `Erf` | Floating-point attention and remaining nonlinear paths | Inspect actual graph domains/opset, attributes and types; test all shapes/masks |
| Shape/mask and supporting operators | Dynamic shapes, INT64 IDs and Boolean masks | Check every remaining operator and input/output type, including Cast, Reshape, Where, Shape, Slice, ReduceSum and broadcasting |

When E06 is authorized, statically enumerate **every** operator/domain/opset,
initializer data type, attribute and input/output contract in the exact hashed
graphs. Review the pinned runtime's version-specific kernel/build evidence
and official [Web documentation](https://onnxruntime.ai/docs/tutorials/web/)
and [operator kernel documentation](https://onnxruntime.ai/docs/reference/operators/OperatorKernels.html).
Mark unknown or unverified combinations explicitly. Confirm practical support
with actual session creation and successful inference on all approved synthetic
cases for each graph and browser. Capture session initialization, provider,
errors/warnings and outputs, including failures for specific shapes/types.
Static operator lists and successful session creation alone are insufficient;
execution of the complete frozen graph producing valid finite `[B, 235]` logits
is the practical gate. Do not equate serialized INT8 operators with an entirely
INT8 model or claim kernel-level acceleration without direct evidence.

Prior evidence from the **untrained Full Small** experiment with the same
runtime version: Chrome executed all 162/162 cases; FP32 met the numerical
and structural criteria, but quantized strict same-graph CPU-WASM parity failed;
Edge did not reach inference. These findings do not establish trained-model
compatibility. If B fails, preserve the error and the original graph; stop for
review of alternatives (A or FP32, or a separately approved compatible
representation). Never silently re-export, re-quantize or change the backend.

## 3. Shared preprocessing and model contract

Use identical Python and JavaScript fixtures derived from the frozen
preprocessing (not from official-test examples). Verify the NFC result,
Python `str.split()` whitespace semantics (not JavaScript `\s` or `trim()`
without parity checks), one ASCII space for whitespace runs, preservation of
case/punctuation, strict Unicode validity and the exact first 512 Unicode code
points after normalization. Reject empty normalized inputs and unpaired
surrogates; count Unicode code points, not UTF-16 code units. Test decomposed
accents, whitespace including U+001C-U+001F and U+FEFF, multiple scripts,
supplementary characters, unknown characters, and 511/512/513-point boundaries.
Use immutable vocabulary and label mappings, PAD=0, UNK=1, no new learned
preprocessing; right-pad only for batched inputs. Preserve `nan` as a language
code. Reject invalid rank/dtypes/ranges, mask mismatch and entirely PAD rows.
Check runtime tensor type support for INT64 IDs and Boolean masks, then build
matching `[B,T]` arrays, with `1 <= T <= 512`, IDs 0–10,362 and the exact mask
`input_ids != 0`. Require finite FP32 `[B,235]` logits; choose first maximum on
exact ties and stable descending order for top-5. Include malformed-input and
mapping round-trip tests.

## 4. Numerical and structural parity protocol (proposed)

- Reuse all 20 archived E05 synthetic cases (87 sample evaluations), with
  their exact input tensors and CPU same-graph logits. Distinguish original
  singletons from repeated structural comparisons. Validate raw text fixtures
  separately from direct tensor fixtures. Additional cases, if needed, must be
  scripted, deterministic, separately identified and justified.
- Compare browser FP32 vs CPU FP32 and browser B vs CPU B on identical tensors;
  compare browser B vs browser FP32 as a separate quantization comparison.
  Report max/mean absolute differences, RMSE, allclose (`atol=2e-5`,
  `rtol=1e-4`), top-1 and top-5 set agreement for each case and overall.
  Require FP32 finite outputs, exact top-1 and allclose on all synthetic cases
  as the proposed FP32 parity gate; failures block further evaluation.
  Report B same-graph drift at the same tolerance, but do not assume strict
  INT8 allclose or establish an arbitrary numerical acceptance margin. B
  differences require owner review before further validation/deployment.
- Repeat identical inputs, test batch composition, permutation, duplicates,
  added right padding and unequal lengths, including the original seven
  structural relations. Report finite output and errors, repeatability,
  agreement and numeric drift independently of aggregate classification quality.
- E05 observed 77/23,276 B predictions changed between BS1 and BS32; even with
  identical padded width, B changed 2/1,000 labels when moving from singleton
  to mixed batches. Therefore propose BS1, unpadded beyond the effective text
  length, as the initial interactive inference policy, subject to owner approval
  before implementation. This limits co-batch dependence but is not a guarantee
  of CPU-WASM numerical parity. Test BS32 separately; never present results from
  variable co-batching as the fixed singleton deployment policy.

## 5. Conditional validation and benchmarking

Only after synthetic review and explicit authorization, use the fixed 23,276
validation IDs and unchanged mapping for paired CPU/WASM FP32 and B evaluation.
Use validation only, with the same input tensors for the same condition; keep
text and per-example predictions private and outside Git. Proposed primary
classification condition is BS1, with BS32 as a separately reported sensitivity
condition. Report accuracy, macro-F1/precision/recall, support, agreement with
same-graph CPU and within-browser FP32, paired correctness counts and per-language
metrics. Keep official/non-overlap test evaluation pending a distinct approval.

Use the exact E05 fixed 1,000-ID benchmark cohort for model-only paired timings,
with two warmup and five timed passes at BS1 and BS32 if authorized. Record
asset bytes (model, tokenizer tables, runtime assets separately), cold loading
and session creation time, first inference, median and p95 warm inference latency,
throughput and raw timings. Separately measure user-facing tokenization +
inference + decoding latency; declare timing boundaries and avoid mixing cold
and warm timings or claiming direct desktop/browser speed comparability.
Record browser environment and repeat conditions rather than assuming a
universal speed advantage. No latency acceptance margin is set in advance;
review measured trade-offs with the owner.

## 6. Future demonstration and audit deliverables

After compatibility and parity review, prepare a minimal client-side web
demonstration that imports the shared tokenizer/mapping modules and executes
the frozen graph locally with the approved batch policy. No input text may be
sent to a prediction server; verify network behavior during an authorized
demo test. Provide clear input validation and execution failure feedback.
FP32 remains the reference; if B is incompatible, document the failure rather
than silently deploying an alternative. An alternative deployment decision
requires approval. Do not publish models/assets or private inputs by default.

Planned evidence: reproducible dependency lock, hashed graph/asset references,
operator compatibility matrix by browser and graph, preprocessing fixture results,
per-case numerical parity and structural records, error logs, environment capture,
aggregate classification and timing reports (if authorized), and SHA-256 audit
manifest. Preserve raw prediction and inference data outside Git.

**Approval gates:** (1) authorize the synthetic-only E06 implementation and
operator/runtime checks using the frozen candidates and proposed runtime/matrix;
(2) review compatibility/parity and approve the singleton deployment policy and
any real-validation experiment; (3) approve the demonstration and any alternative
graph if needed. No official-test execution is authorized by E05 selection or
this plan.
