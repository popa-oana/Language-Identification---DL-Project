# Stage 7 - ONNX export, quantization and browser deployment conclusions

**Status:** E05 and E06 complete within the owner-authorized validation scope;
deployment decision documented on 2026-12-20, subject to owner approval of this
closure report. This report consolidates existing audited evidence only. No
inference, training, model export or modification was performed during closure.

## 1. Experimental scope and evidence

The reference was the frozen Full Tiny Transformer, seed 42, best epoch 18,
exported at ONNX opset 18. E05 compared PyTorch, ONNX FP32 and dynamic INT8
variants A (linear) and B (linear plus character embedding). E06 compared the
same frozen FP32 and B graphs on ONNX Runtime CPU and ONNX Runtime Web in
Chrome and Microsoft Edge, using WASM SIMD and one thread. All eight E05 and
12 E06 validation conditions used the same 23,276 fixed validation examples
and 235 labels at batch sizes 1 and 32. The primary interactive condition is
batch size 1 (BS1); BS32 is a separate sensitivity condition. Macro metrics
use the fixed class set. No quantized-model official or non-overlap test
evaluation has been performed; that part of the original research plan
requires separate authorization and is outside this closure.

Sources: [E05 validation and selection](onnx_e05_validation_results.md),
[E06 synthetic checks](onnx_e06_synthetic_results.md),
[E06 validation results](onnx_e06_validation_results.md),
[E05 freeze manifest](../results/onnx_e05/selection/freeze_manifest.json),
[E05 aggregate evidence](../results/onnx_e05/validation/run001/) and
[E06 aggregate evidence](../results/onnx_e06/validation/run001/).

## 2. Predictive performance and storage trade-off

All classification scores are percentages. The E06 CPU results reproduce
the corresponding E05 ONNX classification results. Both browser runs
yielded exactly the same float32 logits for the tested graphs and batches.

| Experiment and runtime | Model | BS1 Accuracy | BS1 Macro-F1 | BS1 Macro precision | BS1 Macro recall | BS32 Accuracy | BS32 Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| E05 CPU | PyTorch | 88.5333 | 88.6172 | 89.2373 | 88.5403 | 88.5333 | 88.6172 |
| E05/E06 CPU | ONNX FP32 | 88.5333 | 88.6172 | 89.2373 | 88.5403 | 88.5333 | 88.6172 |
| E05 CPU | INT8 A | 88.4989 | 88.5675 | 89.1923 | 88.5057 | 88.4602 | 88.5360 |
| E05/E06 CPU | INT8 B | 88.5075 | 88.5881 | 89.2197 | 88.5148 | 88.4903 | 88.5733 |
| E06 Chrome and Edge | ONNX FP32 | 88.5333 | 88.6172 | 89.2373 | 88.5403 | 88.5333 | 88.6172 |
| E06 Chrome and Edge | INT8 B | 88.5075 | 88.5870 | 89.2147 | 88.5147 | 88.4903 | 88.5738 |

At BS1, B loses 0.0258 percentage points (pp) in accuracy and 0.0291 pp in
macro-F1 relative to CPU FP32; the corresponding browser losses are 0.0258
and 0.0302 pp. PyTorch and ONNX FP32 agree on every validation Top-1 label
at both batch sizes; this is classification parity, not bitwise logit
equivalence. Although the global differences are small, the E05 BS1
per-language comparison of B with FP32 found 54 higher, 124 equal and 57
lower F1 scores (equality within 1e-12); for `hrv` the observed decrease
was 2.4420 pp with 83 examples. These results do not demonstrate statistical
significance or generalization to arbitrary text.

| Graph | Serialized bytes | Reduction from FP32 | SHA-256 |
|---|---:|---:|---|
| ONNX FP32 | 3,003,895 | 0.00% | `b53ea06697797fc2ffa6af06657231ff1bec23055249789f74f67cdfbba2d2ef` |
| INT8 A | 2,879,145 | 4.15% | `4549d6d6f48e1fccdf2c6d171e75cf9c330af6b9d11defcce4eced7190db2f65` |
| INT8 B | 889,982 | 70.37% | `62ebdcb59e475830450bfc5ed0490bffeacf425d637b5a0444b92d448983dfde` |

Both INT8 variants contain seven MatMulInteger operations; B additionally
quantizes the character embedding Gather. Neither graph is fully integer.
The frozen vocabulary (112,918 bytes) and label encoder (2,655 bytes) bring
the graph-plus-mapping sizes to 3,119,468 bytes for FP32 and 1,005,555 bytes
for B (67.77% reduction). The runtime assets, application code, browser
memory use and network transfer are not included in that reduction. The
8,619,504-byte training checkpoint contains training state and is not a
like-for-like deployment size comparator.

B was selected in E05 under the approved Pareto criteria: it is much
smaller and has marginally higher measured classification metrics than A,
whereas A has higher Top-1 agreement with FP32 (99.5403% versus 99.4286%
at BS1) and fewer full-cohort batch-dependent Top-1 changes. Neither
dominates on all criteria. A remains a documented CPU candidate, not an
E06 browser-validated deployment alternative.

## 3. CPU-WASM equivalence and batch sensitivity

E06 executed both graphs in each browser. All 18 synthetic preprocessing
checks and 15 input/mapping contract checks passed in each. Across all
validation rows, normalized text hashes and token IDs were independently
verified. Synthetic FP32 passed 20/20 strict numerical comparisons; B
passed 8/20, although both graphs agreed on all 87 synthetic sample Top-1
predictions. The full validation same-graph comparisons below apply to
each browser independently. Top-5 denotes set agreement; allclose uses
`atol=2e-5, rtol=1e-4` relative to CPU logits.

| Graph | Batch | Top-1 agreement | Top-5 set agreement | Allclose rows | Maximum absolute logit difference |
|---|---:|---:|---:|---:|---:|
| FP32 | 1 | 23,276/23,276 | 23,276/23,276 | 23,276/23,276 | 9.5367432e-06 |
| FP32 | 32 | 23,276/23,276 | 23,276/23,276 | 23,276/23,276 | 1.5258789e-05 |
| B | 1 | 23,260/23,276 | 22,964/23,276 | 8,128/23,276 | 1.3968434 |
| B | 32 | 23,271/23,276 | 23,183/23,276 | 17,818/23,276 | 1.1796684 |

For B at BS1, Top-1 agreement is 99.9313%, Top-5 set agreement is 98.6596%
and only 34.9201% of rows satisfy strict allclose. Six correctness
transitions (three CPU-only correct and three browser-only correct) leave
accuracy unchanged despite 16 different predicted labels. FP32 satisfies
strict numerical parity in the tested conditions; B does not. High
prediction agreement is not equivalent to numerical parity.

| Runtime and graph | BS1 to BS32 Top-1 changes / 23,276 | Fixed-width Top-1 changes / 1,000 | Fixed-width Top-5 set changes / 1,000 |
|---|---:|---:|---:|
| CPU FP32 | 0 | 0 | 0 |
| CPU INT8 A (E05) | 67 | 5 | 64 |
| CPU INT8 B | 77 | 2 | 61 |
| Chrome FP32 | 0 | 0 | 0 |
| Chrome INT8 B | 75 | 1 | 55 |
| Edge FP32 | 0 | 0 | 0 |
| Edge INT8 B | 75 | 1 | 55 |

Each browser B run also had 1,421 Top-5 set changes between BS1 and BS32;
CPU B had 1,446. Macro-F1 fell by 0.0133 pp in each browser and 0.0148 pp
on CPU when changing to BS32. The fixed-width control kept the target
token IDs, mask and padded width unchanged, demonstrating sensitivity to
co-batch composition independently of increased padding. Dynamic activation
scaling is a possible explanation, not an isolated causal finding. A
singleton interactive request prevents mixing different texts in one
batch; it does not eliminate the measured CPU-WASM drift.

## 4. Latency, throughput and loading

E05 CPU BS1 median model-only latency was 5.2168 ms for PyTorch, 2.7907 ms
for ONNX FP32, 2.8152 ms for A and 2.7979 ms for B. Corresponding
throughputs were 162.76, 280.69, 290.05 and 289.36 examples/s. ONNX FP32
improves the measured CPU latency over PyTorch; INT8 B provides no large
additional CPU speed advantage in E05.

E06 timing uses the same fixed 1,000 validation IDs as E05, with two
warmup passes and five timed passes. Model-only timing uses preencoded
inputs. End-to-end timing includes normalization, tokenization, checked
inference and Top-5 decoding, but not loading, transport or rendering.
The following BS1 medians and P95s are in milliseconds; throughput is
examples per second of summed model-only measured latency.

| Runtime | Graph | Model median | Model P95 | Model throughput | End-to-end median | Session creation |
|---|---|---:|---:|---:|---:|---:|
| CPU | FP32 | 2.792 | 7.199 | 284.18 | 3.458 | 39.897 |
| CPU | B | 2.757 | 6.708 | 294.03 | 3.382 | 53.333 |
| Chrome | FP32 | 6.043 | 16.685 | 127.90 | 5.652 | 459.480 |
| Chrome | B | 4.817 | 12.585 | 161.66 | 5.032 | 207.225 |
| Edge | FP32 | 7.065 | 18.750 | 110.38 | 7.025 | 513.420 |
| Edge | B | 2.180 | 6.190 | 342.49 | 2.325 | 258.520 |

B had lower measured BS1 model-only medians in E06, particularly in the
two browsers, and shorter browser session creation in these runs. CPU
session creation was instead longer. BS32 model-only throughput was
lower than BS1 for both graphs and all three runtimes; greater padding
and attention cost is a plausible contributor, not a separately measured
mechanism. The [E06 validation report](onnx_e06_validation_results.md)
records separate graph read/fetch, SHA-256, session creation, mapping
load and first-inference measurements, plus BS32 and full timing details.

These are descriptive measurements on one Windows 10 AMD64 laptop using
ONNX Runtime CPU and Web 1.23.2. Reduced user agents reported Chrome
159.0.0.0 and Edg/159.0.0.0; installed executable versions observed after
execution were Chrome 159.0.8154.108 and Edge 159.0.4402.55. CPU and browser
measurements were not interleaved, execution order was fixed, and operating
system/runtime caches, temperature and background workloads were not controlled. Edge
reported visibility changes during both runs, including an approximately
1.54 s hidden interval near the end of FP32; Chrome reported none.
Some separately measured end-to-end medians are below model-only
medians; subtracting them would not yield a valid preprocessing cost.
The local-loopback fetch is not a network-download benchmark, and a new
session is not necessarily a cold browser/process load. The observed
timings do not establish a general browser ranking, statistically
significant speed-up, hardware-independent benefit or production latency
guarantee. Chrome and Edge are Chromium-based; Firefox and other browsers
have not been validated. Missing Firefox evidence is not evidence that
the graphs are unsupported there.

## 5. Deployment decision

The documented default for the browser demonstration is frozen INT8 B,
batch size 1, ONNX Runtime Web 1.23.2, WASM SIMD, one thread, proxy disabled
and all graph optimizations. This decision prioritizes the large graph
size reduction and small observed validation-quality loss over exact
CPU-WASM numerical parity. It does not depend on the unusually favorable
Edge timing. Retain the frozen ONNX FP32 graph as the selectable reference
and alternative when tighter CPU-WASM agreement is the priority. INT8 A
remains an archived experimental alternative, not a browser default.

The existing [browser demonstration](../browser_e06/index.html) already
implements the B default and manual FP32 selection. A verified local
asset setup supplies the frozen graph, vocabulary and label mapping;
inference runs in the browser without sending input to a prediction
server. Use the approved NFC and whitespace normalization, the maximum
512 Unicode code-point budget, PAD ID 0, the corresponding Boolean
attention mask and frozen 235-class decoding. Process one text per
request; do not aggregate simultaneous requests into BS32. Displayed
logits must not be interpreted as calibrated probabilities. See the
[browser validation protocol](onnx_e06_validation_protocol.md) for the
reproducible configuration. The evidence supports a local demonstration
in the tested Chrome and Edge configurations, not universal browser
support or a production service-level guarantee.

## 6. Integrity and closure boundary

The four external audit ZIPs in `D:/Kaggle` were independently checked
against their SHA-256 sidecars and recorded identities, without extracting
or modifying any models. ZIP CRCs, unique member names, listed file
sizes and member SHA-256 fingerprints were verified. The compact
repository artifacts matched their integrity manifests and archived
counterparts; the E05 freeze and recorded local source fingerprints
matched. The E06 validation archive has 1,129 ZIP members, including
1,128 individually inventoried members and the inventory itself.

| External audit ZIP | Bytes | SHA-256 |
|---|---:|---|
| `Stage-7-E05-Synthetic-f6e010c6-Audit.zip` | 6,428,838 | `922d9b4157c67b562ea008da3e46f8bcafa7f3f2b69a02bf26f4ea39a9e2671e` |
| `Stage-7-E05-Validation-Run001-Audit.zip` | 8,300,135 | `c02d193f6cc318c18c5df49cc5f62904c25c3624533eefeb694b2cda6baf7cd0` |
| `Stage-7-E06-Synthetic-Run001-Final-Audit.zip` | 8,189,449 | `bd3752722ee0e494992e6972a977fa7d9087e5fe368475e56fe60843ef430a92` |
| `Stage-7-E06-Validation-Run001-Audit.zip` | 254,554,496 | `a8f7a301834c86babb0e3ee3ea063dead6b266c3bb372a0233567819440f63bb` |

The [closure integrity manifest](../results/onnx_e06/closure/integrity_manifest.json)
records the evidence and report fingerprints. All private ZIPs, sidecars,
individual predictions, logits, raw datasets and large model artifacts
remain outside Git. Existing approved experiment reports and numerical
results retain their original bytes; this document supersedes their
historical pending-decision status without altering those snapshots.
The Stage 7 documentation is ready for owner review within the authorized
validation scope. No official-test access, quantized held-out evaluation,
additional experiment, staging, commit or push was performed at closure.
