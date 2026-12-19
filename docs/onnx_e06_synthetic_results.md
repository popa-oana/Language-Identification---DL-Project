# E06 - Browser deployment: synthetic validation Run 001

**Scope:** owner-approved implementation and synthetic-only checks on 2026-12-19.
The E05 freeze is unchanged. The fixed interactive policy is WASM SIMD, one
thread, batch size 1. No development or official-test examples are used for
browser inference. This report does not authorize real-data evaluation.

## Artifact identity and execution environment

The original synthetic ZIP and the validation ZIP in `D:\Kaggle` matched their
E05 SHA-256 references (`922d9b4157c67b562ea008da3e46f8bcafa7f3f2b69a02bf26f4ea39a9e2671e`
and `c02d193f6cc318c18c5df49cc5f62904c25c3624533eefeb694b2cda6baf7cd0`).
Only the synthetic archive was opened. All ten synthetic archive members,
the frozen vocabulary/labels and graphs were independently verified; no
graph was regenerated. The E05 [freeze manifest](../results/onnx_e05/selection/freeze_manifest.json)
remains byte-identical (SHA-256 `b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e`).

| Model | Frozen file bytes | SHA-256 |
|---|---:|---|
| ONNX FP32 | 3,003,895 | `b53ea06697797fc2ffa6af06657231ff1bec23055249789f74f67cdfbba2d2ef` |
| INT8 B | 889,982 | `62ebdcb59e475830450bfc5ed0490bffeacf425d637b5a0444b92d448983dfde` |

The existing Stage 6.8.1.4 ONNX Runtime Web 1.23.2 installation was reused.
No package was installed. Its package lock and the three runtime asset hashes
match the preliminary environment. The local HTTP server binds only to 127.0.0.1.

| Runtime asset | Bytes | SHA-256 |
|---|---:|---|
| `ort.wasm.min.mjs` | 49,856 | `69751720f611e37d1ce2fa3c6ebaa80f949014752636c5f8887a63d40feadcc7` |
| `ort-wasm-simd-threaded.mjs` | 20,321 | `90a557d15c02bac4504d95b67f431d8594635ed2a0a62a7f2cd83d090ff91d3e` |
| `ort-wasm-simd-threaded.wasm` | 11,905,541 | `45eaee27761ad883742a8d4b8fce1538d60ce43b51adf1726fafccc59b8c1a15` |

The WASM binary name contains `threaded`, but the runtime was configured and
reported as `numThreads=1`, SIMD fixed and `proxy=false`. No other provider
was requested. Windows x64, 16 logical processors exposed by the browser.
CPU references are the original E05 ONNX Runtime 1.23.2 CPU logits on the
identical archived tensors, not new PyTorch or validation inference.

## Static graph compatibility

ONNX full checking and shape/type inference succeeded for each frozen graph.

| Graph | Nodes | Distinct operators | Domain/opset | Unknown tensor types after inference |
|---|---:|---:|---|---:|
| FP32 | 140 | 20 | ONNX default / 18 | 0 |
| B | 168 | 22 | ONNX default / 18 | 0 |

The full inventory records all nodes, inputs/outputs, domains, opsets,
attributes and initializer types. B contains seven `MatMulInteger` nodes
with UINT8 activation, INT8 weight and INT32 accumulation, five
`DynamicQuantizeLinear` nodes, and one quantized character-embedding
`Gather` with a UINT8 `[10363,64]` weight followed by `DequantizeLinear`.
Successful complete-model execution with WASM in a browser is practical
compatibility evidence for the tested graph and shapes, not a proof of
isolated kernel implementations, exhaustive operator input support or
kernel-level acceleration. B is not an entirely integer model.

## Synthetic preprocessing and contract verification

Thirteen valid and five invalid independent Python-to-JavaScript fixtures
cover NFC, multilingual scripts, all Python-recognized whitespace code points,
U+FEFF and U+200B preservation, U+001C-U+001F, supplementary characters,
unknown characters, punctuation, strict Unicode validity, 511/512/513-point
boundaries, normalization before truncation, boundary space, and padding.
The frozen vocabulary, all label mappings (including `nan`), mask and dtype
contracts are checked. Chrome and Edge each passed all 18 preprocessing and 15 additional
input/mapping/ordering checks; separate Node checks passed 27/27 and Python
E05/E06 metric and evaluation regressions passed 21/21. No raw-data tests ran.

## Browser-specific results

Chrome (installed binary version 159.0.8154.108; browser reduced UA
`Chrome/159.0.0.0`) completed all 20 exact E05 cases per graph (87 sample
evaluations per graph). The manual normal-browser execution was used after
the automated headless launcher exited before reaching inference, with code
2147483651 and environment/OS encryption errors. Results below are based on
actual Chrome inference, not the failed launch. Firefox was not found at
the tested standard installation path. Edge headless also exited before
inference; a first manual attempt timed out without results. The second manual
attempt requested Edge but was opened in a Chrome-like in-app browser, as
shown by the UA without an Edg token. Its evidence is retained with
`identity_matches_requested=false` and excluded from the primary cross-browser
comparison. A third manual attempt in the native Microsoft Edge window
produced a completed report with `Edg/159.0.0.0`, independently confirming
the Edge identity and execution. There were no inference errors in either
of the verified Chrome and Edge runs.

### Chrome: same-graph CPU-WASM comparison

The predeclared allclose rule is `atol=2e-5`, `rtol=1e-4` with CPU logits as
reference, first maximum on ties and stable top-five set comparison.

| Model | Successful cases | Allclose cases | Top-1 agreement | Top-5 set agreement | Max absolute logit difference | Mean absolute difference | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 20/20 | 20/20 | 87/87 | 87/87 | 0.000006676 | 0.000000762 | 0.000001020 |
| B | 20/20 | 8/20 | 87/87 | 86/87 | 0.280692 | 0.007123 | 0.018653 |

FP32 meets the strict synthetic parity gate. B is executable with complete
top-1 same-graph agreement in these synthetic cases, but strict numerical
parity fails. Comparing Chrome B against Chrome FP32 is a different
comparison: 86/87 top-1 and 76/87 top-5 set agreement; 0/20 allclose,
max absolute logit difference 0.498892. These are agreements, not accuracy.
No real-data compatibility, quality or calibration conclusion is established.

### Chrome: structure, batch dependence and repeatability

FP32 passes 7/7 structural relations. B passes 6/7; its fixed-width
singleton-to-mixed-batch relation has maximum absolute logit difference
0.188189 with unchanged top-1 for that target. Both graphs produced exactly
equal repeated outputs in the two original repeat checks. These are recorded
browser checks; the repeated logits were not separately retained for independent
recalculation. Padding, permutation and duplicate relations are preserved in
the raw report. This demonstrates why the initial demo uses BS1 without
additional padding, but it does not eliminate same-graph CPU-WASM drift.

### Chrome: synthetic efficiency smoke measurements

| Model | Fetch ms | SHA-256 verification ms | Session initialization ms | First inference ms |
|---|---:|---:|---:|---:|
| FP32 | 33.52 | 6.14 | 545.06 | 104.48 |
| B | 13.93 | 1.71 | 70.06 | 15.65 |

FP32 was loaded first and B second in the same page; FP32 includes initial
WASM runtime setup and B follows a warm runtime. These are not controlled
independent cold-load comparisons. The first inference is the first archived
case (one code point), measured from validated arrays through tensor creation,
session execution and output copy. The warm timings use two warmups and five
passes for the named synthetic tensors only:

| Model | Input shape | Median ms | P95 ms (nearest rank) | Examples/s |
|---|---|---:|---:|---:|
| FP32 | [1,512] | 15.315 | 16.695 | 64.19 |
| B | [1,512] | 18.615 | 19.500 | 54.93 |
| FP32 | [32,24] | 8.905 | 10.065 | 3468.46 |
| B | [32,24] | 9.255 | 10.745 | 3373.39 |

These differing shapes and five repeat samples do not establish that one
batch size is faster in general; P95 is the maximum of five observations.
There is no observed B latency advantage in these Chrome warm shapes.

### Edge: same-graph CPU-WASM comparison

| Model | Successful cases | Allclose cases | Top-1 agreement | Top-5 set agreement | Max absolute logit difference | Mean absolute difference | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 20/20 | 20/20 | 87/87 | 87/87 | 0.000006676 | 0.000000762 | 0.000001020 |
| B | 20/20 | 8/20 | 87/87 | 86/87 | 0.280692 | 0.007123 | 0.018653 |

The same CPU-WASM numerical findings are reproduced in Edge. Edge B versus
Edge FP32 also gives 86/87 top-1, 76/87 top-five set agreement, 0/20 allclose
and a maximum absolute logit difference of 0.498892.

### Edge: structure, batch dependence and repeatability

FP32 passes 7/7 and B passes 6/7 structural relations. The fixed-width
singleton-to-mixed-batch difference for B is again 0.188189 with unchanged
target top-1. Both graphs report exactly equal repeated outputs under the
same repeat conditions tested in Chrome.

### Edge: synthetic efficiency smoke measurements

| Model | Fetch ms | SHA-256 verification ms | Session initialization ms | First inference ms |
|---|---:|---:|---:|---:|
| FP32 | 30.45 | 5.75 | 555.94 | 90.13 |
| B | 38.34 | 1.95 | 64.87 | 9.15 |

| Model | Input shape | Median ms | P95 ms (nearest rank) | Examples/s |
|---|---|---:|---:|---:|
| FP32 | [1,512] | 14.825 | 18.070 | 62.97 |
| B | [1,512] | 13.215 | 14.325 | 75.11 |
| FP32 | [32,24] | 13.025 | 13.665 | 2562.87 |
| B | [32,24] | 9.875 | 10.100 | 3515.71 |

The timing boundary, order of loading, warmup count and limitations are
identical to Chrome. B has lower measured warm medians in these Edge shapes,
unlike Chrome. The small number of observations and uncontrolled browser/OS
state preclude a general speed-up or browser ranking claim. Chrome and Edge
are both Chromium-based; this is not evidence for a different browser engine.
Real-validation benchmarking (requiring separate approval), controlled
independent cold-loading and end-to-end timings remain pending.

## Local demonstration and reproduction

The implementation is in `browser_e06/`. It defaults to B with explicit FP32
selection, browser-local NFC/tokenization and checked tensor execution, top-five
language codes, error handling and an input length notice. It shows raw scores
rather than claiming calibrated confidence. The Chrome and Edge synthetic UI smoke tests
loaded B successfully, returned five labels, and reported local completion.
Only static loopback resources were requested by the demo; the sole POST in
the synthetic test server log is the synthetic harness evidence export. The
demo-only server provides no evidence POST route. A same-origin content security
policy restricts page resource and connection destinations. No network-wide
traffic capture or browser extension audit was performed.

To prepare a fresh private bundle from the existing verified runtime and
original E05 archives (no dataset access or model conversion):

```powershell
$python = Join-Path $env:TEMP 'Language-Identification-ONNX-Feasibility-4c17cc38\venv\Scripts\python.exe'
$runtime = Join-Path $env:TEMP 'Language-Identification-Stage-6.8.1.4-4c17cc38-f6916f4d8c8d'
$bundle = Join-Path $env:TEMP 'Stage-7-E06-Synthetic-New'
& $python -B scripts/prepare_onnx_e06.py --archives 'D:\Kaggle' --runtime-project $runtime --output $bundle
node scripts/run_onnx_e06.mjs --bundle $bundle --serve
```

Open the printed loopback address in a browser. Use synthetic text only until
the owner approves real-input evaluation. The verified external E06 audit bundle
also contains the original immutable model and runtime files, mappings,
configuration and browser implementation, so it can be extracted to a fresh
private directory and served without reinstalling dependencies. To repeat a
synthetic-only browser check with prior authorization, use `--run`; if the
headless launch is unavailable, use `--run --manual Chrome --evidence browser-evidence-new-chrome`
or the corresponding Edge option and open the printed short-lived loopback URL
in that browser. Browser launches are distinct attempts; never report an
unexecuted browser as a pass.

The [historical E06 plan](onnx_e06_plan.md) and E05 decision freeze are preserved
as pre-execution records. The browser evidence, independently recalculated
metrics, and operator inventory are retained in a private external audit;
the compact [aggregate results](../results/onnx_e06/synthetic/run001/) exclude
per-case logits and model binaries. The final external audit supersedes the
interim Chrome-only export, which is not the final evidence:

| Final artifact | Value |
|---|---|
| Filename | `Stage-7-E06-Synthetic-Run001-Final-Audit.zip` |
| Size | 8,189,449 bytes |
| SHA-256 | `bd3752722ee0e494992e6972a977fa7d9087e5fe368475e56fe60843ef430a92` |
| Archive inventory | 39 hashed files, plus aggregate summary and inventory (41 entries) |
| Aggregate summary SHA-256 | `ea099b1759ee64250fb80e3da06b9af140e8f0be360e21abd1ff5051dab5f09b` |

The ZIP CRC, member sizes and hashes, frozen model identities, package lock,
source-file copies and compact summary identity were verified after export.
All 20 expected cases per graph and the corresponding cross-graph cases were
present for both confirmed browsers. Raw synthetic logits, timing samples,
browser-attempt reports and runtime files remain outside the repository.
The B strict CPU-WASM parity limitation
requires owner review before E06 real-validation evaluation. No official-test
evaluation, new quantization, or E07 work was performed.
