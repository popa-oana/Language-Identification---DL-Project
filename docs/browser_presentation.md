# Browser presentation interface

The E06 presentation interface is a UI-only follow-up. It does not change
the frozen graphs, runtime, character preprocessing, label encoder, model
selection, or any historical experimental result. The original E06 and
practical-audit sources and bundles remain available unchanged.

## Start the demo (Windows PowerShell)

From the repository root, use the existing virtual environment, Node.js, and
the private verified E06 synthetic archive (stored in `D:\Kaggle` on the
reference machine; substitute its actual external path if needed).

```powershell
$python = ".\.venv\Scripts\python.exe"
$bundle = "$env:TEMP\E06-Presentation-$([guid]::NewGuid().ToString('N'))"
& $python -B scripts/prepare_browser_demo.py --archive "D:\Kaggle\Stage-7-E06-Synthetic-Run001-Final-Audit.zip" --output $bundle
node scripts/run_onnx_e06.mjs --bundle $bundle --serve --port 8765
```

Open <http://127.0.0.1:8765/> in the browser. Keep the terminal running and
stop it with Ctrl+C when finished. If port 8765 is occupied, use a different
available port and open the printed loopback address. No installation, CDN,
official-test data, or remote prediction endpoint is required once the
verified archive and local Python/Node.js environments are available. The
archive and frozen model files are intentionally outside Git; a fresh
checkout alone cannot launch the demonstration. See the
[closure integrity manifest](../results/onnx_e06/closure/integrity_manifest.json)
for the exact archive identity.

The [preparation script](../scripts/prepare_browser_demo.py) verifies the
archive hash, local E05 freeze manifest, original preprocessing/runtime
source bytes, graphs, runtime assets, mappings, and E06 fixture/inventory
hashes. It builds a new external bundle, including a SHA-256 inventory
(`presentation_bundle_manifest.json`). The display names are derived from
the [WiLI class metadata](../results/eda/tables/class_distribution.csv),
whose SHA-256 is checked against the preserved
[EDA inventory](../results/eda/export_manifest.json). All 235 string labels,
including `nan`, are matched exactly; an unavailable display name would fall
back to its original code. No learned mapping is regenerated.

## Interface and interpretation

INT8 B is the default deployment model (889,982 bytes); FP32 is its
reference variant (3,003,895 bytes). Both are exports of the same selected
Full Tiny Transformer (seed 42, best epoch 18), not independent trained
classifiers. Compare models runs both on one shared BS1 encoding, with
sequential execution on the existing single-threaded ONNX Runtime Web
1.23.2 WASM SIMD backend (proxy disabled, all graph optimizations). Independent verified sessions are cached for the
page lifetime. Selection is unchanged from the
[Stage 7 closure](onnx_stage7_closure.md).

Dark is the first-visit theme; the theme preference is stored in
browser-local storage for the loopback origin. Editing the input, clearing
it, or changing the inference mode hides old results. Request generation
checks suppress stale asynchronous successes and failures, and queued calls
avoid overlapping inference. The count is computed after frozen NFC and
whitespace normalization, in Unicode code points; only the first 512
are encoded. Whitespace-only inputs are rejected.

The Top-5 rows display ranked raw logits, rounded to three decimal places
for display only. The scale starts at zero when all displayed logits are
nonnegative; if any is negative, the axis is symmetric around an explicit
zero. Positive and negative bars extend right or left from zero, and both
available result cards use the same scale in Compare models.
The agreement indicator compares class codes, not display names. Model
latency shown in the interface is elapsed local inference time for that
request (model fetching/verification/session creation excluded). It is
not an experimental benchmark, does not control warmup, and cannot be used
to make a browser or model speed claim.

Input text is not persisted or sent to a prediction API. The unchanged
loopback server serves static resources only in `--serve` mode; its CSP
restricts network connections to the local origin. After loading, sessions
run locally. The server may still be needed to load an uncached model.

## Reproducible checks

Prepare the bundle above, then run:

```powershell
node tests/test_browser_presentation.mjs $bundle
node tests/test_onnx_e06_preprocessing.mjs $bundle
& $python -B -m pytest -q -p no:cacheprovider tests/test_browser_demo_preparation.py tests/test_onnx_e06_audit.py tests/test_onnx_e06_validation_audit.py
```

The new tests exercise theme persistence, label names and fallback,
Unicode counting and truncation, signed-logit scaling, stable Top-5,
Top-1 agreement, shared BS1 arrays, independent failures and stale
asynchronous results, as well as preparation validation. Only authored
examples and synthetic fixtures are used; no evaluation partition is read.

### Practical verification, December 20, 2026

The interactive ChatGPT in-app browser ran both real frozen models on the
local demo. Dark and Light themes were inspected visually with both
results present at 1440 × 1000 CSS pixels; side-by-side positioning was
confirmed and a compact layout was inspected at 1366 × 768. A 390 × 844
viewport stacked the cards with no horizontal overflow. Theme persistence
on reload, empty-input disabling, Clear, text/mode invalidation,
individual models, five rows per model, and the 513-code-point Unicode
input truncated to 512 were observed. On the Romanian example both models
returned `ron`, with five numeric logits each and a Top-1 agreement
indicator. The Japanese and French examples returned the intended
languages in both cards; the Greek example returned Modern Greek in
FP32. The authored English example returned Kinyarwanda in INT8 B;
this is a model prediction, not a UI failure, and the example was not
reselected to conceal it. These demonstrations are not predictive
evaluation measurements.

For an independent failure check, the loopback server was stopped after
INT8 B was cached but before FP32 was loaded. The cached B session
continued returning predictions; FP32 displayed a fetch error and the
agreement indicator remained hidden. After the same server was restarted,
the request recovered with both cards. The graphs and private archive were
not modified. Synthetic unit checks also cover signed negative bars and
controlled asynchronous invalidation, even when demonstration Top-5 logits
are positive.

A standalone Chrome headless process failed to start its GPU process in the
restricted local environment. A separate Microsoft Edge desktop check
successfully loaded both frozen models, returned Romanian (`ron`) for
the authored example, displayed both five-row charts, and switched between
Dark and Light without invalidating the predictions. Full-page captures
were saved outside Git (1763 × 955 pixels each); neither the displayed
inference times nor these captures are benchmark evidence.

| External screenshot | SHA-256 |
|---|---|
| `E06-Dark-Compare.jpeg` | `34d0fec57c258255d19a417264eda0d01fcc4a5712492cfa3680c5273ca90a95` |
| `E06-Light-Compare.jpeg` | `a1831583dba41cef5e5c91d02dd0af69e0e4a6f9887137753106c1691aa26cdd` |

Standalone Chrome and Firefox were not separately revalidated in this
follow-up. Historical E06 compatibility results remain unchanged. The
final targeted automated checks passed: 12 new JavaScript presentation
tests, 27 frozen JavaScript preprocessing checks and 10 Python tests
(seven preparation and three E06 audit checks). One Python validation
audit module was skipped because the optional native `onnxruntime`
package was absent in the existing virtual environment.

### Approved visual refinement

The final presentation follows the approved cream/anthracite mockups, with
petrol (`#356466`) and burgundy (`#702B48`) accents and lighter accent
tints for Dark contrast. The initial example order was Romanian, Chinese, English,
French, German, Greek, Italian, Japanese, Spanish. The selected example is
indicated only while its full text matches the input. All examples are
authored demonstration text, not dataset records.

The refined interface was inspected in the ChatGPT in-app browser at
749 x 717 and 390 x 844 CSS pixels, in Light and Dark. All nine examples
filled the editable field, selected their own button and cleared former
results. At 749 pixels all nine buttons fit one row; at 390 pixels the
buttons filled three rows and the result cards stacked without horizontal
overflow. Clear disabled prediction on empty input, an authored 514-code-
point Unicode string displayed the limit warning, keyboard focus showed
a visible outline, and Clear/Identify used equal font weights. Light
persisted across reload. Hover on Clear changed its background to the
selection gray. Individual INT8 B and FP32 calls rendered five rows each.
The Japanese demonstration returned `jpn` in INT8 B; the manually
entered French sentence returned Interlingua (`ina`) in FP32, an actual
model output rather than a UI or language-name-mapping error.

Compare models was also verified in Microsoft Edge desktop with both
frozen graphs, using the approved Romanian phrase (86 normalized code
points). Both returned `ron`, with Top-1 logits 13.789 (INT8 B) and
13.951 (FP32), five displayed rows each, and a shared zero-to-14 axis.
Switching themes retained both predictions. Captures contain actual model
outputs and elapsed times, not mockup values or benchmark evidence.

| External screenshot (1763 x 933 pixels) | SHA-256 |
|---|---|
| `E06-Approved-Dark.jpeg` | `95b5f57ddf72f757fd992c50f19e9b95df54c6ae413362d8c4b830b14b4427ee` |
| `E06-Approved-Light.jpeg` | `42067634d3b57ed53577cc24b450507a70a368e002e64252818b9b6b2ce0f239` |

Targeted checks: 15 presentation JavaScript tests, 27 unchanged JavaScript
preprocessing tests, and 10 Python tests passed. One Python validation
audit module was skipped because native `onnxruntime` is not installed.
Synthetic tests cover positive-only, mixed-sign, negative-only and zero
chart domains, actual shared BS1 encodings, async invalidation and
independent model failures. Standalone Chrome and Firefox were not
separately rerun in this refinement. No dataset, held-out evaluation,
or experimental benchmark was used.

### Final demonstration examples

The approved short examples described above were replaced by exactly nine
longer, user-supplied authored texts, initially in the same button order. SHA-256
regression checks pin their exact UTF-8 bytes; each is already NFC with
canonical whitespace and fits the unchanged 512-code-point budget.

| Example | Normalized code points | Top-1 INT8 B | Top-1 FP32 |
|---|---:|---|---|
| Romanian | 196 | Romanian (ron) | Romanian (ron) |
| Chinese | 95 | Standard Chinese (zho) | Standard Chinese (zho) |
| English | 219 | English (eng) | English (eng) |
| French | 260 | French (fra) | French (fra) |
| German | 252 | German (deu) | German (deu) |
| Greek | 227 | Modern Greek (ell) | Modern Greek (ell) |
| Italian | 221 | Italian (ita) | Italian (ita) |
| Japanese | 95 | Japanese (jpn) | Japanese (jpn) |
| Spanish | 246 | Chavacano (cbk) | Chavacano (cbk) |

The nine buttons were exercised in Compare models using the actual
frozen WASM graphs in the ChatGPT in-app browser. Each rendered two cards,
five finite logits per card, separate inference times, and a common axis.
The Spanish example was misclassified by both models; Spanish ranked
second (INT8 B logit 13.595, FP32 logit 13.580), behind Chavacano
(14.304 and 14.309). Microsoft Edge desktop independently reproduced
the Italian and Spanish predictions and these logits. No example was
edited to obtain a preferred outcome. These are authored demonstrations,
not accuracy or latency benchmark evidence.

Individual model modes, empty input, Clear, text/mode invalidation,
a 514-point Unicode input truncated to 512, theme persistence,
keyboard focus, hover, and the 1366 x 768 and 390 x 844 responsive
layouts were verified. On stopping the temporary loopback server
after loading only INT8 B, the cached B session still ran locally,
uncached FP32 reported a fetch error, and the agreement indicator was
hidden. Restarting the server restored both results. Negative-logit
geometry, differing Top-1 codes and stale asynchronous success/failure
are covered by synthetic tests rather than forced model outputs.

Final targeted checks: 16 presentation JavaScript tests, 27 frozen
JavaScript preprocessing tests and 10 Python tests passed; the validation
audit test module was skipped because native `onnxruntime` is absent.
No dependencies were installed. The approved visual layout, frozen
preprocessing, runtime and both graphs were unchanged. All four Stage 7
source archive checksums and sidecars match the closure manifest; 44
entries across six relevant integrity manifests, including five external
E05 synthetic members, and all 15 new private bundle files were verified.
No evaluation partition was accessed. The historical table above preserves
the order used during those checks.

The current approved button order is Romanian, English, French, German,
Greek, Spanish, Italian, Chinese, Japanese. Only the markup order changed;
the exact texts, language-code associations and all prior results remain
unchanged.

### Local demonstration in Dark theme

![E06 browser demonstration in Dark theme, comparing INT8 B and FP32](images/e06-browser-compare-dark.png)

*Figure 1. Local Dark theme demonstration comparing ONNX INT8 B and FP32 on an English text.*

The capture shows a separate manually entered English text about the
Transformer, not one of the recorded example-button evaluations. Both
models return English; the displayed inference times are illustrative,
not benchmark measurements.
