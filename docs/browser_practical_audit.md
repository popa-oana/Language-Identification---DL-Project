# E06 - practical local browser follow-up

This follow-up on 2026-12-20 is restricted to authored synthetic texts and
does not repeat the E06 validation experiment. The original E06 audit
archives and frozen model files remain unchanged. The source synthetic
archive SHA-256 is
`bd3752722ee0e494992e6972a977fa7d9087e5fe368475e56fe60843ef430a92`.

## Findings and correction

A baseline interactive run reproduced a stale-result defect: editing the
text or changing the selected model left the previous prediction visible.
The live demo now invalidates the displayed prediction on both changes and
disables the textarea during asynchronous inference. All controls are
restored after success or failure. No model, preprocessing, runtime,
logit-ranking or deployment configuration changed.

The initial test harness also misparsed the em dash in Top-5 rows and
incorrectly treated synchronously completed error cases as asynchronous
inference. Those are test-harness false negatives, not application defects.
Baseline evidence and the corrected final evidence are retained.

| Browser | Reported user-agent version | Final practical checks |
|---|---|---:|
| Chrome | 159.0.0.0 | 25/25 passed |
| Microsoft Edge | Edg/159.0.0.0 | 25/25 passed |

Both frozen models completed Romanian, English, French, Greek, Japanese
and mixed-Unicode examples, returned five distinct ranked language
codes, matched equivalent NFC input and matched an exact 512-code-point
prefix with its longer extension. Empty normalized text was rejected.
The corrected stale-state handling, disabled textarea while busy,
deliberately invalid model selection and recovery, and a 360 CSS-pixel
iframe viewport without horizontal overflow all passed. The reported
labels for Romanian, Greek and Japanese were ron, ell and jpn.
Both models returned tsn for the short English example and nrm for the
short French example; the mixed-script input returned gag. These are
observed model outputs, not UI failures and not a statistical accuracy
estimate. No extra language-name lookup or forced prediction was applied.

The loopback server logged static GET requests plus one harness-only
POST of synthetic test evidence per browser. The demo itself exposes no
prediction POST endpoint and contains no request transmitting input text.
Page-level resource timing entries were same-origin and the enforced
Content Security Policy limits resource/connect destinations to self.
The favicon request returned 404 without affecting functionality. This
is a page/loopback-server observation, not an operating-system-wide
network capture or browser-extension audit.

## Reproduction without installing packages

```powershell
$python = ".\.venv\Scripts\python.exe"
$bundle = "$env:TEMP\E06-Practical-New"
& $python -B scripts/prepare_browser_practical.py --archive "D:\Kaggle\Stage-7-E06-Synthetic-Run001-Final-Audit.zip" --output $bundle
node scripts/run_onnx_e06.mjs --bundle $bundle --serve
```

Open the printed loopback address for the local demo. For the synthetic-only
practical audit, instead use:

```powershell
node scripts/run_onnx_e06.mjs --bundle $bundle --serve --manual Chrome --evidence browser-evidence-practical-chrome
node scripts/run_onnx_e06.mjs --bundle $bundle --serve --manual Edge --evidence browser-evidence-practical-edge
```

Open each short-lived URL in the corresponding actual browser. The
new test harness uses the existing synthetic-only evidence endpoint in a
disposable external bundle; the ordinary demo server does not expose it.
Headless browser launch in the sandbox did not reach page execution
(CDP initialization timed out); interactive browser execution above
provided the verified evidence instead.

The targeted Python regression run recorded 41 passed and one
environment-related skip (ONNX Runtime Python not installed in the selected
virtual environment); all 27 JavaScript preprocessing/contract tests passed.
No dependencies were installed. See the [evidence directory](../results/browser_practical/run001/)
and [integrity manifest](../results/browser_practical/run001/integrity_manifest.json).
Firefox was not tested.
