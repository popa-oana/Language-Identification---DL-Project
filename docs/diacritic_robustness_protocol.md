# E07 — validation-only diacritic robustness protocol

Approved 2026-12-20, before inference. Use the frozen Full Tiny Transformer
(seed 42, epoch 18, PyTorch FP32) and supervised FastText `ft_base` (patched
0.9.3), the unchanged 235-class label encoder and the fixed validation split
of 23,276 examples. No retraining, official test access, or model selection.

## Cohort and transformation

1. Verify the original WiLI-2018 ZIP MD5 `3dc5bd41587811ad6b0d04ae2f235f84`
   and SHA-256 `727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f`.
   Open only `x_train.txt` and `y_train.txt` and verify their frozen hashes.
   Reconstruct validation in fixed manifest order, checking normalized hashes.
2. Use the approved EDA [script distribution](../results/eda/tables/language_script_distribution.csv)
   to determine each language's dominant script by maximum observed training
   letter frequency, alphabetical tie break (the existing E04 rule).
3. Normalize once using the frozen NFC and whitespace policy. Retain the
   first 512 Unicode code points of the original normalized text. For a Latin
   dominant class, canonically decompose this **same source window** with NFD,
   remove only category `Mn` marks in a combining sequence headed by a Latin
   letter, then recompose with NFC. The operational Latin-letter check uses
   Unicode category `L*` and name starting `LATIN ` in the recorded Python
   Unicode database; non-Latin bases and unattached marks are preserved.
   No compatibility decomposition, casing, transliteration or whitespace
   renormalization is applied. Letters without a canonical decomposable
   mark (e.g. `ł`, `ø`, `ß`) are retained. The category rule may include
   non-accent `Mn` marks; it is not a linguistic model of all diacritics.
4. A class is eligible if its dominant script is Latin and at least 20
   validation records have **different effective prefixes** after step 3.
   Enumerate all 235 classes, supports, modified counts and exclusion reasons.
   The primary cohort contains every validation example of eligible classes;
   the secondary paired cohort contains only effectively modified examples
   from the same eligible classes. No output-label restriction is applied.
   Both models receive identical prepared prefixes in both conditions.

Truncation happens before mark removal: a shortened stripped prefix is not
refilled from beyond point 512. This isolates the same source window and
avoids attributing additional context to mark removal. The boundary may
split a combining sequence; length is measured in code points, not bytes or
graphemes. Record original/stripped effective lengths, prefix hashes, changed
flags, source IDs and true labels privately; do not export input text.

## Metrics and execution

For each fixed cohort and model, compute accuracy and macro-F1 over the
supported true languages (with unrestricted 235-way predictions), and the
fixed-235 macro-F1 separately. Report original and stripped scores, signed
stripped-minus-original percentage-point changes, paired correctness
transitions, per-language support, modified count, precision, recall and F1
with paired changes. Accuracy per true language equals recall. All changes
are descriptive; no significance or arbitrary-domain generalization claim.

Use CPU FP32, batch size 32 and one thread for the two verified frozen models;
predictions use the existing shared FastText escaping and tie policy. Before
inference verify a separately reconstructed cohort against the local audited
membership SHA-256, including prepared-prefix fingerprints; any difference
in Unicode processing or membership blocks execution. Keep per-ID rows and
model files in private external storage; only aggregate tables, figures and
integrity records may be integrated. The native Linux CPython 3.13 wheel is
not importable in local Windows CPython 3.12. A private Kaggle CPU runtime is
needed for the paired experiment; no alternative build or automatic package
installation is permitted. Extract the verified wheel into an isolated
temporary import directory, verify its binding and use existing dependencies.
