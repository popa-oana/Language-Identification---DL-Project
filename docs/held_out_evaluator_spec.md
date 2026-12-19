# Stage 6.11 — Shared Held-Out Evaluator Specification

## Status and boundaries

The evaluator is specified here for implementation before Stage 6.14.
Stage 6.11 establishes the [evaluation protocol](held_out_evaluation_protocol.md).
The interfaces below describe planned components. No official predictions
or model training are required to validate their contracts.

## Reusable infrastructure

| Existing component | Use |
|---|---|
| `data/wili.py` | `load_wili_partition` reads aligned source records with stable IDs. |
| `data/manifests.py` | Load and validate fixed manifests, join source records and derive the ordered non-overlap view. |
| `preprocessing/normalization.py` | Apply the shared NFC and whitespace policy. |
| `preprocessing/vocabulary.py`, `labels.py`, `tokenizer.py` | Load fixed training-fitted mappings and encode Transformer inputs. |
| `data/dataset.py`, `collation.py`, `dataloaders.py` | Encode and batch Transformer samples with prefix truncation and right padding. |
| `evaluation/prediction.py` | `collect_predictions` provides ID-linked top-1 Transformer records and validates tensor shapes. |
| `evaluation/metrics.py` | Compute fixed-label confusion counts, aggregate metrics, per-class scores and the optional training-only majority baseline. |
| `training/checkpoints.py` | Reuse the restricted checkpoint validation approach and strict model state. The training manager creates directories and its selection checks may read other generations. The evaluation adapter must remain read-only and load only the approved best generation. |

`build_experiment_datasets` fits mappings from training data. The held-out
adapter must load the saved mappings directly. Do not call that builder to
fit mappings during evaluation. `collect_predictions` expects a model
already on the chosen device and returns IDs in loader traversal order.

## Planned components

Keep the implementation under `src/language_identification/evaluation/`.
Extend the existing metric and prediction components where appropriate.

| Component | Responsibility |
|---|---|
| `held_out.py` | Validate the freeze manifest, source hashes and fixed split membership. Build the ordered evaluation view. |
| `inputs.py` | Prepare the common normalized prefix and lengths. Serialize FastText input using the policy below. |
| `adapters.py` | Provide Transformer and FastText top-1 adapters with a shared ID and label contract. |
| `comparison.py` | Align predictions, derive both scopes, compute metrics, rank confusion pairs and calculate differences. |
| `bootstrap.py` | Compute paired stratified bootstrap differences with the fixed random generator. |
| `reporting.py` | Write deterministic tables, matrices and provenance into a new output directory. |

A future entry point such as `scripts/evaluate_held_out.py` accepts explicit
paths to the freeze manifest, source data, split manifests, saved mappings,
model artifacts and output directory. It verifies inputs before prediction,
refuses to overwrite an existing run, and records the effective settings.
Any implementation must include synthetic unit and integration tests.

## Input and adapter contract

An evaluation record contains `sample_id`, `true_label_id`,
`overlaps_official_training`, `normalized_length`, `effective_length` and
the shared text prefix. Text is held in memory for prediction and is
excluded from result tables. IDs and labels are validated before inference.
The prefix is `normalize_text(source_text)[:512]`. Effective length is its
code-point count. The Transformer may encode the original text and truncate
the IDs because each normalized code point maps to one ID. It uses the saved
vocabulary and a Boolean valid-position mask. Preserve the final space when
the prefix ends at a word boundary.

FastText consumes the same prefix before transport escaping. For each
space-delimited token, prepend a backslash if the token starts with a
backslash or `__label__`, or equals `</s>`. Preserve spaces when joining
tokens. This reversible escaping protects FastText's reserved tokens.
Apply it to training, validation and inference text consistently. The
Stage 6.12 training writer adds the true `__label__<code>` field separately.
Record this policy in the FastText configuration. Do not introduce further
case folding, transliteration or filtering.

Each adapter returns one `sample_id` and `predicted_label_id` per input.
Map FastText labels through the saved encoder and reject unknown labels.
Resolve exact top-score ties by the lowest fixed class ID. The Transformer
uses the first maximum of its logits. The FastText adapter must obtain
enough scores to resolve ties under the same rule and record its library
version. Model scores are not interpreted as calibrated probabilities.

Use evaluation mode and no gradient recording for the Transformer. The
reference comparison uses FP32 CPU execution, a fixed batch size of 32 and
no shuffling. Record thread counts, versions and device. An alternative
device requires a separately recorded run. No optimizer or training state
is advanced. Verify checkpoint and mapping hashes before loading, use
`weights_only=True` on CPU and load `model_state` strictly into the saved
architecture. Validate the checkpoint metadata and completed epoch against
the approved reference. Use an external temporary location if extraction
is needed. No recovery or fallback checkpoint is permitted.

## Result schemas

The paired prediction table has one row per official ID in source order.
Its columns are `sample_id`, `true_label_id`, `true_language`,
`transformer_label_id`, `fasttext_label_id`, `overlaps_official_training`,
`normalized_length` and `effective_length`. Store the table externally with
its SHA-256. Derive the non-overlap view from the Boolean flag. Require
117,500 unique official rows and 114,353 non-overlap rows.

For each scope, write a summary JSON with model IDs, support, accuracy,
macro-F1, macro precision and macro recall. Store scores as fractions and
round only for display. Write per-language CSV rows in encoder order with
class ID, language, TP, FP, FN, support, precision, recall and F1. Write
the complete 235 by 235 integer confusion matrix with labeled axes.
Export directed and unordered top-20 confusion tables using the protocol's
deterministic ordering.

The paired differences table includes scope, metric, both absolute scores,
Transformer minus FastText in percentage points, interval bounds and
replicate count. Preserve bootstrap replicate differences in a separate
artifact with scope, replicate index and both differences. A run manifest
records schemas, input and output hashes, model identities, environment,
settings and any warnings. Publish compact summaries only under a reviewed
artifact distribution plan.

## Bootstrap procedure

Initialize the scope-specific NumPy generator specified in the protocol.
For each replicate, visit class IDs 0 through 234 in order. For each
nonempty class, draw its observed number of row indices with replacement
using `rng.choice`. Apply the concatenated indices to both prediction
arrays and the true labels. Recompute accuracy and fixed-class macro-F1
for each model and retain their paired differences. Class counts remain
fixed within a scope. Use `numpy.quantile` with `method="linear"` at
0.025 and 0.975. The implementation may use class counts and diagonal
counts to avoid allocating a dense matrix for each replicate. It must
match the reference metric definitions.

## Validation and acceptance

- Validate source fingerprints, exact IDs, fixed label order, scope counts
  and the non-overlap subset relationship before accepting any results.
- Test Unicode normalization, a boundary space, unknown characters,
  reserved FastText tokens, invalid labels and empty inputs with synthetic
  fixtures.
- Test missing and duplicate predictions, reversed input order, mismatched
  labels and invalid overlap flags. Align by ID before scoring.
- Check zero-support and zero-prediction classes, matrix orientation and
  fixed-class macro averages against hand-calculated examples.
- Verify identical models give zero paired differences and intervals.
  Verify swapping models reverses the sign and interval endpoints.
  Repeat the seeded bootstrap and compare outputs.
- Check output hashes, strict checkpoint identity, refusal to overwrite
  outputs and failure on missing or mismatched fingerprints.
- Require a completed Stage 6.13 freeze record before Stage 6.14.
  Evaluation must leave all model and training artifacts unchanged.
