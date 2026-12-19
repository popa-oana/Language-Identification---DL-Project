# Stage 6.11 — Held-Out Evaluation Protocol

## Purpose and scope

This protocol defines the later evaluation of the selected Transformer and
supervised FastText baseline on WiLI-2018. Stage 6.11 specifies the procedure
and evaluator contract. FastText training and selection belong to Stages 6.12
and 6.13. Held-out predictions and comparisons belong to Stage 6.14.

The approved Transformer is `transformer_full_tiny_seed42_run001`, best
epoch 18, generation `dbdff1b3626c482c9f56a7a7afea487f`. Its checkpoint SHA-256 is
`13b42bf99ccab73b3611b0f4fce7d3ac6361fa6025de236753f3a42170bc4f84`.
The original external archive is
`Stage-6.10-Full-Tiny-Seed42-Run001.zip`. Its SHA-256 and member path are
recorded in [reference_checkpoint.json](../results/training/metadata/reference_checkpoint.json).
Seeds 123 and 2026 are stability replications. The primary checkpoint remains
the approved seed 42 checkpoint.

## Data and scope

| Scope | Definition | Expected samples |
|---|---|---:|
| Official | All records in the official test partition | 117,500 |
| Non-overlap | Official records with `overlaps_official_training=False` | 114,353 |

Use the fixed full development and test manifests in `data/splits/`. Verify
their SHA-256 values against the dataset and manifest fingerprints in
[experiment_config.json](../results/preprocessing/metadata/experiment_config.json)
before evaluation. This file also records the source-file SHA-256 values.
The full test manifest contains sample IDs and overlap flags. Obtain true
labels from the corresponding official `y_test.txt` records and text from
`x_test.txt`. Verify source file hashes against the saved WiLI provenance.
Read UTF-8 records in original order, removing record terminators only.
Join by stable one-based `test:NNNNNN` IDs. Require equal source text and
label counts, unique IDs, full manifest coverage and exact label membership
in the saved 235-class encoder. Preserve labels as strings, including `nan`.
Parse only the literal Boolean values `True` and `False`.

The non-overlap scope is an ordered view of the same official predictions.
It excludes normalized matches to the original official training partition,
including its validation portion. It is not an independent dataset and may
retain semantic, source-level and truncation-induced overlap. Report both
scopes separately, including class support.

## Common input budget

Apply the existing `normalize_text` policy to each complete source text
before truncation. It uses NFC and collapses and strips whitespace, preserving
case and diacritics. Supply the first 512 Unicode code points of this result
to both adapters. A space at the truncation boundary is retained. Do not
normalize the sliced prefix a second time. Count code points using Python
string slicing, never UTF-8 bytes or grapheme clusters.

The Transformer uses the saved training vocabulary, PAD and UNK mapping and
the existing prefix truncation and right-padding behavior. Encoding the full
original text and truncating its IDs at 512 is equivalent to mapping the
shared prefix. FastText uses its native word and character features on that
same prefix. Its training and validation inputs in Stage 6.12 must follow
the same budget. Record any adapter-level escaping needed for reserved
FastText tokens before model selection and apply it consistently to all
partitions. It must preserve the identity of the source prefix and must not
discard records. Reject invalid Unicode and empty normalized inputs
explicitly. Record original normalized and effective lengths and truncation
counts for both scopes.

## Metrics

Evaluate top-1 predictions in the fixed order of the saved
`results/preprocessing/full/label_encoder.json`. Use the same class IDs for
both models. Accuracy and macro-F1 are primary. Also report macro precision,
macro recall and per-language precision, recall, F1 and true support.

For class c, use TP from the confusion diagonal, FP from the predicted column
excluding TP, and FN from the true row excluding TP. Precision is
TP/(TP+FP), recall is TP/(TP+FN), and F1 is 2TP/(2TP+FP+FN).
Set each undefined ratio to zero. Macro scores are unweighted means over all
235 fixed classes, including classes with zero true support. Mark zero
support explicitly in per-language output. Reject an empty evaluation scope.
Accuracy is the diagonal sum divided by the number of examples.

The confusion matrix uses true labels as rows and predicted labels as
columns. Preserve integer counts. Report the 20 most frequent directed
off-diagonal confusions and the 20 most frequent unordered pairs, with
unordered counts equal to the sum in both directions. Exclude zero counts
and sort by descending count, then lexicographic language codes to break ties.
Use fewer rows when fewer pairs exist.

## Paired comparison and uncertainty

Match both predictions to the same ordered sample IDs and true labels.
Require identical membership and reject duplicates, missing predictions and
unknown labels. Report Transformer minus FastText for accuracy and macro-F1
in percentage points. Include both absolute scores, sample counts and
per-language differences. Positive differences favor the Transformer.

Use a paired, class-stratified bootstrap for the two primary differences.
Within each scope, group indices by true class in encoder order. For each of
2,000 replicates, sample with replacement the observed number of indices
from each nonempty class. Use the same sampled indices for both models.
Compute both metrics on the resampled pairs using the fixed 235-class rule.
Use NumPy `Generator(PCG64(SeedSequence([2026, scope_index])))`, with
`scope_index=0` for official and `1` for non-overlap. Iterate replicates first,
then classes in ascending ID order. Report the 2.5th and 97.5th percentiles
of replicate differences using linear quantile interpolation. Preserve the
seed, algorithm, NumPy version, replicate count and replicate differences.

These are pointwise 95% percentile intervals conditional on observed class
counts and the frozen models. They do not account for training-seed
variation, dependence between related texts or multiple comparisons.
The two scopes overlap, so their intervals are not independent. If the
bootstrap cannot complete, report the reason and the achieved replicate
count. Mark intervals incomplete until the specified 2,000 replicates finish.

## Efficiency reporting

For the planned CPU comparison, use the same device, one inference thread
per model, and the first 1,000 full validation IDs in lexicographic order.
Use identical shared prefixes for both models. Record hardware, runtime and
library versions, thread settings, cohort IDs and timing boundaries. Measure
batch-size-one latency and batch-size-32 throughput separately. Perform 50
warm-up examples before five timed passes per setting. Report median and
95th-percentile latency and examples per second. Include normalization,
tokenization and prediction in end-to-end timing. Exclude loading and report
it separately if measured. Record serialized model and required inference
asset sizes in bytes, with component sizes. Report training times with their
original hardware context. These measurements use validation inputs only.

## Freeze and leakage prevention

Before any Stage 6.14 prediction, record a versioned freeze manifest with
both model identities, selection criteria, checkpoint hashes, preprocessing
and label mapping hashes, data and split hashes, the shared input policy,
FastText configuration and adapter policy, metric and bootstrap settings,
code revision and runtime versions. Stage 6.13 supplies the selected
FastText model and validation evidence. Stage 6.14 must stop if either
model or a required fingerprint is missing or mismatched.

Use only effective training data to fit vocabularies, mappings and model
parameters. Use validation data for hyperparameters and checkpoint selection.
Keep official test content out of fitting, normalization decisions, tuning,
threshold selection and error-driven revisions. The fixed overlap flags
come from the earlier structural audit. Perform one frozen prediction pass
per model over the official test and derive non-overlap results by filtering
those predictions. Log failures and any reruns with their cause. Never use
held-out results to select a replacement model. Any subsequent exploratory
analysis must be identified as such and cannot replace the frozen comparison.

## Provenance and outputs

Verify the external archive and checkpoint member size and SHA-256 against
the approved reference before loading. Verify the generation manifest,
epoch, experiment metadata, model configuration, vocabulary and label encoder.
Load only the verified checkpoint using restricted `weights_only=True` on
CPU and a strict model state load. Never fall back to unrestricted
deserialization or to a different generation. Verify the FastText model
and its label mapping against the frozen manifest.

Store per-sample predictions without raw text in a controlled external
artifact directory. Record hashes and provenance for retrieval. Export
aggregate metrics, per-language tables, confusion counts, frequent pairs,
paired differences and bootstrap intervals separately for each scope.
Record runtime, device, precision, batch settings, timestamps, code revision,
input and output hashes and validation results. Keep model binaries, raw
data and large prediction artifacts outside Git. Review the storage and
distribution plan before publishing any additional artifacts.

The [evaluator specification](held_out_evaluator_spec.md) defines the planned
interfaces and acceptance checks. No held-out results are produced in
Stage 6.11.
