# Transformer training artifacts

## Scope

Stage 6.10, Phase A consolidates the four Stage 6.9 Pilot runs and the five
Stage 6.10 Full runs at implementation revision
`9f5ceb4b5fd5dfcbbe5e917bda9868a1b5d04d06`. All results are from the
existing Kaggle experiments; no training, inference, or held-out evaluation
was performed during consolidation. The Medium Compact Audit is a companion
archive, not a tenth experiment.

The approved primary Transformer reference is Full Tiny, seed 42, run 001,
best epoch 18 (selected by validation macro-F1). Seeds 123 and 2026 are
stability replications, not alternative primary checkpoints. The held-out
evaluation protocol is reserved for Stage 6.11. The original Stage 6.10–6.17
roadmap is unchanged.

## Directory and integrity conventions

- `experiments/<scope>/<experiment_id>/`: original effective configuration,
  experiment metadata, summary and manifest, current and previous checkpoint
  manifests, all generation manifests, original text log, and derived
  `training_history.csv`. The per-run effective configuration copies are
  intentional: each original experiment manifest can verify its three
  static files directly. The current and previous manifests retain their
  original pointer roles even when identical to generation manifests.
- `configurations/`: original input configuration bytes not already
  represented by an identical retained file. Original architectural input
  configurations are already versioned in
  `results/model_architecture/configurations/`; the source mapping references
  those exact bytes. Original training input configurations are mapped to
  the equivalent per-run retained file when byte-identical. Pilot Small
  batch 64 has a distinct original serialization, kept separately.
- `metadata/archive_manifests/complete/` and
  `metadata/archive_manifests/compact/`: byte-identical original archive
  export manifests, whose inventories describe the **external ZIPs**,
  not the repository subset. The filenames are archive names with .json
  appended, replacing the .zip extension.
- `metadata/source_artifact_mapping.csv`: one record per source ZIP member,
  including each original export manifest and the compact companion.
  Repository paths are relative to the repository root; empty paths denote
  external checkpoint binaries. A compact member maps to the identical
  complete-archive artifact, not a duplicate local copy.
- `tables/experimental_archive_inventory.csv`: identities, counts, sizes and
  hashes of the ten external archives and their local manifest references.
- `tables/checkpoint_inventory.csv`: one record per distinct checkpoint,
  including its complete archive member path, bytes, SHA-256, epoch and
  best/latest flags; compact availability is recorded where applicable.
- `tables/pilot_seed42_summary.csv` and `tables/pilot_final_summary.csv`:
  byte-identical original Kaggle CSVs.
- `metadata/reference_checkpoint.json`: explicit approved reference and
  external checkpoint identity.
- `metadata/provenance.json`: scope, source notebook and CSV fingerprints,
  pinned implementation revision and source inventory conventions.
- `export_manifest.json`: byte-level inventory of the files physically
  retained under this directory, excluding the manifest itself. It is
  intentionally different from the original archive export manifests.

The archived filename under `logs/` is mapped to the same basename with
a .txt extension in the experiment directory, because .log and logs/
are ignored by Git. The original bytes remain unchanged. No ZIP, .pt
checkpoint, raw WiLI-2018 source or operational Kaggle notebook is copied
into Git. Original files and manifests are not rewritten to refer to the
consolidated layout.

## Epoch history reproduction

Run from the repository root using Python's standard library:

```text
python -B results/training/tools/reproduce_history.py
```

The default action checks exact CSV bytes against the original text logs
without writing. For an explicit regeneration, add `--write`.
Nine histories contain 122 epoch records. Each row preserves the numeric
strings and identifiers printed in the original log (including rounded
six-decimal metric values and three-decimal epoch durations). The script
does not reconstruct unlogged precision or load checkpoints. The original
experiment summaries retain full-precision best validation macro-F1.
No new model metrics are computed.

## External checkpoint retrieval

Keep the original archives in persistent external storage. Use the exact
archive basename and SHA-256 in the archive inventory, then locate the
member by the path in the checkpoint inventory. Validate its byte size
and SHA-256 against that inventory and the original generation manifest
before any separately approved use. The original checkpoint manifests point
to members inside their experiment archives; absent .pt files are
intentional, not failed local exports.

The compact Medium companion retains its best and latest checkpoints
and all non-binary members of the complete Medium archive. It is recorded
separately for provenance and must not be counted in comparative results.

This package does not establish checkpoint tensor contents by deserialization.
Dataset source fingerprints are preserved as recorded; raw dataset files
were not used during this consolidation.
