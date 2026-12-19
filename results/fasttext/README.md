# FastText candidate experiments and selection

This directory records the Stage 6.12 full-development FastText experiments and the Stage 6.13 validation-based selection of `ft_base`. It is independent of `results/training/`, which preserves the approved Transformer experiments. See the [selection report](../../docs/fasttext_model_selection.md) for the methodology, numerical results, native fix and limitations.

## Repository artifacts

- `tables/candidate_summary.csv`: full-precision aggregate validation metrics, measured training durations, model sizes and selection flags for all three candidates.
- `tables/per_language_validation.csv`: 235 fixed-class metric records per candidate.
- `tables/model_inventory.csv`: external binary references, sizes and SHA-256 digests. The required label-encoder fingerprint is in the selection and run provenance records.
- `experiments/<candidate>/`: original configuration, native arguments, data provenance, validation metrics (including confusion matrices), summary, log and original run integrity manifest. Logs have the `.txt` extension in the repository; their contents are unchanged.
- `metadata/selected_model.json`: approved selection, criteria and exact binary, label encoder and validation prediction provenance.
- `metadata/native_build.json` and `metadata/audit/`: native build, patch, runtime and preflight evidence, including the original transfer manifest.
- `metadata/independent_audit.json`: verified archive, model, source and validation evidence.
- `metadata/local_validation.json`: Stage 6.13 local regression test results and integrity checks.
- `metadata/archive_manifests/`: unmodified upstream audit inventories; `metadata/source_artifact_mapping.csv` maps archived members to retained original files, existing repository artifacts or external evidence. Original manifests describe the original archive/run layouts, not a local extraction of every member.
- `metadata/held_out_freeze_manifest.json`: selection-stage identities and protocol, **not** authorization to execute held-out evaluation.
- `export_manifest.json`: local consolidated file inventory (size and SHA-256), excluding itself.

## External storage and verification

The original external Kaggle artifact folder is `C:\Users\Oana\Desktop\Kaggle` on the owner's Windows machine. Keep the following files with their verified companions; no raw dataset or model binary is copied into Git.

| External file | Bytes | SHA-256 |
| --- | ---: | --- |
| `Stage-6.12-FastText-Candidate-Audit.zip` | 1,259,294,650 | `76aa7e378c8145d57cec87439ace5698b6525f5950d75297ae50776f129db480` |
| `Stage-6.12-FastText-Candidate-Compact-Audit.zip` | 747,528 | `8ff9ba849159ac80baf265669cc14636cf727c223dc07ef02e84240dc3f54835` |
| `Stage-6.12-FastText-Preflight-NativeFix-Audit.zip` | 148,065 | `a504e3a8e8a25c2b2b8fc0d5b4b25b606f6352725c886d7763d99c1224bc073a` |
| `fasttext-0.9.3-cp313-cp313-linux_x86_64.whl` | 4,712,604 | `1cf0c2660a087419f7a97c5ae422084d2d97529066484a2f7dc76eaf9845fc41` |
| `Stage-6.12-FastText-Kaggle.ipynb` | 63,228 | `056b4b926c987546a109e387e96d9390d5a78601733f006593ee0c1359d470c9` |

Verify the archive hashes against the original `.sha256` sidecars and the independently recorded values before accessing the members. The compact archive retains the audit evidence without the three large model binaries. The full archive is authoritative for the binaries and their exact member paths. Original validation predictions (without text), complete test XML, original logs and other audit evidence remain externally accessible through the source mapping. No held-out results are present. The executed Kaggle notebook and native wheel are retained externally; no academic notebook was changed.
