# Data Preprocessing and Validation

## 1. Objectives and scope

The preprocessing pipeline prepares WiLI-2018 for character-level language identification. The pilot and full experiments validate data integrity, deterministic mappings, sequence handling and loading costs. No classifier performance is measured in this stage. The executed methodology and interpretations are preserved in [notebook 02](../notebooks/02_data_preprocessing.ipynb).

## 2. Architecture

The public interfaces are organized under `src/language_identification/`. The flow is source records and fixed manifests, validated splits, training-fitted mappings, encoded datasets, then collated tensors. The same mappings are applied unchanged to validation and test views.

| Module | Responsibility and public interfaces |
|---|---|
| [data/wili.py](../src/language_identification/data/wili.py) | `load_wili_partition`, `WiliSample`, `WiliPartition` and `WiliDatasetError` handle aligned UTF-8 records and stable IDs. |
| [data/manifests.py](../src/language_identification/data/manifests.py) | `load_manifest`, `load_experiment_manifests`, `validate_manifest_relationships`, `validate_reference_cardinalities` and `select_experiment_splits` validate and select fixed assignments. |
| [language_codes.py](../src/language_identification/language_codes.py) | `validate_language_code` validates language identifiers. |
| [preprocessing/normalization.py](../src/language_identification/preprocessing/normalization.py) | `normalize_text` and `compute_normalized_hash` define normalized text and fingerprints. |
| [preprocessing/vocabulary.py](../src/language_identification/preprocessing/vocabulary.py) | `CharacterVocabulary` constructs, looks up and serializes character mappings. |
| [preprocessing/labels.py](../src/language_identification/preprocessing/labels.py) | `LanguageLabelEncoder` maps labels to deterministic class IDs and supports JSON round trips. |
| [preprocessing/tokenizer.py](../src/language_identification/preprocessing/tokenizer.py) | `CharacterLevelTokenizer` encodes normalized code points using a fixed vocabulary. |
| [data/dataset.py](../src/language_identification/data/dataset.py) | `LanguageIdentificationDataset` returns `EncodedSample` objects on demand. |
| [data/collation.py](../src/language_identification/data/collation.py) | `collate_token_sequences` produces `PaddedBatch` with prefix truncation and right padding. |
| [data/dataloaders.py](../src/language_identification/data/dataloaders.py) | `LanguageIdentificationCollator` creates CPU tensors; `build_data_loaders` returns `ExperimentDataLoaders`. |
| [data/pipeline.py](../src/language_identification/data/pipeline.py) | `build_experiment_datasets` creates `ExperimentDatasets` with shared training-fitted mappings. |

## 3. Dataset loading

The official source archive has MD5 `3dc5bd41587811ad6b0d04ae2f235f84`. Records retain source order and receive one-based identifiers such as `train:000001`. Text and label alignment is checked. Labels are strings, including `nan`; CSV readers must disable default missing-value inference. Raw files remain outside version control.

## 4. Manifests and isolation

The four [fixed manifests](../data/splits/) determine assignments. The group-aware development split keeps normalized text groups together. The non-overlapping test is an ordered subset of the official test, excluding normalized overlap with official training. Other forms of similarity can remain.

| Partition | Pilot | Full |
|---|---:|---:|
| Languages | 20 | 235 |
| Effective training | 8,016 | 94,224 |
| Validation | 1,984 | 23,276 |
| Official test | 10,000 | 117,500 |
| Non-overlapping test | 9,989 | 114,353 |

## 5. Normalization and hashing

NFC may change the Unicode code-point representation through canonical composition while preserving linguistic information. Whitespace is collapsed and stripped. Case, punctuation and diacritics are retained. SHA-256 fingerprints use normalized UTF-8 text. The development group separation is validated against the preserved assignments.

## 6. Character vocabulary

`CharacterVocabulary.from_texts` counts effective training characters only. Retained characters follow deterministic ordering after PAD (0) and UNK (1). The measured vocabulary sizes include both reserved tokens.

| Minimum frequency | Pilot | Full |
|---|---:|---:|
| 1 | 679 | 10,363 |
| 2 | 466 | 8,768 |
| 5 | 379 | 6,993 |

## 7. Label encoding

`LanguageLabelEncoder.from_labels` assigns IDs in sorted label order. Expected labels validate observed training support. The mappings are shared across partitions within each experiment and remain independent between scopes.

## 8. Character tokenization

`CharacterLevelTokenizer` encodes each normalized Unicode code point as one ID. Unseen characters map to UNK. The tokenizer does not insert padding before collation.

## 9. Truncation, padding and masks

Sequences retain their first `max_length` IDs. Each batch is right-padded to its longest retained sequence. The Boolean `attention_mask` is true for valid positions and false for PAD. PyTorch Transformer expects `src_key_padding_mask` to be true for positions to ignore. For that interface, use `src_key_padding_mask = ~attention_mask`. Original lengths, effective lengths and sample IDs are preserved alongside input IDs and labels.

## 10. PyTorch datasets and loaders

Datasets encode samples on access. Training shuffles using a dedicated seeded generator; validation preserves source order. Loaders retain the final incomplete batch. Worker count and pinning are configurable through `build_data_loaders`.

## 11. Real-data validation

The [validation summary](../results/preprocessing/metadata/validation_summary.json) records verification of four source files, 117,500 development hashes, 117,500 test overlap indicators, four fixed manifests and 62 EDA artifacts. The full official test contains 3,147 overlapping records and the pilot test contains 11. Test statistics were inspected descriptively after configuration selection.

At the selected limit of 512, post-truncation UNK rates were 0.01075% for pilot official test and 0.01076% for its non-overlapping subset. The corresponding full rates were 0.00865% and 0.00882%. No entirely UNK sequences were observed in these views. The [test statistics](../results/preprocessing/tables/test_unknown_statistics.csv) are descriptive and were not used for selection.

## 12. Vocabulary and sequence analysis

At minimum frequency 1, full untruncated validation UNK rate was 0.00887%. The corresponding post-truncation rate at 512 was 0.00956%. Rates divide UNK tokens by valid tokens and exclude PAD. At frequency 5, untruncated full validation rates varied by language, including 2.3924% for `lzh`, 1.4886% for `wuu` and 1.3476% for `zho`. Aggregate coverage can conceal language-specific effects.

| Validation token retention | 256 | 512 |
|---|---:|---:|
| Pilot | 57.85% | 83.37% |
| Full | 60.29% | 82.64% |

Full validation had 14 exact training-prefix matches at 256 and one at 512. Pilot validation had none at either limit. No additional UNK-induced validation matches were observed in the evaluated configurations. Prefix equality does not measure semantic similarity or predictive impact. See the [trade-off table](../results/preprocessing/tables/preprocessing_tradeoff_summary.csv) and [collision summary](../results/preprocessing/tables/prefix_collision_summary.csv).

## 13. Padding and DataLoader benchmarks

The 24 padding configurations cover two scopes, training and validation, three batch sizes and two length limits. Efficiency is valid tokens divided by total padded positions; overhead is padding positions divided by total positions. Global ratios use sums across batches. At batch size 32, validation efficiency at 256 and 512 was 90.31% and 65.07% for pilot, and 87.87% and 60.22% for full. Longer context increases padding costs in these measurements.

The CPU benchmark used five repetitions per configuration and scope, giving 50 timing runs and 50 separate memory runs. Ten warm-up batches were required, with a common aligned sample interval of [1280, 1920) for pilot and [1280, 23168) for full. First-batch latency includes iterator startup. End-to-end timing includes exhaustion and worker shutdown. Steady-state throughput uses the common interval. Memory is sampled separately every 16 batches as main, worker and summed RSS. Shared pages may be counted multiple times and sampling can miss peaks.

At batch size 32 and length 512, mean steady-state throughput with zero versus two workers was 2,138.6 versus 1,496.7 samples/s for pilot and 1,772.2 versus 1,486.3 samples/s for full. Worker startup and runtime variability matter. The [performance summary](../results/preprocessing/benchmark/performance_summary.csv), [runs](../results/preprocessing/benchmark/dataloader_runs.csv) and [memory summary](../results/preprocessing/benchmark/memory_usage_summary.csv) retain dispersion and status information. These measurements describe the recorded CPU loader environment.

## 14. Reproducibility

The 18 successful checks comprise six mapping checks, eight independent-loader checks and four cross-worker checks. Reconstruction and JSON round trips validate mappings. Incremental batch signatures cover IDs, tensors and lengths across successive epochs and worker counts. The recorded multiprocessing method was `fork`. Cross-version and cross-platform bitwise equality is not guaranteed.

## 15. Selected initial configuration

The [experiment configuration](../results/preprocessing/metadata/experiment_config.json) records minimum frequency 1, maximum length 512, batch size 32, zero workers, `pin_memory=False`, seed 42, PAD ID 0 and UNK ID 1. This is the initial training configuration selected using development data and loading measurements. It is not a predictively optimized configuration. Test data did not inform selection.

## 16. Exported artifacts and reproduction

The [export inventory](../results/preprocessing/export_manifest.json) records 86 artifacts plus the inventory itself. The export contains six mapping/configuration files, 40 analysis CSVs, three benchmark CSVs, 17 figures in PNG and PDF, and three metadata JSON files. The [environment record](../results/preprocessing/metadata/environment.json) identifies the pinned pipeline revision and observed runtime.

Open notebook 02 in a Colab CPU runtime and run cells in order. Setup obtains the pinned source checkout, verifies the official dataset and fixed manifests, and records the runtime. Review compatibility checks before any dependency changes. Save the executed notebook and exported results before the runtime ends. Compare inventory hashes against the original export when checking byte integrity. Regenerated timings, timestamps and figure bytes may differ.

The `.gitattributes` rule `results/preprocessing/** -text` disables Git text conversion for the preprocessing export, preserving the original artifact bytes. A clean-checkout integrity check remains pending. Preserve the original checksums.

## 17. Limitations and model development

The pilot covers 20 languages and is not representative of all 235. Wikipedia domain bias, conflicting labels, unequal textual diversity and potential prefix overlap remain relevant. Character coverage and token retention do not establish classification accuracy. CPU loading results do not predict Transformer GPU training speed or memory use. Predictive validation and model comparisons remain future work.
