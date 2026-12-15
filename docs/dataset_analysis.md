# Dataset Analysis — WiLI-2018

- **Author:** Oana Maria Popa
- **Course:** Deep Learning, 2026–2027
- **Assigned topic:** 5.6 — Language Identification
- **Status:** Exploratory analysis completed; experimental partitions established
- **Reference execution:** 12 December 2026, Google Colab (CPU)

## 1. Purpose and scope

The exploratory data analysis (EDA) establishes the empirical foundation for a lightweight character-level Transformer for written language identification. It examines the structure of the WiLI-2018 benchmark, its linguistic representation, text lengths, Unicode character coverage, duplicate content and textual quality. The findings inform preprocessing, vocabulary construction, input sequence constraints and experimental partitioning.

The complete methodology, executable code, saved outputs and detailed interpretations are available in [01_dataset_analysis.ipynb](../notebooks/01_dataset_analysis.ipynb). This document summarizes the principal findings and their implications for model development. Exploratory decisions are based on the official training partition; the official test partition is inspected for structural consistency and textual overlap only, not for model selection. No language identification model was trained or evaluated during EDA.

## 2. Dataset provenance and structural validation

WiLI-2018 is a benchmark of Wikipedia text paragraphs for supervised language identification, introduced by Martin Thoma [1]. The original archive was acquired from [Zenodo](https://zenodo.org/records/841984) and checked against the expected MD5 checksum `3dc5bd41587811ad6b0d04ae2f235f84`. ZIP integrity and the availability of the seven expected source files were also verified.

| Property | Official training | Official test |
|---|---:|---:|
| Samples | 117,500 | 117,500 |
| Language classes | 235 | 235 |
| Samples per class | 500 | 500 |
| Empty texts or labels | 0 | 0 |
| Missing values | 0 | 0 |
| Class frequency standard deviation | 0 | 0 |
| Imbalance ratio | 1.0 | 1.0 |

The complete benchmark contains 235,000 samples. Both official partitions contain identical language label sets and are perfectly balanced by sample count. UTF-8 records are loaded in their original order with line terminators removed, and stable one-based identifiers of the form `train:000001` or `test:000001` preserve the correspondence between texts, labels and manifests.

The original archive remains unchanged. Its accompanying README reports 175,000 lines for the training files, which differs from the verified count of 117,500. The cause of this documentation discrepancy has not been independently established. The `urls.txt` file contains 87,569 lines and does not provide a directly aligned sample-level source mapping through line position alone.

Supporting results: [structural summary](../results/eda/tables/partition_summary.csv), [class balance](../results/eda/tables/class_balance_summary.csv), [class distribution figure](../results/eda/figures/01_training_class_distribution.png).

## 3. Linguistic representation and metadata

The original language metadata contain 235 unique labels, with complete coverage of the dataset classes. Language names and language family categories are available for every class. The 23 categories recorded in the source metadata include 122 Indo-European languages (51.91% of all classes), but should not be interpreted as a standardized linguistic taxonomy.

Writing system metadata are available for only 39 classes (16.60%); 196 records lack this attribute. The field originally named `ISO 369-3` is retained as provided, with 232 populated records. Its header differs from the conventional designation ISO 639-3. Missing descriptive values are not automatically imputed.

Supporting results: [metadata completeness](../results/eda/tables/metadata_completeness.csv), [language family distribution](../results/eda/tables/language_family_distribution.csv), [writing system metadata](../results/eda/tables/writing_system_distribution.csv).

## 4. Text length and input sequence constraints

Lengths are measured in Unicode code points and whitespace-delimited units using the official training texts. The latter measure is an operational approximation of word count, not a language-independent word segmentation method.

| Statistic | Unicode code points | Whitespace-delimited units |
|---|---:|---:|
| Mean | 368.955 | 54.5511 |
| Median | 271 | 41 |
| Minimum | 140 | 1 |
| 90th percentile | 664 | 102 |
| 95th percentile | 863 | 132 |
| 99th percentile | 1,492 | 231 |
| Maximum | 40,578 | 4,507 |

The length distributions are right-skewed. Language-specific median character lengths range from 168 for Aymara to 499.5 for Tibetan. Long samples are documented rather than automatically removed.

| Character limit | Complete-text coverage | Samples requiring truncation |
|---:|---:|---:|
| 64 | 0.00% | 117,500 |
| 128 | 0.00% | 117,500 |
| 256 | 46.42% | 62,958 |
| 512 | 82.20% | 20,913 |
| 1,024 | 96.91% | 3,633 |

![Cumulative character length distribution](../results/eda/figures/02_character_length_distribution.png)

*Figure 1. Empirical cumulative distribution of training text lengths in Unicode code points.*

Increasing the character limit from 256 to 512 improves complete-text coverage by 35.78 percentage points. However, the number of attention scores in standard dense self-attention grows quadratically with sequence length. Doubling a fixed sequence length therefore quadruples the theoretical attention matrix size, without implying a fourfold increase in total model runtime. A limit of 512 characters is retained as the primary candidate and 256 as an efficiency-oriented alternative. The final choice will be made using validation performance, memory consumption and runtime measurements.

### 4.1. Implications for short-text experiments

The official training partition contains 115,212 samples with at least five whitespace-delimited units (98.05%, covering 235 classes), but only 45,757 with at least 50 units (38.94%, covering 233 classes). Literary Chinese and Standard Chinese have no examples satisfying the latter threshold under this counting convention.

The requested five-versus-fifty-word experiment will use matched eligible source texts and a documented segmentation method. Both models will receive identical fragments, with language coverage and exclusion rates reported. Eligibility and input budget rules will be established using development data before final testing. Additional tokenizer truncation must be controlled so that the nominal 50-word condition is not silently shortened. A complementary fixed-character-length experiment will address limitations of whitespace-based segmentation across writing systems.

Supporting results: [length statistics](../results/eda/tables/text_length_summary.csv), [sequence coverage](../results/eda/tables/character_sequence_coverage.csv), [word-length eligibility](../results/eda/tables/word_length_coverage.csv), [word-length distribution](../results/eda/figures/03_word_length_distribution.png), [language-specific median lengths](../results/eda/figures/04_language_median_character_lengths.png).

## 5. Unicode diversity and vocabulary design

The official training corpus contains 43,352,210 character occurrences and 10,806 distinct Unicode code points, including 9,944 distinct letter characters. Unicode general categories and the official Script property [2] were examined using Unicode version 15.1.0. Dominant scripts are determined from letter occurrences with specific script values, excluding Common, Inherited and Unknown from the dominance calculation.

Twenty-seven dominant scripts were identified across the 235 classes, including Latin (151 classes), Cyrillic (31), Arabic (13), Devanagari (8) and Han (5). These results describe the observed corpus rather than the complete writing system inventory of each language. Nonspacing and spacing combining marks account for approximately 4.34% of character occurrences, supporting the preservation of linguistically meaningful marks.

Character inventories differ considerably between classes: Literary Chinese contains 4,065 distinct code points, whereas Minangkabau contains 84. Global frequency filtering must therefore be evaluated at both corpus and language levels.

| Minimum frequency | Candidate vocabulary size | Global UNK rate | Maximum per-language UNK rate | FP32 embedding (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 10,808 | 0.0000% | 0.0000% | 5.28 |
| 2 | 9,155 | 0.0038% | 0.4374% | 4.47 |
| 5 | 7,340 | 0.0155% | 1.5018% | 3.58 |
| 10 | 6,198 | 0.0330% | 3.1239% | 3.03 |
| 100 | 3,093 | 0.2966% | 19.3592% | 1.51 |

The estimated vocabulary sizes include PAD and UNK, and the embedding sizes assume 128 dimensions and FP32 weights. At a frequency threshold of 10, Literary Chinese has an estimated unknown character occurrence rate of 3.1239%, compared with 0.0330% globally. High aggregate coverage thus does not guarantee uniform language-specific coverage.

![Character coverage trade-off](../results/eda/figures/07_vocabulary_coverage_tradeoff.png)

*Figure 2. Global and language-specific unknown character rates under candidate frequency thresholds.*

A minimum frequency of one is adopted as the reference tokenizer configuration, with thresholds of two and five retained as optional experimental alternatives. These values are exploratory estimates, not measured classification results. The actual vocabulary will be fitted only on the effective training subset of the corresponding experiment. A zero unknown rate on the vocabulary construction corpus does not guarantee zero unknown characters on unseen inputs.

Supporting results: [Unicode inventory](../results/eda/tables/character_inventory.csv), [dominant script distribution](../results/eda/figures/05_dominant_unicode_scripts.png), [candidate vocabulary sizes](../results/eda/figures/06_candidate_vocabulary_sizes.png), [vocabulary analysis](../results/eda/tables/candidate_vocabulary_analysis.csv), [language-specific coverage](../results/eda/tables/vocabulary_coverage_by_language.csv).

## 6. Duplicate content, textual quality and leakage risk

Exact and normalized duplicate representations were indexed using SHA-256 fingerprints of UTF-8 text. Normalized representations use NFC and whitespace standardization, while preserving case, punctuation and diacritics. Original samples are not modified by the duplicate detection procedure.

| Indicator | Official training | Official test |
|---|---:|---:|
| Distinct textual representations | 114,819 | 114,780 |
| Duplicate groups | 466 | 491 |
| Samples in duplicate groups | 3,147 | 3,211 |
| Redundant occurrences beyond the first group member | 2,681 | 2,720 |
| Groups with conflicting labels | 30 | 45 |
| Samples in conflicting groups | 181 | 216 |
| Largest duplicate group | 308 | 330 |

Exact and normalized detection produced identical aggregate results. Across the two official partitions, 639 distinct representations are shared, involving 3,117 training and 3,147 test samples (2.6528% and 2.6783% of the respective partitions). Such overlap introduces a potential memorization-related evaluation bias; its actual effect on classification performance remains to be measured.

Textual redundancy is highly uneven across languages. Chechen contains only 77 distinct normalized texts among 500 training records (15.4%), and Haitian Creole contains 95 (19.0%). Conflicting labels are documented without assuming that every conflict is an annotation error. Numeric class balance does not establish equivalent textual diversity.

![Training duplicates by language](../results/eda/figures/08_training_duplicates_by_language.png)

*Figure 3. Training classes most affected by duplicate group membership.*

Text quality analysis identified 4,406 training samples containing Unicode formatting characters, 19 containing control characters, 33 containing private-use characters, 12 containing unassigned code points, 62 containing the replacement character and 32 containing no Unicode letters. These indicators are not mutually exclusive and do not establish that the affected samples are invalid. No loaded training text changed under NFC or whitespace standardization.

The reference preprocessing strategy retains letter case, diacritics, combining marks, punctuation, digits and formatting characters. NFC and whitespace standardization are nevertheless retained for consistent handling of external input. No automatic sample deletion or relabeling is adopted.

Supporting results: [duplicate summary](../results/eda/tables/duplicate_summary.csv), [cross-partition overlap](../results/eda/tables/cross_partition_overlap.csv), [overlap figure](../results/eda/figures/09_cross_partition_overlap.png), [text quality indicators](../results/eda/tables/text_quality_summary.csv), [textual diversity](../results/eda/tables/language_textual_diversity.csv).

## 7. Experimental partitions

The initial proposal of a conventional stratified 80:20 split was revised following duplicate detection. The reference partition uses `StratifiedGroupKFold` with five folds and normalized SHA-256 fingerprints as group identifiers. Three predefined seeds (42, 123 and 2026) generated 15 candidate partitions. All candidates retained all 235 classes in both development subsets.

Selection minimized mean absolute deviation from the target of 100 validation samples per class, followed by maximum class deviation, total validation size deviation, seed and fold number as tie-breakers. The selected configuration (seed 42, fold 2, one-based) achieved a mean absolute class count deviation of 7.9489. No test information or model performance was used to select the partition.

| Partition | Full benchmark | 20-language pilot |
|---|---:|---:|
| Effective training | 94,224 | 8,016 |
| Validation | 23,276 | 1,984 |
| Complete official test | 117,500 | 10,000 |
| Non-overlap official test | 114,353 | 9,989 |

No normalized groups are shared between effective training and validation. The validation class counts range from 21 to 124 in the full benchmark, compared with 87 to 120 in the pilot. Group independence is prioritized over exact class balance; reduced support for individual classes must be considered when interpreting validation metrics.

The non-overlap test subset excludes samples whose normalized fingerprints appear anywhere in the official training partition, including the validation portion. It retains all 235 classes, with 51–500 samples per class. It is a complementary subset of the complete official test set, not an independent benchmark and not a guarantee of absence of all leakage. Both evaluation scopes will use frozen models. Macro-F1 and per-language support will accompany accuracy because the non-overlap subset is not balanced.

The pilot is derived directly from the established partitions, with no additional random splitting. It consists of 20 predefined languages across six linguistic groups and three observed dominant scripts (16 Latin, three Cyrillic and one Greek). It supports technical validation and preliminary development but does not represent the complete multilingual diversity of WiLI-2018.

Supporting results: [candidate splits](../results/eda/tables/split_candidate_summary.csv), [split metadata](../results/eda/tables/split_metadata.json), [validation distribution figure](../results/eda/figures/10_validation_class_distribution.png), [pilot metadata](../results/eda/tables/pilot_metadata.json), [pilot distribution figure](../results/eda/figures/11_pilot_partition_distribution.png).

## 8. Reproducibility and preserved artifacts

The reference EDA run used Google Colab with Python 3.13.18, Unicode 15.1.0, NumPy 2.4.6, Pandas 2.2.3, Scikit-learn 1.6.1, Matplotlib 3.10.0, Seaborn 0.13.2 and tqdm 4.67.3.

The repository preserves 33 statistical CSV files, three JSON metadata files, 11 scientific figures in both PNG and PDF formats, four partition manifests and an integrity inventory. The [export manifest](../results/eda/export_manifest.json) records the source dataset checksum, execution environment, file sizes and SHA-256 checksums of the 62 individual artifacts. The original EDA archive contains these artifacts and the inventory itself, for a total of 63 files.

The experimental partition manifests are authoritative for subsequent training runs:

| Manifest | Purpose |
|---|---|
| [train_validation_manifest.csv](../data/splits/train_validation_manifest.csv) | Full development split, labels and group fingerprints |
| [test_overlap_manifest.csv](../data/splits/test_overlap_manifest.csv) | Official test overlap indicators |
| [pilot_train_validation_manifest.csv](../data/splits/pilot_train_validation_manifest.csv) | Pilot development split |
| [pilot_test_manifest.csv](../data/splits/pilot_test_manifest.csv) | Pilot test labels and overlap indicators |

To reconstruct the analysis, run the EDA notebook from the beginning in a Colab CPU runtime with network access. The notebook acquires the original archive, verifies its checksum and regenerates the outputs. Runtime versions can affect partition generation, so subsequent model experiments must consume the preserved manifests rather than silently generate new splits. CSV readers must preserve string labels, including `nan` (Min Nan Chinese), by disabling default missing-value inference for label fields.

The saved notebook outputs and all 63 exported artifacts passed integrity and consistency checks. The integrated artifacts were also compared byte-for-byte with the original export. A fresh-runtime end-to-end rerun remains to be completed before final submission. The raw dataset is excluded from the repository and must be obtained from the original source.

## 9. Conclusions and limitations

The EDA establishes a reference preprocessing configuration based on Unicode character-level tokenization, conservative normalization, preservation of character information and a minimum character frequency of one. The subsequent preprocessing validation compared 512 and 256 and selected 512 as the initial maximum length. Fixed group-aware partitions support fair Transformer–FastText comparisons, while the complementary non-overlap evaluation will help assess the influence of benchmark redundancy.

Important limitations include Wikipedia domain bias, incomplete writing system metadata, uneven textual diversity, conflicting labels, cross-partition overlap, imperfect whitespace-based word counting and the limited representativeness of the pilot. Exact and normalized fingerprint matching cannot rule out semantic similarity, common source articles or overlap introduced by truncation. These limitations will be carried forward into the interpretation of model performance.

The reusable dataset loader, normalization pipeline and character-level tokenizer have since been implemented and validated. The [preprocessing report](data_preprocessing.md) documents the measured results. Architectural effectiveness, classification accuracy and quantization performance remain open experimental questions.

## References

1. Thoma, M. (2018). *The WiLI benchmark dataset for written language identification*. arXiv:1801.07779. https://arxiv.org/abs/1801.07779. Dataset: https://doi.org/10.5281/zenodo.841984.
2. Unicode Consortium. *Unicode Standard Annex #24: Unicode Script Property*. https://www.unicode.org/reports/tr24/. Script data used: https://www.unicode.org/Public/15.1.0/ucd/Scripts.txt.
