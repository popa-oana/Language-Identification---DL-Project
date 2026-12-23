# Language Identification — Deep Learning Research Project

## Academic Information

| Field | Details |
|---|---|
| Author | Oana Maria Popa |
| University | University of Craiova |
| Master's Programme | Software Engineering |
| Course | Deep Learning |
| Assigned Topic | 5.6 — Language Identification |
| Academic Year | 2026–2027 |

## 1. Project Overview

This project investigates automatic written language
identification using lightweight Transformer architectures.

Language identification is a multiclass classification
problem in Natural Language Processing (NLP), in which
a model determines the language of a given text.

The research focuses on the relationship between
classification performance, architectural complexity,
input text length and computational efficiency.

The project is designed as a reproducible experimental
study, with emphasis on algorithmic understanding,
scientific evaluation and critical analysis rather than
graphical application development.

## 2. Research Objectives

The main objectives of this research are:

- Design and implement a lightweight character-level
  Transformer for automatic language identification.
- Train and evaluate the proposed architecture using
  the WiLI-2018 benchmark dataset.
- Compare the Transformer with a supervised FastText
  baseline in terms of classification performance,
  inference speed and model size.
- Investigate the impact of input text length on
  language identification performance.
- Apply model quantization and evaluate its impact
  on computational efficiency and classification quality.
- Investigate the feasibility of browser-based inference
  using the quantized model.
- Ensure experimental reproducibility through documented
  configurations, source code and computational notebooks.

## 3. Model Methodology

The implemented classifier is a character-level, encoder-only Transformer.
The preprocessing pipeline supplies token IDs and a Boolean validity mask.
Trainable character embeddings are combined with sinusoidal positional
encoding and dropout. Stacked encoder blocks apply multi-head self-attention,
residual connections, layer normalization and position-wise feed-forward
networks with GELU and dropout. Masked mean pooling feeds a linear
classification head that returns raw logits.

The model components are separated from data loading and batching. The
training-fitted vocabulary and label mappings are reused across partitions.
The collator right-pads sequences and marks valid positions with `True`.
Attention and pooling exclude padding. The selected maximum length is
512 Unicode code points; 256 was studied as a preprocessing alternative.
The reference preprocessing configuration uses minimum frequency 1, batch
size 32, zero workers, disabled pinning and seed 42. The completed
validation-based selection retains the Full Tiny Transformer (seed 42,
best epoch 18) as the reference.

Normalization uses NFC and standardized whitespace, preserving case,
diacritics and punctuation. The character vocabulary reserves PAD and UNK.

Tiny, Small and Medium profiles are instantiated for Pilot and Full.
Pilot covers 20 languages with 679 vocabulary entries. Full covers 235
languages with 10,363 entries. Each profile uses dropout 0.1 and a head
dimension of 32.

| Profile | Model width | Heads | Encoder blocks | Feed-forward width |
|---|---:|---:|---:|---:|
| Tiny | 64 | 2 | 1 | 128 |
| Small | 128 | 4 | 2 | 256 |
| Medium | 256 | 8 | 4 | 512 |

Small was the initial primary candidate. The completed Full validation
comparison instead selected Tiny, with 711,979 trainable parameters. See
[Architectural and computational analysis](#architectural-and-computational-analysis)
and the [training comparison](results/training/phase_b_analysis.md).

## 4. Dataset

The experimental dataset is WiLI-2018
(Wikipedia Language Identification), introduced
by Martin Thoma in 2018.

The benchmark contains 235,000 Wikipedia text
samples covering 235 languages.

Dataset source:

https://zenodo.org/records/841984

Associated research paper:

https://arxiv.org/abs/1801.07779

### Dataset Analysis Findings

The dataset was acquired from the official source and its
archive integrity was verified against the published MD5
checksum. Exploratory analysis was completed in Google Colab.

| Indicator | Observed value |
|---|---:|
| Samples per official partition | 117,500 |
| Samples per language in each official partition | 500 |
| Character occurrences in official training | 43,352,210 |
| Distinct Unicode code points in official training | 10,806 |
| Dominant Unicode scripts across language classes | 27 |
| Complete-text coverage at 256 characters | 46.42% |
| Complete-text coverage at 512 characters | 82.20% |
| Shared normalized text representations across official partitions | 639 |
| Official test samples with normalized training overlap | 3,147 (2.6783%) |

Although the original class distribution is perfectly balanced,
duplicate content and unequal textual diversity introduce
important limitations. The analysis also shows that global
character frequency filtering can disproportionately affect
languages with large character inventories.

![Character coverage trade-off](results/eda/figures/07_vocabulary_coverage_tradeoff.png)

*Figure 1. Global and language-specific character exclusion
rates for candidate vocabulary frequency thresholds.*

### Experimental Partitions

The original official training partition was divided using
`StratifiedGroupKFold` with normalized text fingerprints as
group identifiers. The selected configuration uses seed 42
and fold 2 (one-based), selected from 15 candidates using
class balance criteria only. No official test information or
model performance was used for this selection.

| Partition | Full benchmark (235 languages) | Pilot (20 languages) |
|---|---:|---:|
| Effective training | 94,224 | 8,016 |
| Validation | 23,276 | 1,984 |
| Official test | 117,500 | 10,000 |
| Non-overlap official test | 114,353 | 9,989 |

No normalized textual groups are shared between the effective
training and validation subsets. The 20-language pilot is
obtained by filtering the established full partitions and is
intended for initial development and technical validation.

The complete official test set is preserved for the primary
evaluation. The non-overlap test subset excludes texts whose
normalized fingerprints occur in the official training set.
It is a complementary evaluation subset, not a separate
independent partition or a guarantee against all forms of
information leakage.

Further details: [Dataset Analysis](docs/dataset_analysis.md),
[EDA Notebook](notebooks/01_dataset_analysis.ipynb) and
[Experimental Partition Summary](results/eda/tables/experimental_partition_summary.csv).

## 5. Experimental Evaluation

The completed experimental study includes:

| Experiment | Objective |
|---|---|
| E01 - Transformer evaluation | Pilot and Full training and frozen-model evaluation |
| E02 - Model capacity | Compare Tiny, Small and Medium and assess seed stability |
| E03 - FastText comparison | Compare classification quality, efficiency and errors |
| E04 - Text length sensitivity | Evaluate paired prefixes on validation data |
| E05 - Quantization | Evaluate compression and select a candidate on validation data |
| E06 - Browser deployment | Validate client-side inference and separately assess frozen ONNX held-out performance |
| E07 - Diacritic robustness | Evaluate paired original and modified validation texts |

### Transformer training and reference selection

The Pilot and Full experiments compared Tiny, Small and Medium. On Full
validation at seed 42, macro-F1 was 88.6172%, 88.3459% and 88.2049%,
respectively. Tiny was selected by validation quality and model size.
The three Full Tiny seeds (42, 123 and 2026) yielded a mean validation
macro-F1 of 88.5088% (sample SD 0.2566 percentage points). The approved
reference is seed 42, run 001, best epoch 18; the other two seeds are
stability replications. See the [training artifacts](results/training/README.md)
and [comparative training analysis](results/training/phase_b_analysis.md).

### Held-out evaluation results

Stage 6.14 evaluated the frozen Full Tiny Transformer (seed 42, best
epoch 18) and supervised FastText `ft_base` (seed 42) using the common
512-code-point input budget and fixed 235-class label mapping.

| Scope | Samples | Transformer Accuracy | Transformer Macro-F1 | FastText Accuracy | FastText Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Official | 117,500 | 88.9089% | 88.9676% | 94.3021% | 94.4073% |
| Non-overlap | 114,353 | 88.7384% | 88.7274% | 94.2197% | 94.3217% |

FastText achieved higher accuracy and Macro-F1 in both scopes. On the
shared Kaggle CPU validation cohort, the Transformer had lower median
batch-size-one latency (3.629 versus 9.593 ms), while FastText had higher
batch-size-32 throughput (1,118.51 versus 88.62 examples/s). These timing
results are specific to the measured environment and settings. The
[held-out results report](docs/held_out_results.md) documents the paired
bootstrap intervals, efficiency measurements, limitations and provenance.
Aggregate artifacts are preserved in [run001](results/held_out/run001/);
the original audit archive and individual predictions remain external.

Stage 6.15 completed the extended paired comparison and error analysis
using the approved predictions. FastText obtained higher F1 in 198 of
235 official-test languages (196 in the non-overlap scope), while the
Transformer obtained higher F1 in 34 (36), with three ties in each scope.
The [comparative report](docs/comparative_error_analysis.md) documents
per-language distributions, paired outcomes, confusion differences,
overlap effects and efficiency limitations, with reproducible tables and
figures in [comparative_analysis](results/comparative_analysis/).

### Text-length sensitivity (E04)

Stage 6.16 completed E04 on fixed validation cohorts. Five versus fifty
whitespace-delimited units reduced macro-F1 by 58.95 percentage points for
Transformer and 42.51 for FastText. A complementary character experiment
covered all scripts using matched code-point prefixes. See the
[E04 results](docs/text_length_results.md) for all lengths, language and
script differences, figures and limitations.

### Quantization and browser deployment (E05 and E06)

E05 evaluated the trained Full Tiny model on the fixed 23,276-example
validation set. ONNX FP32 reproduced the PyTorch validation Top-1 labels;
INT8 B uses dynamic quantization of linear operations and character
embeddings. It reduces serialized graph size from 3,003,895 to 889,982
bytes (70.37%) with a 0.0291 percentage-point decrease in CPU macro-F1 at
batch size 1. INT8 B was selected on validation; INT8 A remains an archived
experimental alternative. See [E05 results](docs/onnx_e05_validation_results.md),
[freeze manifest](results/onnx_e05/selection/freeze_manifest.json) and
[erratum](docs/onnx_e05_errata.md).

E06 synthetic preprocessing and input-contract checks passed in Chrome
and Edge for both frozen graphs: 18 and 15 checks per browser, respectively.
FP32 passed 20/20 strict numerical parity cases; INT8 B passed 8/20, with
87/87 Top-1 agreement for both graphs in each browser. In the 12-condition
validation run (CPU, Chrome and Edge; FP32 and INT8 B; batch sizes 1 and 32),
browser outputs matched exactly between Chrome and Edge. At batch size 1,
FP32 CPU-WASM Top-1 and Top-5 set agreement were 100%; INT8 B Top-1
agreement was 23,260/23,276 per browser, despite incomplete strict
numerical parity. Browser INT8 B reached 88.5075% accuracy and 88.5870%
macro-F1 (0.0302 percentage points below FP32).

The approved Stage 7 deployment policy is **INT8 B at batch size 1**,
with FP32 retained as the selectable reference and alternative, using
ONNX Runtime Web 1.23.2, WASM SIMD, one thread, proxy disabled and all graph
optimizations. Batch size 1 avoids mixing different texts but does not
eliminate runtime drift. Timing observations are environment-specific;
Firefox remains unvalidated. See the [synthetic report](docs/onnx_e06_synthetic_results.md),
[validation report](docs/onnx_e06_validation_results.md) and
[Stage 7 closure](docs/onnx_stage7_closure.md).

### Supplementary diacritic robustness analysis (E07)

The approved validation-only E07 experiment used 12,056 examples from
120 eligible Latin-dominant classes (10,541 effectively modified prefixes).
On changed-only texts, supported-class macro-F1 fell from 87.7516% to
43.9657% for the Transformer and from 94.4833% to 89.7871% for FastText.
The supplementary analysis confirms the decline persists on the 8,669
effectively modified, untruncated examples (-43.9164 and -4.8737 percentage
points, respectively). These are descriptive results for the selected
validation cohort, not evidence about the entire benchmark. See the
[E07 protocol](docs/diacritic_robustness_protocol.md), [results](docs/diacritic_robustness_results.md)
and [supplementary error analysis](docs/diacritic_robustness_error_analysis.md).
The [focused confusion figures](docs/confusion_focus.md) reuse historical
aggregated results only.

### Frozen ONNX held-out extension (E06)

After Stage 7 closure, a separately authorized evaluation compared the
frozen FP32 and INT8 B graphs with Node.js WASM at batch size 1 using the
same 117,500 Official examples and their 114,353-example Non-overlap subset.
This is not a native CPU or Chrome/Edge evaluation.

| Scope | FP32 Accuracy | FP32 Macro-F1 | INT8 B Accuracy | INT8 B Macro-F1 |
|---|---:|---:|---:|---:|
| Official | 88.9089% | 88.9676% | 88.9013% | 88.9592% |
| Non-overlap | 88.7384% | 88.7274% | 88.7323% | 88.7180% |

Top-1 agreement was 99.4340% and 99.4255%, respectively. Small aggregate
changes and larger individual language changes are descriptive, not an
equivalence claim or a new model-selection decision. See the
[protocol](docs/onnx_held_out_protocol.md), [audited results](docs/onnx_held_out_results.md)
and [aggregate evidence](results/onnx_held_out/run001/).

All reported results derive from recorded experiments or analyses of saved
evidence. Other optional analyses remain outside the approved scope.

## 6. Technologies

### Development and Research

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pytest

### Deployment and Comparison Tools

- ONNX, ONNX Runtime and ONNX Runtime Web for quantization and deployment validation
- JavaScript and Node.js for browser deployment and WASM evaluation
- FastText for the supervised baseline comparison

### Development Environments

- JetBrains PyCharm
- Google Colab
- Jupyter Notebooks
- Git and GitHub

## 7. Computational Environment

The project uses complementary local Windows and cloud Linux environments
(Colab and Kaggle).

### Local Development

- Operating system: Windows 10, 64-bit
- Processor: AMD Ryzen 7 5700U
- Installed RAM: 8 GB
- Graphics: Integrated AMD Radeon Graphics
- Python: 3.12.10
- PyTorch: 2.9.1+cpu
- Execution device: CPU

### Cloud-Based Training

The initial Google Colab environment was validated
using the following configuration:

- Operating system: Linux, x86_64
- Python: 3.13.18
- PyTorch: 2.14.1+cu130
- GPU: NVIDIA Tesla T4
- Reported GPU memory: 14.56 GiB
- Total RAM: 12.67 GiB
- CUDA version reported by PyTorch: 13.0

### Exploratory Data Analysis

The reference EDA execution on 12 December 2026 used
Google Colab with a CPU runtime, Python 3.13.18,
Unicode 15.1.0, NumPy 2.4.6, Pandas 2.2.3 and
Scikit-learn 1.6.1. The complete package information
is recorded in the [EDA export inventory](results/eda/export_manifest.json).

Cloud resources may vary between sessions.
The actual configuration used for each experiment is recorded in its
provenance and [computational environment documentation](docs/computational_environment.md).

## 8. Reproducibility

The repository and its documented external artifacts provide:

- Versioned source code;
- Documented software dependencies;
- Dataset preparation instructions;
- Experimental configuration files;
- Computational notebooks;
- Versioned aggregate results and integrity inventories;
- Documented private raw outputs, checkpoints and model artifacts;
- Evaluation and visualization scripts;
- Step-by-step execution instructions.

The initial Windows development environment is
recorded in `requirements-local-lock.txt`.

### Supporting Documentation

- [Data Preprocessing](docs/data_preprocessing.md)
- [Software Quality](docs/software_quality.md)
- [Preprocessing Notebook](notebooks/02_data_preprocessing.ipynb)
- [Preprocessing Export Inventory](results/preprocessing/export_manifest.json)
- [Research Plan](docs/research_plan.md)
- [Transformer Training Artifacts and Reproduction](results/training/README.md)
- [FastText Implementation and Training](docs/fasttext_training.md)
- [FastText Model Selection](docs/fasttext_model_selection.md)
- [FastText Experiment Artifacts](results/fasttext/README.md)
- [Held-Out Evaluation Protocol](docs/held_out_evaluation_protocol.md)
- [Held-Out Evaluation Results](docs/held_out_results.md)
- [Held-Out Run 001 Artifacts](results/held_out/run001/)
- [Comparative and Error Analysis](docs/comparative_error_analysis.md)
- [Comparative Analysis Artifacts](results/comparative_analysis/)
- [Dataset Analysis](docs/dataset_analysis.md)
- [Computational Environment and Setup Instructions](docs/computational_environment.md)
- [Text-Length Protocol and Results](docs/text_length_protocol.md) ([results](docs/text_length_results.md))
- [E05 Quantization Results](docs/onnx_e05_validation_results.md)
- [E06 Browser Validation and Deployment](docs/onnx_stage7_closure.md)
- [Frozen ONNX Held-Out Results](docs/onnx_held_out_results.md)
- [E07 Diacritic Robustness Results](docs/diacritic_robustness_results.md)
- [Browser Presentation and Reproduction](docs/browser_presentation.md)
- [Local Environment Validation Results](results/environment/local_initial.json)

The project dependencies are defined in `requirements.txt`.

A reusable environment diagnostic script is available at
`scripts/check_environment.py`.

The diagnostic can be executed locally using:

```bash
python scripts/check_environment.py --device cpu
```

The script verifies the software dependencies, hardware
configuration, tensor operations, gradient computation
and basic neural network training functionality.

### Initial Environment Validation

The preliminary environment validation is available in:

[00 — Environment Setup and Validation](notebooks/00_environment_setup.ipynb)

This notebook verifies hardware availability,
software dependencies, tensor operations and
the basic neural network training pipeline.

It does not represent an evaluation of the
proposed language identification model.

### Dataset Analysis and Reproduction

[01 — Dataset Acquisition and Exploratory Data Analysis](notebooks/01_dataset_analysis.ipynb)

The notebook contains the acquisition, integrity verification,
statistical analysis, group-aware partitioning and result
export procedures, together with the recorded execution outputs.

To reproduce the analysis, open the notebook in Google Colab,
select a CPU runtime, review the reference environment in
[Computational Environment](docs/computational_environment.md)
and run the cells in order. The notebook downloads the original
dataset and verifies its checksum. No GPU is required for EDA.

The reference execution produced 63 exported artifacts:
36 statistical and methodological files, 22 figure files,
four partition manifests and one integrity inventory.
The inventory records the sizes and SHA-256 checksums of the
other 62 artifacts.

- [Statistical tables and metadata](results/eda/tables/)
- [Scientific figures (PNG and PDF)](results/eda/figures/)
- [Export integrity inventory](results/eda/export_manifest.json)
- [Full training-validation manifest](data/splits/train_validation_manifest.csv)
- [Official test overlap manifest](data/splits/test_overlap_manifest.csv)
- [Pilot training-validation manifest](data/splits/pilot_train_validation_manifest.csv)
- [Pilot test manifest](data/splits/pilot_test_manifest.csv)

For subsequent experiments, the preserved manifests define
the reference sample assignments. They must be reused instead
of generating new random splits. The raw dataset is not
versioned and is obtained from its official source.
When reading language identifiers with Pandas, use
`dtype=str` and `keep_default_na=False` to preserve the valid
language label `nan`. Convert boolean fields separately.

The notebook and exported results have undergone static
integrity and consistency checks. The recorded execution and
integrated artifacts have been audited. A fresh-runtime rerun
can be used to check reproducibility on a future Colab image.
Differences in software versions may affect regenerated
partitions and outputs; the preserved manifests remain the
reference for model comparisons.

### Preprocessing and Reproduction

[02 — Data Preprocessing](notebooks/02_data_preprocessing.ipynb) records the
pilot and full validation. At minimum frequencies 1, 2 and 5, vocabulary
sizes are 679, 466 and 379 for pilot and 10,363, 8,768 and 6,993 for full.
The initial configuration uses
`min_frequency=1`, `max_length=512`, `batch_size=32`, `num_workers=0`, `pin_memory=False` and
`seed=42`. These are the initial preprocessing settings; the subsequent
training and validation-based model selection are complete.

The Stage 4 consolidated suite passed 531 tests. Recorded statement, branch and
combined coverage were 96.95%, 93.75% and 95.99%. The preprocessing export
contains 87 files including the inventory.

To reproduce preprocessing, open notebook 02 in a Colab CPU runtime and run
the cells in order. Setup verifies the pinned pipeline revision and obtains
the official dataset outside the checkout. Save the executed notebook and
exports before the runtime ends. Timings and runtime versions may differ.
See [Data Preprocessing](docs/data_preprocessing.md) for the protocol and
[Software Quality](docs/software_quality.md) for coverage provenance.

### Testing and Software Quality

The historical Windows CPU audit collected 1,030 cases, with 1,022 passed
and 8 CUDA-dependent cases skipped. The 8 dedicated CUDA cases subsequently
passed on a Colab Tesla T4. Evidence for all 1,030 cases comes from these
separate executions.

| Scope | Statement coverage | Branch coverage |
|---|---:|---:|
| Production code | 97.81% | 95.00% |
| Model components | 100.00% | 97.96% |

Combined production-code coverage was 96.96%. The coverage values are from
the historical CPU audit. See [Software Quality](docs/software_quality.md)
and the [coverage summary](results/model_architecture/tables/historical_coverage.csv).

### Architectural and Computational Analysis

All six candidates passed structural validation. Theoretical and empirical
parameter counts agreed exactly.

| Profile | Pilot parameters | Full parameters |
|---|---:|---:|
| Tiny | 78,228 | 711,979 |
| Small | 354,452 | 1,621,739 |
| Medium | 2,287,380 | 4,821,739 |

The analysis included matrix-operation complexity and theoretical memory
estimates, 38/38 functional and numerical checks, 4/4 initialization and
4/4 stochastic reproducibility checks, and 8/8 dedicated CUDA tests.
The synthetic FP32 benchmarks completed 60 groups and 420 measured
observations, with 30 compatible CPU–CUDA comparisons. Timing depends on
the recorded hardware, software, input shape and operation. Theoretical
storage estimates do not measure peak memory. These synthetic checks do not
measure predictive performance; the later training experiments are reported
in [Section 5](#5-experimental-evaluation).

### Model Architecture and Reproduction

[03 - Model Architecture](notebooks/03_model_architecture.ipynb) documents
the design, numerical checks, resource estimates and compute-only benchmarks.
It imports the versioned model components and verifies the saved Pilot and
Full preprocessing mappings. Raw WiLI-2018 files are unnecessary for this
analysis.

Open notebook 03 in Google Colab and run the cells in order. Setup creates
a dedicated checkout of the pinned implementation revision
`99c7c604ad37c9abb56093ff350f9773c53cd5a3` and checks dependency
compatibility and preprocessing hashes. Use a GPU runtime for the CUDA
checks and comparisons. CPU-only runs cannot reproduce the CUDA evidence.
The reference benchmarks used one PyTorch CPU thread and an NVIDIA Tesla
T4, with three warm-ups and seven timed repetitions per group. Forward and
forward-and-backward workloads use synthetic inputs and exclude data loading
and optimizer updates. Record runtime differences when interpreting timings.

The exported [model architecture results](results/model_architecture/)
contain 91 files, including the [SHA-256 manifest](results/model_architecture/export_manifest.json).
The manifest records 90 artifacts and excludes itself. The 18 figures are
available in PNG and PDF formats. The manifest supports size and byte-integrity
checks. Save the executed notebook and export before the Colab session ends.
The notebook provides `download_model_archive()` for an explicit download.
See [Computational Environment](docs/computational_environment.md) for
runtime and local execution details.

### Training Infrastructure and Preliminary Deployment

Stage 6.8 validated the training and evaluation infrastructure on Windows,
independently on Linux, and on Kaggle CUDA. The final Kaggle suite passed
1,654/1,654 tests. Synthetic checkpoint tests confirmed deterministic
epoch-boundary resumption across independent sessions. See
[Software Quality](docs/software_quality.md) and
[Computational Environment](docs/computational_environment.md) for scope and
coverage.

Stage 6.8.1 validated legacy ONNX export, FP32 CPU parity and technical
execution of both dynamic INT8 variants. Chrome completed 162/162 cases with
single-threaded WASM. FP32 passed numerical and structural checks. Quantized
CPU-WASM strict parity was not achieved, and Edge portability was not
verified at this preliminary stage. FP32 was the preliminary reference.
These experiments used untrained models and synthetic inputs, so they do not
measure predictive accuracy. The completed trained-model E05/E06 research
and deployment decision are summarized in Section 5.

### Final reproducibility audit and artifact access

The owner-approved [final reproducibility audit](docs/software_quality.md#7-final-reproducibility-audit)
was completed on 2026-12-20 at implementation revision `07548ea`. The
local suite passed 1,744 Python tests with 17 explicit environment-related
skips and no failures or errors; 25 overlapping targeted ONNX Python tests
and 27 JavaScript tests passed separately. The audit verified available
experimental artifacts, local documentation links and the E06 local server
without repeating real-data inference. The later E07, frozen ONNX held-out
extension and browser presentation have separate documented checks. The
[post-audit closure checks](docs/software_quality.md#8-post-audit-implementation-closure-checks)
passed 1,770 Python tests (17 environment-related skips), 16 presentation
JavaScript tests and 27 frozen preprocessing JavaScript tests.

The checkout contains the reproducible source, tests, notebooks, fixed
manifests, compact aggregate results and artifact identities. The raw
WiLI-2018 files, trained checkpoints, ONNX graphs, native FastText binaries,
private audit archives and individual predictions are intentionally external.
Reproducing a run from frozen models or launching the browser demo requires
the corresponding verified external assets. On the reference machine these
archives are now stored in `D:\Kaggle`; substitute the actual archive location
when following historical instructions that refer to the former Desktop
folder. The demo is not a hosted service
or a self-contained fresh-clone application. Follow the experiment-specific
reports and inventories for exact external archive/member identities; obtain
the original dataset from its official source. The raw corpus and private
archive distribution are not part of this repository.

### Current Repository Structure

```text
browser_e06/                    # Frozen runtime harness and presentation UI
configs/                        # Experiment configurations
data/splits/                    # Four fixed experimental manifests
docs/                           # Protocols, environment, results and audits
notebooks/                      # Environment, EDA, preprocessing, model and E04
src/language_identification/    # Data, preprocessing, models, training, baselines, evaluation
scripts/                        # Training, evaluation, packaging, audit and browser tools
tests/                          # Python unit/integration and JavaScript tests
results/                        # Versioned aggregate experiments, figures and inventories
pyproject.toml                  # Package and test configuration
requirements.txt                # Core dependency ranges
requirements-local-lock.txt     # Initial Windows environment inventory
requirements-fasttext.txt       # FastText dependency guidance
.gitignore                      # Private and generated artifact exclusions
.gitattributes                  # Experimental byte-preservation rules
```

## 9. Development Roadmap

- [x] Requirements analysis
- [x] Initial research direction
- [x] GitHub repository initialization
- [x] Local Python environment configuration
- [x] PyTorch CPU validation
- [x] Google Colab GPU validation
- [x] Preliminary training pipeline validation
- [x] Research methodology specification
- [x] Experimental protocol definition
- [x] Computational environment documentation
- [x] Dependency configuration
- [x] Reusable environment diagnostic implementation
- [x] Dataset acquisition and integrity verification
- [x] Exploratory data analysis and visualization
- [x] Duplicate and textual overlap assessment
- [x] Group-aware experimental partitioning
- [x] Pilot dataset definition
- [x] EDA documentation and reference artifact preservation
- [x] Text preprocessing, tokenization and technical validation
- [x] Transformer implementation and architectural validation
- [x] Training and evaluation infrastructure validation
- [x] Preliminary ONNX export and dynamic INT8 feasibility validation
- [x] Preliminary Chrome WASM validation
- [x] Pilot training and hyperparameter validation
- [x] Full Transformer training, seed stability and validation-based reference selection
- [x] FastText baseline training and validation-based selection
- [x] Frozen-model evaluation on the official set and non-overlap subset
- [x] Comparative experimental and error analysis (E03)
- [x] Text length sensitivity analysis on validation data (E04)
- [x] Trained-model quantization evaluation and candidate selection on validation data (E05)
- [x] Synthetic browser checks (E06, Chrome and Edge)
- [x] Browser-based validation evaluation (E06, CPU, Chrome and Edge)
- [x] Deployment decision and Stage 7 closure (E06, INT8 B selected at batch size 1, FP32 retained as an alternative)
- [x] Final reproducibility audit completed and owner-approved
- [x] Diacritic robustness analysis on validation data and supplementary error analysis (E07, integrated)
- [x] Audited evaluation of frozen FP32 and INT8 B models on the official set and non-overlap subset (E06, Node.js WASM, batch size 1)
- [x] Practical browser demonstration and presentation interface refinement (E06)
- [x] Final scientific report
- [x] Scientific presentation

## 10. References

1. Vaswani, A., et al. (2017).
   Attention Is All You Need.
   https://arxiv.org/abs/1706.03762

2. Thoma, M. (2018).
   The WiLI Benchmark Dataset for Written
   Language Identification.
   https://arxiv.org/abs/1801.07779

3. Joulin, A., et al. (2017).
   Bag of Tricks for Efficient Text Classification.
   https://aclanthology.org/E17-2068/

4. Bishop, C. M., & Bishop, H. (2024).
   Deep Learning: Foundations and Concepts.
   Springer.
   https://www.bishopbook.com/

5. Sharma, A. (2020).
   Language Identification using Transformers.
   https://medium.com/swlh/language-identification-using-transformers-8511743604b7

## Project Status

The implementation and approved experiments E01-E07 are complete. Full Tiny
(seed 42, best epoch 18) and supervised FastText `ft_base` (seed 42) remain
the frozen references for the comparative research. Stage 7 and the final
reproducibility audit are owner-approved; the later E07 analysis and Node.js
WASM held-out extension are integrated without changing model selection.

The practical [browser audit](docs/browser_practical_audit.md) and approved
[presentation interface](docs/browser_presentation.md) are complete. INT8 B
is the deployment default at batch size 1 and FP32 remains the selectable
reference and alternative. The final scientific report and presentation are
complete. All planned project objectives have been achieved.

![E06 browser demonstration in Light theme, comparing INT8 B and FP32](docs/images/e06-browser-compare-light.png)

*Figure 2. Local browser demonstration comparing ONNX INT8 B and FP32 on an English text.*

### Start the local browser demonstration (Windows)

Prerequisites:

- 64-bit Python 3.12 (reference: 3.12.10) and the configured repository-local
  `.venv`; see the [Windows environment setup](docs/computational_environment.md#4-windows-setup-for-a-fresh-checkout).
- Node.js available on PATH (reference: 24.22.0).
- The verified private `Stage-7-E06-Synthetic-Run001-Final-Audit.zip` archive,
  stored outside Git; see the [browser presentation guide](docs/browser_presentation.md)
  for its identity and preparation details.

From the repository root, prepare the [presentation interface](docs/browser_presentation.md)
using the following PowerShell commands (substitute the actual external
archive path if stored elsewhere):

```powershell
$python = ".\.venv\Scripts\python.exe"
$bundle = "$env:TEMP\E06-Presentation-$([guid]::NewGuid().ToString('N'))"
& $python -B scripts/prepare_browser_demo.py --archive "D:\Kaggle\Stage-7-E06-Synthetic-Run001-Final-Audit.zip" --output $bundle
if ($LASTEXITCODE -ne 0) { throw "Preparation failed." }
node scripts/run_onnx_e06.mjs --bundle $bundle --serve --port 8765
```

Open <http://127.0.0.1:8765/> in Chrome or Edge and keep the terminal running.
Stop with Ctrl+C. Use a new external bundle for each preparation; no dependency
installation, CDN, or remote prediction service is needed. INT8 B is the default;
FP32 and Compare models are available. The approved example order is Romanian,
English, French, German, Greek, Spanish, Italian, Chinese, Japanese. The UI
displays language names, signed Top-5 logits, and local inference time;
Dark/Light themes and Unicode truncation are supported. The frozen models, preprocessing, and prior
[practical audit](docs/browser_practical_audit.md) are unchanged.
Firefox remains unvalidated.
