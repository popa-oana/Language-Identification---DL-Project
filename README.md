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
Attention and pooling exclude padding. The initial maximum length is
512 Unicode code points, with 256 retained as an efficiency alternative.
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

Small is the initial primary experimental configuration. Its predictive
superiority has not been established. The architecture and validation
evidence are summarized in [Architectural and computational analysis](#architectural-and-computational-analysis).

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

## 5. Experimental Directions

The planned experimental study includes:

| Experiment | Objective |
|---|---|
| Transformer evaluation | Assess the proposed architecture |
| FastText comparison | Evaluate accuracy, speed and model size |
| Text length analysis | Measure robustness to limited context |
| Model quantization | Evaluate compression and inference efficiency |
| Browser inference | Validate client-side model execution |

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

### Text-length sensitivity and optional extensions

Stage 6.16 completed E04 on fixed validation cohorts. Five versus fifty
whitespace-delimited units reduced macro-F1 by 58.95 percentage points for
Transformer and 42.51 for FastText. A complementary character experiment
covered all scripts using matched code-point prefixes. See the
[E04 results](docs/text_length_results.md) for all lengths, language and
script differences, figures and limitations.

Additional architecture and linguistic robustness experiments remain optional
and would require separate authorization. All reported results derive from
recorded experiments or analyses of their saved evidence.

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

- ONNX, ONNX Runtime and ONNX Runtime Web for preliminary deployment validation
- JavaScript for the browser feasibility harness
- FastText for the supervised baseline comparison

### Development Environments

- JetBrains PyCharm
- Google Colab
- Jupyter Notebooks
- Git and GitHub

## 7. Computational Environment

The project uses two complementary computational
environments.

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
The actual configuration used for each experiment
will be recorded separately.

## 8. Reproducibility

The project will provide:

- Versioned source code;
- Documented software dependencies;
- Dataset preparation instructions;
- Experimental configuration files;
- Computational notebooks;
- Raw experimental results;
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
storage estimates do not measure peak memory. No predictive performance
has been established.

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
CPU-WASM strict parity was not achieved, and Edge portability remains
unverified. FP32 is the preliminary deployment reference. These experiments
used untrained models and synthetic inputs. They do not measure predictive
accuracy. The [Research Plan](docs/research_plan.md) records the limitations
and Stage 7 follow-up work.

### Current Repository Structure

```text
data/splits/                     # Fixed experimental manifests
docs/                            # Research, environment and technical reports
notebooks/
  00_environment_setup.ipynb
  01_dataset_analysis.ipynb
  02_data_preprocessing.ipynb
  03_model_architecture.ipynb
src/language_identification/
  data/                          # Loading, manifests, datasets and batching
  preprocessing/                 # Normalization, mappings and tokenization
  models/                        # Configuration and Transformer components
  language_codes.py              # Label validation
tests/
  unit/
  integration/
results/
  environment/                   # Initial diagnostics
  eda/                           # EDA tables, figures and inventory
  preprocessing/                 # Mappings, analysis and metadata
  model_architecture/            # Configurations, checks, benchmarks and figures
scripts/check_environment.py
pyproject.toml
requirements.txt
requirements-local-lock.txt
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
- [x] Preliminary ONNX export and dynamic INT8 feasibility
- [x] Preliminary Chrome WASM validation
- [x] Pilot training and hyperparameter validation
- [x] Full Transformer training and validation-based reference selection
- [x] FastText baseline training and validation-based selection
- [x] Held-out model evaluation
- [x] Comparative experimental analysis and error analysis
- [x] Text length sensitivity analysis (E04, validation only)
- [x] Trained-model quantization evaluation on validation and candidate selection (E05)
- [x] Frozen FP32/INT8 B official/non-overlap evaluation (Node.js WASM BS1; audited)
- [x] E06 synthetic browser checks (Chrome and Edge)
- [x] E06 validation browser evaluation (CPU, Chrome and Edge)
- [x] E06 deployment decision and Stage 7 closure (INT8 B at BS1; FP32 alternative; validation scope)
- [x] Final reproducibility audit completed and owner-approved
- [x] E07 validation diacritic robustness and supplementary error analysis (integrated)
- [ ] Final technical report
- [ ] Scientific presentation

## 10. Preliminary References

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

Transformer Pilot, Full and seed-stability experiments are complete. Full
Tiny (seed 42) remains the approved Transformer reference. Stages 6.12 and
6.13 completed the supervised FastText candidate experiments, artifact
audit and owner-approved selection of `ft_base` using fixed validation
data. The [selection report](docs/fasttext_model_selection.md) documents
the measured results and the patched FastText 0.9.3 build. Stage 6.14
completed the approved held-out evaluation of both frozen models and
the controlled CPU efficiency measurements. The
[results report](docs/held_out_results.md) and
[aggregate artifacts](results/held_out/run001/) preserve the evidence.
Stage 6.15 completed the extended comparative and error analysis from the
archived predictions, with reproducible [results](docs/comparative_error_analysis.md).
Stage 6.16 completed [E04 text-length sensitivity](docs/text_length_results.md) on validation only. The [approved protocol](docs/text_length_protocol.md) and [aggregate exports](results/text_length/e04/run001/) preserve the design and evidence.

Stage 7 completed [E05 ONNX quantization evaluation on validation](docs/onnx_e05_validation_results.md).
The owner selected INT8 B (889,982 bytes; 70.37% smaller than ONNX FP32,
with a 0.0291 pp macro-F1 decrease at batch size 1) for E06.
ONNX FP32 remains the reference and INT8 A the documented alternative.
All three graph identities are preserved in the [E05 freeze manifest](results/onnx_e05/selection/freeze_manifest.json).
E06 browser implementation and synthetic checks have been completed in
Chrome and Edge using ONNX Runtime Web 1.23.2, WASM SIMD and one thread.
Both frozen graphs execute, and all 18 preprocessing and 15 contract checks
pass in each browser. FP32 passes strict CPU-WASM numerical parity in 20/20
cases; B passes 8/20 with 87/87 top-1 agreement in both browsers. B's
batch sensitivity and numerical drift remain documented limitations.
See the [E06 synthetic report](docs/onnx_e06_synthetic_results.md),
[aggregate evidence](results/onnx_e06/synthetic/run001/) and historical
[E06 plan](docs/onnx_e06_plan.md). The approved [E06 validation run](docs/onnx_e06_validation_results.md)
completed all 12 conditions (CPU, Chrome and Edge; FP32 and B; BS1 and BS32)
on 23,276 validation examples. At BS1, FP32 CPU-WASM Top-1 and Top-5 set
agreement were both 100%; INT8 B Top-1 agreement was 23,260/23,276 in
each browser, with strict numerical drift. Browser outputs matched exactly
between Chrome and Edge. The [aggregate evidence](results/onnx_e06/validation/run001/)
preserves the full results, batch-sensitivity and timing measurements.
The [Stage 7 closure report](docs/onnx_stage7_closure.md) documents the
local browser deployment decision: INT8 B at batch size 1, single-threaded
WASM, with ONNX FP32 as the selectable reference and alternative. Browser
B achieves 88.5075% accuracy and 88.5870% macro-F1 (0.0302 pp below FP32)
while reducing graph size by 70.37%. B does not satisfy strict CPU-WASM
numerical parity; batch size 1 avoids mixing different texts in one request
but does not eliminate runtime differences. The observed timing advantages
are environment-specific, and Firefox has not been validated. The
[closure integrity manifest](results/onnx_e06/closure/integrity_manifest.json)
records the verified audit archives and evidence. Stage 7 is complete and
approved within the authorized validation scope. The historical reports and
manifests retain their original bytes; see the [E05 erratum](docs/onnx_e05_errata.md)
for the corrected INT8 A BS32 macro precision (89.1678%). The owner has
separately authorized a [frozen ONNX held-out extension](docs/onnx_held_out_protocol.md)
using Node.js WASM at BS1. It is not part of the historical validation-only
Stage 7 closure; the selected model and deployment policy remain frozen.
The [held-out extension results](docs/onnx_held_out_results.md) are audited:
FP32 versus INT8 B macro-F1 is 88.9676% versus 88.9592% on Official
and 88.7274% versus 88.7180% on Non-overlap. Top-1 agreement is 99.4340%
and 99.4255%, respectively. The observed small aggregate changes and
larger individual language changes are descriptive, not an equivalence
claim or a new model-selection decision. This Node.js WASM run is not
a native CPU or Chrome/Edge evaluation.

The [final reproducibility audit](docs/software_quality.md#7-final-reproducibility-audit)
was completed and owner-approved on 2026-12-20 at implementation revision
`07548ea`. The full local Python suite passed 1,744 tests with 17 explicit
environment-related skips and no failures or errors; 25 targeted Python
ONNX tests and 27 JavaScript tests passed separately. The audit verified
available experimental artifacts, local documentation links and the E06
local server without repeating real-data inference. The implementation and
approved experimental scope are complete; the final scientific report and
presentation remain to be prepared.

## Optional E07 and practical demonstration follow-up

Stage 1-7 results and the final reproducibility audit remain approved.
The optional [E07 protocol](docs/diacritic_robustness_protocol.md) and
[local cohort audit](docs/diacritic_robustness_cohort_audit.md) are complete:
120 eligible Latin-dominant classes, 12,056 validation cases, 10,541
effectively modified prefixes. The private
[Kaggle CPU run](docs/diacritic_robustness_kaggle.md) is complete and its
[results and independent audit](docs/diacritic_robustness_results.md) are
integrated. For changed-only validation texts,
supported-class macro-F1 fell from 87.7516% to 43.9657% for the Transformer
and from 94.4833% to 89.7871% for FastText. These descriptive results concern
the selected validation cohort only; the frozen models and historical held-out
results remain unchanged. The supplementary [E07 error analysis](docs/diacritic_robustness_error_analysis.md)
confirms that the large decline persists on the 8,669 effectively modified,
untruncated examples (Transformer -43.9164 pp vs FastText -4.8737 pp in
supported-class macro-F1). It also reports directed confusion changes and
a presentation copy of the historical F1 figure with a non-overlapping legend.
The [focused confusion figures](docs/confusion_focus.md) reuse only
aggregated historical results. The scientific report and presentation
have not been started.

The [practical local browser follow-up](docs/browser_practical_audit.md)
completed 25/25 synthetic interactive checks in both Chrome and Edge;
stale predictions after text/model changes were corrected without changing
the frozen graphs or inference policy.

### Start the local browser demonstration (Windows)

From the repository root, with the existing Python virtual environment
and Node.js available, use the verified private E06 synthetic archive:

```powershell
$python = ".\.venv\Scripts\python.exe"
$bundle = "$env:TEMP\E06-Demo-$([guid]::NewGuid().ToString('N'))"
& $python -B scripts/prepare_browser_practical.py --archive "D:\Kaggle\Stage-7-E06-Synthetic-Run001-Final-Audit.zip" --output $bundle
node scripts/run_onnx_e06.mjs --bundle $bundle --serve
```

Open the printed loopback address in Chrome or Edge and keep the terminal
running while using the demo. Stop the server with Ctrl+C. A new external
bundle is required for each preparation; no dependency installation or
remote prediction service is needed. The default is frozen INT8 B at BS1;
FP32 is selectable. Text is processed locally, with the 512-code-point
limit and Top-5 predictions. See the [practical audit](docs/browser_practical_audit.md)
for compatibility and privacy-evidence limitations. Firefox is unvalidated.
