# Research Plan — Language Identification

- **Author:** Oana Maria Popa
- **University:** University of Craiova
- **Master's programme:** Software Engineering
- **Course:** Deep Learning, 2026–2027
- **Assigned topic:** 5.6 — Language Identification
- **Status:** Stages 1-7, including the approved E04 validation experiment and Stage 7 validation-only deployment evaluation, are complete. The final reproducibility audit has been completed and owner-approved. The final scientific report and presentation remain to be prepared. The separately authorized frozen ONNX official/non-overlap extension (Node.js WASM, BS1) and E07 validation diacritic robustness, including supplementary error analysis, are complete and independently audited. The practical browser audit and approved presentation interface are complete. Other optional analyses remain outside the approved scope.

## 1. Research scope and motivation

This project investigates automatic identification of the language of a written text using a lightweight character-level Transformer. The task is formulated as supervised, closed-set, multiclass classification: each input text is assigned one label from a predefined set of languages. Mixed-language texts and languages outside the training label set are not part of the primary task.

The central research problem is the trade-off between classification performance, available textual context, architectural complexity and computational efficiency. The work prioritizes algorithmic understanding and reproducible experimentation over graphical application development.

The assigned topic recommends WiLI-2018 and a lightweight Transformer or embeddings-based approach. Its three proposed extensions are included in the scope: comparison with FastText in terms of speed and size, evaluation on shorter inputs, and quantization for browser deployment. The completed architecture comparison and E07 validation diacritic robustness analysis are additional contributions.

## 2. Research questions and hypotheses

| ID | Research question | Working hypothesis |
|---|---|---|
| RQ1 | How effective is a lightweight character-level Transformer for written language identification? | H1: The model can learn discriminative orthographic patterns and achieve performance above a simple majority-class baseline on held-out data. |
| RQ2 | How does the Transformer compare with a supervised FastText model? | H2: FastText is expected to offer lower CPU inference latency, while contextual character representations may improve discrimination in some language groups. No overall accuracy advantage is assumed. |
| RQ3 | How does input text length affect language identification? | H3: Classification performance generally decreases as the available context becomes shorter; the magnitude may differ between models and languages. |
| RQ4 | How does quantization affect model size, classification quality and inference latency? | H4: INT8 quantization reduces the size of the quantized model components and is expected to reduce the serialized model size, potentially with a limited loss of classification quality. A latency improvement is not assumed. |
| RQ5 | How does architectural complexity affect the accuracy–efficiency trade-off? | H5: Increasing model capacity may improve classification but increases parameter count and computational cost; smaller models may provide a favorable trade-off. |

The hypotheses are provisional and will be evaluated against measured results. Any changes to the protocol will be dated, justified and committed before the corresponding final experiments. No hypothesis will be treated as established in advance.

## 3. Dataset and data management

### 3.1 Dataset

WiLI-2018 is a benchmark of 235,000 Wikipedia paragraphs covering 235 language labels, with an official train–test split [1, 2]. The original version 1.0.0 archive was acquired from Zenodo and verified against MD5 `3dc5bd41587811ad6b0d04ae2f235f84`. Both official partitions contain 117,500 records, exactly 500 per language. The original source files are retained unchanged outside version control; the applicable dataset license must be confirmed before any redistribution beyond the preserved analytical artifacts.

The exploratory data analysis (EDA), executed on 12 December 2026, is documented in [dataset_analysis.md](dataset_analysis.md) and [01_dataset_analysis.ipynb](../notebooks/01_dataset_analysis.ipynb). The analysis identified 10,806 distinct Unicode code points and 27 dominant scripts in the official training corpus. It also revealed uneven textual diversity despite balanced class frequencies, conflicting labels and cross-partition textual overlap. These observations motivate the revised experimental protocol below.

The target scope remains the full 235-label benchmark. A fixed 20-language pilot is used first for technical validation and resource measurements. It contains Romanian (`ron`), Italian (`ita`), French (`fra`), Spanish (`spa`), Portuguese (`por`), Catalan (`cat`), English (`eng`), German (`deu`), Dutch (`nld`), Swedish (`swe`), Danish (`dan`), Polish (`pol`), Czech (`ces`), Russian (`rus`), Ukrainian (`ukr`), Bulgarian (`bul`), Greek (`ell`), Turkish (`tur`), Hungarian (`hun`) and Finnish (`fin`). These classes span six linguistic groups and three observed dominant scripts (Latin, Cyrillic and Greek). The predominantly European selection is not representative of the full benchmark. If computational limitations require a reduced final scope, the actual language set and justification will be explicitly reported; results will not be presented as full-benchmark results.

### 3.2 Data partitions

The original proposal of a conventional stratified 80:20 split was revised after identifying 466 duplicate groups in the official training partition, including 30 groups with conflicting labels. No automatic deduplication, deletion or relabeling is adopted for the reference experiment.

The effective training and validation subsets were established with `StratifiedGroupKFold` (five folds, Scikit-learn 1.6.1), using SHA-256 fingerprints of NFC-normalized, whitespace-standardized texts as group identifiers. Fifteen candidates were generated with seeds 42, 123 and 2026. Candidates were required to contain all 235 labels in both subsets; selection minimized mean absolute deviation from 100 validation records per class, followed by maximum class deviation, total validation size deviation, seed and fold number. The selected candidate is seed 42, fold 2 (one-based), with a mean absolute class count deviation of 7.9489. No test information or model performance was used for this selection.

| Partition | Full benchmark | 20-language pilot | Role |
|---|---:|---:|---|
| Effective training | 94,224 | 8,016 | Parameter fitting and vocabulary construction |
| Validation | 23,276 | 1,984 | Model and hyperparameter selection |
| Complete official test | 117,500 | 10,000 | Primary held-out evaluation |
| Non-overlap official test | 114,353 | 9,989 | Complementary held-out evaluation |

The full development split corresponds to 80.1906% training and 19.8094% validation; the pilot split corresponds to 80.16% and 19.84%. All normalized groups, including conflicting-label groups, remain in a single development subset. No normalized group is shared between training and validation. Full validation support ranges from 21 to 124 samples per class, and pilot validation support from 87 to 120. Group independence takes precedence over exact class balance. The pilot inherits the full split by label filtering without additional random partitioning.

The official test partition is preserved unchanged and is not used for parameter fitting, vocabulary construction, preprocessing optimization, hyperparameter selection or checkpoint selection. Structural auditing identified 639 distinct normalized representations shared between the official partitions, affecting 3,147 official test samples. The complementary non-overlap subset excludes every test record whose normalized fingerprint occurs anywhere in the original official training partition (including the validation subset). It retains all 235 labels, with 51–500 records per class. This is a subset of the primary test set, not an independent benchmark. Its construction does not eliminate semantic, source-level or truncation-induced overlap. Both test scopes were evaluated only with frozen configurations; the observed overlap is a limitation of the reference benchmark, not evidence of measured memorization. A separately specified deduplication experiment may be considered after the required experiments.

The authoritative assignments are preserved in [train_validation_manifest.csv](../data/splits/train_validation_manifest.csv), [test_overlap_manifest.csv](../data/splits/test_overlap_manifest.csv), [pilot_train_validation_manifest.csv](../data/splits/pilot_train_validation_manifest.csv) and [pilot_test_manifest.csv](../data/splits/pilot_test_manifest.csv). Subsequent runs must load these manifests rather than generate a new split. Stable sample identifiers must be reconstructed from the original record order, and label alignment, normalized training fingerprints and group independence verified. CSV readers must preserve string labels such as `nan` (Min Nan Chinese), e.g. with `dtype=str` and `keep_default_na=False`; Boolean indicators must be parsed explicitly.

### 3.3 Preprocessing and tokenization

The implemented text normalization uses Unicode NFC followed by whitespace standardization (`" ".join(text.split())`), preserving case, diacritics, combining marks, punctuation, digits and other original character information. No loaded official training text changed under either operation in the EDA. Both operations are retained for consistency with external input. The quality audit identified unusual characters and samples without letters; no automatic removal of these samples or all Unicode formatting characters is planned. Lowercasing, diacritic removal and other alternatives may be assessed separately. Empty normalized inputs will be rejected or handled explicitly.

The validated pipeline uses Unicode code-point tokens, with a deterministic vocabulary constructed exclusively from the effective fitting partition for the corresponding experiment. A minimum character frequency of one is the reference candidate: the exploratory inventory of 10,806 characters plus padding (`PAD`) and unknown (`UNK`) tokens would require approximately 5.28 MiB for a 128-dimensional FP32 embedding matrix. A global frequency threshold of 10 yielded a corpus-level unknown occurrence rate of 0.0330%, but 3.1239% for Literary Chinese. This motivates avoiding aggressive global filtering; thresholds of two and five remain optional compression candidates. Vocabulary sizes and unknown rates were measured on the effective training and validation data. No vocabulary is constructed from the official test or validation partition.

The vocabulary, label mapping, maximum input length and truncation rule are recorded in the preprocessing artifacts and retained with trained models. Padding is excluded from attention and pooling. E06 reproduces the same normalization and character indexing in JavaScript.

The initial maximum sequence length is 512 Unicode code points, selected after comparing it with the 256-character alternative. The EDA found that these limits cover 82.20% and 46.42% of the original official training texts in full, respectively. These are exploratory coverage estimates rather than evidence of classification performance. The initial configuration uses minimum frequency 1, maximum length 512, batch size 32, zero workers, disabled pinning and seed 42. Selection used development data and CPU loading measurements. Truncation rates and prefix collisions were audited by scope and language where applicable. The completed model-selection and held-out comparisons retain this input budget. FastText receives the same normalized, character-limited source text, without additional model-specific content removal. Native unrestricted-input results may be reported separately and clearly labeled.

## 4. Deep learning methodology

### 4.1 Implemented Transformer

The character-level encoder-only classifier is implemented in PyTorch, following the attention principles introduced by Vaswani et al. [3]. It is designed for training from randomly initialized parameters. Predictive training was completed in Stages 6.9 and 6.10; see the [training comparison](../results/training/phase_b_analysis.md).

The pipeline supplies character IDs and a Boolean mask of valid positions. Scaled, trainable character embeddings are combined with fixed sinusoidal positions and dropout. Independent Post-LN encoder blocks apply multi-head self-attention, residual connections, layer normalization and position-wise feed-forward networks with GELU and dropout. Padding is excluded from attention and masked mean pooling. The linear head returns logits.

Attention uses `softmax(Q K^T / sqrt(d_k)) V` with invalid keys masked before softmax. The head dimension is `d_model / num_heads`. Cross-entropy is computed from logits during training. Softmax probabilities will require separate calibration assessment before interpretation as confidence.

### 4.2 Candidate configurations

| Hyperparameter | Tiny | Small (initial primary model) | Medium |
|---|---:|---:|---:|
| Embedding dimension | 64 | 128 | 256 |
| Attention heads | 2 | 4 | 8 |
| Encoder blocks | 1 | 2 | 4 |
| Feed-forward dimension | 128 | 256 | 512 |
| Dropout | 0.1 | 0.1 | 0.1 |

These are candidate configurations, not validated optimal settings. The original Medium candidate was conditional on pilot resource measurements; all three profiles were ultimately evaluated. Since these profiles change several variables together, their comparison measures the combined effect of model capacity, not the isolated effect of one hyperparameter. If resources permit, an additional controlled ablation will vary encoder depth alone while keeping other settings fixed.

#### 4.2.1 Architectural and computational validation

The three profiles were instantiated with the training-derived Pilot and Full mappings. Small was the initial primary candidate; the subsequent Full validation comparison selected Tiny (seed 42, best epoch 18).

For vocabulary size `V`, model width `D`, feed-forward width `F`, depth `N` and class count `C`, the implemented trainable parameter count is `VD + N(4D² + 2DF + 9D + F) + DC + C`. Theoretical and empirical counts agree for all six configurations.

Counts range from 78,228 for Pilot Tiny to 4,821,739 for Full Medium. The [parameter table](../results/model_architecture/tables/parameter_counts.csv) records each configuration.

For batch size `B` and sequence length `T`, the encoder matrix operations scale as `N B (4TD² + 2TDF + 2T²D)` MACs. The classification projection adds `BDC` MACs. One MAC is counted as two estimated FLOPs. These estimates omit non-matrix operations and memory-access costs.

The theoretical memory analysis separates parameter and buffer storage, intermediate tensors and optimizer-related storage. Full Small requires an estimated 6.44 MiB for FP32 parameters and buffers and 24.75 MiB for static FP32 AdamW training storage. A single FP32 attention matrix at `B=16` and `T=512` has a 64 MiB payload for Small. These values are not measured peak memory.

[Notebook 03](../notebooks/03_model_architecture.ipynb) records 6/6 structural validations, 38/38 functional and numerical checks, 4/4 initialization and 4/4 stochastic reproducibility checks. The synthetic FP32 benchmarks completed 60 groups and 420 observations, yielding 30 compatible CPU–CUDA comparisons. They used three warm-ups and seven timed repetitions per group on a Colab CPU with one PyTorch thread and a Tesla T4. Forward-and-backward timing includes loss and gradient computation and excludes optimizer updates and data loading. These results characterize computational feasibility under the recorded conditions. These architecture-only checks do not measure predictive effectiveness; the later training experiments do.

### 4.3 Training procedure

The initial candidates specified AdamW, learning rate 0.0003, batch size 32 or 64, cross-entropy loss and a maximum of 20 epochs with early stopping. A starting early-stopping patience of 3 epochs and weight decay of 0.01 were proposed. Validation macro-F1 was the model-selection metric. The effective settings and selected checkpoints are preserved in the [training artifacts](../results/training/README.md); pilot validation preceded Full training.

Full Tiny was trained at seeds 42, 123 and 2026 on the same fixed split. The [training analysis](../results/training/phase_b_analysis.md) reports mean and sample standard deviation; the approved seed 42, best epoch 18 remains the reference. The other seeds are stability replications. Seeds do not guarantee bitwise reproducibility across hardware and software versions.

Stage 6.8 validated the training and evaluation infrastructure on Windows,
independently on Linux, and on Kaggle CUDA. Synthetic checkpoint experiments
confirmed deterministic epoch-boundary resumption across independent Kaggle
sessions. The final Kaggle suite and coverage are reported in
[Software Quality](software_quality.md). These checks establish infrastructure
behavior under the recorded conditions. They do not establish convergence or
predictive performance.

### 4.4 FastText baseline

The supervised FastText classifier was trained on the same fitting data and language labels as the Transformer [4, 5]. Character n-grams were explicitly enabled, rather than relying on library defaults. The candidate configurations and validation-based selection record embedding dimension, n-grams, hash bucket size, learning rate, epochs and thread count. No external pretrained embeddings were used in the primary comparison.

The public pretrained FastText language identifier is not the primary baseline because its language coverage and training corpus differ from this experimental setup. If it is later included, the comparison will use a separately documented shared label set and will acknowledge potential training-corpus overlap.

Stages 6.12 and 6.13 completed the three supervised FastText candidate experiments and owner-approved selection of `ft_base` by observed validation macro-F1 and serialized size. The candidates used a project-patched FastText 0.9.3 native build with unchanged approved configurations. The [selection report](fasttext_model_selection.md) records the configurations, measured results, exact build identity and limitations. The [held-out protocol](held_out_evaluation_protocol.md), including the approved Transformer reference, remains unchanged. Stage 6.14 completed the frozen-model held-out comparison and controlled CPU efficiency measurements. The [held-out results report](held_out_results.md) documents the measured outcomes, paired intervals and limitations.

## 5. Experimental protocol

| ID | Experiment | Scope and principal outputs |
|---|---|---|
| E01 | Transformer development and evaluation | Pilot validation; final held-out accuracy, macro-F1, loss curves and per-language results. |
| E02 | Model capacity comparison | Tiny versus Small; Medium if feasible. Parameter count, accuracy, macro-F1 and runtime. Optional controlled depth ablation. |
| E03 | Transformer versus FastText | Same data splits and text input budget; classification metrics, CPU latency, throughput and serialized model size. |
| E04 | Text length sensitivity | Paired text prefixes of 1, 3, 5, 10, 20 and 50 words on an eligible cohort; character-length evaluation across writing systems. |
| E05 | Quantization | PyTorch-to-ONNX parity, ONNX FP32 versus INT8 accuracy, macro-F1, model size and CPU latency. |
| E06 | Browser deployment | Frozen FP32 and INT8 B via ONNX Runtime Web; synthetic checks and validation measurements; separate post-selection Node.js WASM official/non-overlap extension at batch size 1. |
| E07 | Diacritic robustness (secondary) | Paired original and modified texts for selected relevant languages, without retraining; report absolute performance changes. |

### 5.1 Classification evaluation

Primary metrics are accuracy and macro-averaged F1. Macro precision, macro recall, per-language F1, support and confusion matrices will provide additional information. The full confusion matrix may be supplemented with readable plots of frequent confusion pairs and selected language groups. The label set and averaging convention will be fixed for each comparison, with explicit handling of absent classes and zero divisions.

The primary final evaluation uses the complete official test set, accompanied by the fixed non-overlap subset. Both scopes will report accuracy, macro-F1 and per-language support; the non-overlap subset is not balanced. The optional majority-class sanity-check implementation fits the training labels only, with deterministic tie handling; it is covered by synthetic tests, but no separate held-out majority-baseline result is reported in Run001. H1 must not be described as a measured paired comparison with that baseline. Training and validation curves will be saved. Representative errors will be inspected without using the final test results to retune the reported models. When feasible, paired bootstrap confidence intervals for differences in accuracy or macro-F1 will be computed from the same held-out examples. Any exploratory analysis will be labeled as such.

Stage 6.14 completed the primary and complementary evaluations under the approved protocol, using the frozen Full Tiny Transformer (seed 42, best epoch 18) and FastText `ft_base` (seed 42). Both models received the same 512-code-point inputs and used the fixed 235-class mapping.

| Scope | Samples | Transformer Accuracy | Transformer Macro-F1 | FastText Accuracy | FastText Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Official | 117,500 | 88.9089% | 88.9676% | 94.3021% | 94.4073% |
| Non-overlap | 114,353 | 88.7384% | 88.7274% | 94.2197% | 94.3217% |

Transformer minus FastText Macro-F1 was -5.4397 percentage points (95% interval [-5.6003, -5.2847]) on the official scope and -5.5944 points ([-5.7625, -5.4311]) on the non-overlap scope. The 2,000 paired, class-stratified replicates per scope quantify conditional uncertainty for the frozen models and observed class counts. The overlapping scopes are not independent; the intervals do not account for training-seed variability, related-text dependence or multiplicity. Full aggregate and per-language evidence is available in [Held-Out Evaluation Results](held_out_results.md) and [run001](../results/held_out/run001/). No test-based reselection or retraining was performed.

Stage 6.15 (E03) extended the approved held-out comparison through descriptive per-language distributions, paired error outcomes, normalized-overlap effects and signed confusion-matrix differences. FastText had higher F1 for 198/235 official and 196/235 non-overlap classes; Transformer had higher F1 for 34 and 36, respectively, and three classes tied in each scope. The models were jointly correct on 102,554 official examples and 99,571 non-overlap examples. The [comparative and error analysis](comparative_error_analysis.md) provides the complete measured evidence, reproducible artifact inventory and limitations. No new inference or test-based model selection was performed.

### 5.2 Input-length evaluation

Models remain frozen during E04. The owner approved a validation-only design in Stage 6.16 preparation, superseding the earlier prospective official-test cohort. The fixed validation split contains 23,276 examples. Use the same cohort for paired whitespace-delimited prefixes of 1, 3, 5, 10, 20 and 50 units: classes with EDA-dominant Latin, Cyrillic or Greek scripts, at least 50 units, and a first-50-unit prefix of at most 512 Unicode code points. The 50-unit prefix is the reference. Whitespace units are an operational approximation of words, not universal segmentation. Exclude shorter or over-budget examples from every word condition.

The complementary character experiment uses all script groups, a fixed cohort with at least 200 normalized code points, exact prefixes of 10, 25, 50, 100 and 200 code points, and the full normalized input within the 512-point budget as reference. Report class/script coverage, exclusions, accuracy, macro metrics and paired descriptive differences. Both models retain the fixed 235-label output space. See the [E04 protocol](text_length_protocol.md) and [Kaggle procedure](text_length_kaggle.md). Stage 6.16 completed the approved validation-only run. The [E04 results](text_length_results.md) document the measured length effects, paired differences and limitations. The word cohort contains 7,140 examples across 182 classes, and the character cohort contains 16,546 examples across 235 classes.

### 5.3 Efficiency benchmarking

The approved CPU comparison uses the same physical device and fixed input samples, batch sizes and thread settings. The completed run includes a batch-size-one latency test and a separate throughput test. Model loading will be excluded from steady-state measurements and may be reported separately. Warm-up runs will precede repeated timed measurements; median and 95th-percentile latency and throughput will be reported. End-to-end timing includes normalization, tokenization and prediction; model-only timing is supplementary where comparable.

The local Windows laptop is the intended deployment and CPU benchmark platform. If a compatible FastText installation cannot be validated there, both models will instead be compared on the same Linux CPU environment; results from different machines will not be directly compared as if measured under identical conditions. GPU training time will be reported separately with its hardware context, rather than used as a controlled CPU speed comparison.

Model size will include serialized weights and required inference assets (vocabulary, label mapping or equivalent), with component sizes reported separately. Parameter counts and file sizes in bytes or MiB will be recorded. FastText hash bucket size is a relevant size-control parameter.

The Stage 6.14 controlled comparison used the same Kaggle Linux CPU (Intel Xeon at 2.20 GHz), 1,000 fixed validation inputs and one inference thread per model. The observed median batch-size-one latencies were 3.629 ms (Transformer) and 9.593 ms (FastText). Batch-size-32 throughputs were 88.62 and 1,118.51 examples/s, respectively. Thus the latency expectation in H2 was not supported in this setting, while FastText achieved substantially higher batch throughput. These results are environment- and implementation-specific. The archived provenance records serialized checkpoint, native model and mapping sizes; the Transformer training checkpoint includes training state, so deployment-specific model sizes will be assessed separately. See [Held-Out Evaluation Results](held_out_results.md).

## 6. Quantization and browser execution

The original protocol specified export of the selected Transformer to ONNX FP32, checking prediction agreement and numerical tolerances against PyTorch before dynamic post-training INT8 quantization of supported operators [6]. The actual quantized operators and remaining floating-point components are documented in the E05 reports; the complete graph is not described as fully INT8.

The protocol required compatibility with ONNX Runtime Web using the WebAssembly execution provider [7]. An early export and browser smoke test on an untrained Small model reduced integration risk before final training. The subsequent E05/E06 reports record trained-model operator compatibility and numerical limitations. A desktop-only quantized export is not sufficient to satisfy the browser extension.

The original plan calls for FP32 and quantized models to be evaluated on the same held-out examples, with absolute accuracy and macro-F1 differences, file size reduction, prediction agreement and runtime measurements. The original owner-authorized Stage 7 execution was validation-only; the later separately approved frozen FP32/INT8 B held-out extension is documented in [ONNX held-out results](onnx_held_out_results.md). The E06 reports record browser version, runtime version, execution provider, thread settings, loading time and warm inference latency. The HTML/JavaScript demonstration executes locally without a prediction server. Tokenization and label mapping parity were verified using shared test cases, including non-Latin characters and supplementary Unicode code points.

### 6.1 Preliminary feasibility results

The unchanged Full Small Transformer was exported through the legacy ONNX
exporter at opset 18 after modern graph capture failed. FP32 PyTorch-ONNX Runtime
CPU parity passed all 54 cases. Dynamic INT8 produced executable linear-only
Variant A and linear-plus-embedding Variant B, reducing serialized size by
12.402% and 71.042%, respectively.

ONNX Runtime Web 1.23.2 completed 162/162 Chrome cases using single-threaded
WASM SIMD. FP32 passed all 54 cases and 9/9 browser structural comparisons.
The maximum absolute Chrome-CPU error was 2.145767211914062e-6 at
atol=2e-5 and rtol=1e-4. The 284 sample evaluations include eight additional
sample evaluations from repeated cases relative to the 276 in Stage 6.8.1.3.

Both quantized graphs executed successfully. Strict same-graph CPU-WASM
parity failed, and each variant passed 8/9 browser structural comparisons,
with sensitivity to batch composition. Repeated outputs were bitwise
identical. Within Chrome, agreement with Chrome FP32 was 280/284 and 272/284
for top-1 and 269/284 and 253/284 for top-5 sets for A and B, respectively.
The corresponding CPU top-1 agreements with CPU FP32 were 226/284 and
227/284. The cause of the runtime differences has not been established.

These experiments used untrained models and synthetic inputs. Agreement
does not measure predictive accuracy. FP32 is the preliminary deployment
reference. The inference interface must validate matching rank-two int64
IDs and Boolean masks, the ID range 0-10362, PAD ID 0 mask consistency,
lengths 1-512 and at least one valid token per row. Edge did not reach
inference during this preliminary study, so its portability was not
verified at that stage.
These preliminary limitations motivated the completed Stage 7 trained-model
evaluation, tokenization parity and cross-browser checks below.

The supplementary closure record is
`Language-Identification-Stage-6.8.1.4-Closure-Audit.zip`
(SHA-256
`8d8ae665499fb7a3d0dc9f6d52dfd19781991b441edf199ad8d70ba16c175ef3`).
It preserves the original experimental limitations and distinguishes
same-graph comparisons from comparisons against FP32.

### 6.2 Trained-model E05 validation and quantized candidate selection

Stage 7 completed E05 trained-model synthetic export and validation Run 001
using the approved Full Tiny Seed 42 checkpoint (best epoch 18). The eight
validation conditions used the same 23,276 examples and 235 labels at batch
sizes 1 and 32. PyTorch and ONNX FP32 produced identical top-1 predictions in
both conditions. INT8 B (linear plus character embedding quantization) has a
serialized size of 889,982 bytes, a 70.3724% reduction from ONNX FP32, and
validation macro-F1 of 88.5881% and 88.5733% at batch sizes 1 and 32,
respectively. Both INT8 variants exhibit batch sensitivity; additional CPU
speed gains over ONNX FP32 were small in this environment. Neither candidate
dominates the other under the predeclared Pareto criteria.

On 2026-12-19 the owner selected INT8 B for E06 on the validation
size-quality trade-off, retaining FP32 as reference and A as a documented
alternative. See the [validation protocol](onnx_e05_validation_protocol.md),
[results and selection rationale](onnx_e05_validation_results.md), and
[frozen ONNX artifact identities](../results/onnx_e05/selection/freeze_manifest.json).
The [E05 erratum](onnx_e05_errata.md) records the correct BS32 INT8 A macro
precision (89.1678%) without altering the historical report or its fingerprints.
No official/non-overlap inference was performed for E05 quantized model
selection. The subsequent separately authorized held-out extension used
only the frozen FP32 and B graphs; see [results](onnx_held_out_results.md). The
[E06 plan](onnx_e06_plan.md) specifies proposed operator compatibility,
preprocessing, CPU-WASM parity, batch sensitivity, browser timing and approval
gates. It does not establish trained-model browser compatibility or authorize
execution. The original held-out protocol and previously approved results remain
unchanged.

### 6.3 Trained-model E06 browser implementation and synthetic evaluation

The approved E06 synthetic-only implementation reused the frozen E05 FP32
and INT8 B files and ONNX Runtime Web 1.23.2. Both graphs executed in Chrome
and Microsoft Edge with WASM SIMD and one thread. In each browser, all 18
Python-JavaScript preprocessing checks and 15 input/mapping contract checks
passed. FP32 passed 20/20 same-graph CPU-WASM allclose checks; B passed 8/20,
although both achieved 87/87 top-1 agreement over the synthetic sample
evaluations. B retained batch-composition sensitivity; the fixed-width
singleton-to-mixed-batch maximum absolute logit difference was 0.188189.
The demonstration uses batch size 1 and browser-local inference; this does
not remove the observed CPU-WASM numerical difference. No browser validation
or official-test examples were used. The [synthetic report](onnx_e06_synthetic_results.md)
and [aggregate evidence](../results/onnx_e06/synthetic/run001/) preserve
browser-specific timing, parity and compatibility evidence. At the synthetic
review gate, real-data evaluation and the B deployment decision required
separate approval.

### 6.4 E06 validation-only CPU and browser evaluation

The owner separately approved [E06 validation execution](onnx_e06_validation_protocol.md).
Run 001 completed all 12 conditions on the same 23,276 validation IDs and
235 labels (CPU, Chrome and Edge, each with FP32 and INT8 B at BS1 and BS32).
Browser preprocessing was independently checked against Python. FP32 CPU-WASM
Top-1 and Top-5 set agreement were 100% in both batch conditions; INT8 B
Top-1 agreement was 23,260/23,276 at BS1 and 23,271/23,276 at BS32 in each
browser, with incomplete strict numerical parity. At BS1, browser B accuracy
was 88.5075% and macro-F1 was 88.5870%. The full measured results, paired
and per-language metrics, timings and fixed-width composition control are in
the [validation report](onnx_e06_validation_results.md) and
[aggregate evidence](../results/onnx_e06/validation/run001/). No official-test
inference or training was performed in this validation run. The later
separately approved [held-out extension](onnx_held_out_results.md) used
Node.js WASM, not native CPU or either browser.

### 6.5 Stage 7 deployment decision and limitations

The [Stage 7 closure report](onnx_stage7_closure.md) consolidates the audited
E05 and E06 validation experiments. The documented primary deployment is
INT8 B at batch size 1 using single-threaded ONNX Runtime Web 1.23.2 WASM
SIMD, proxy disabled and all graph optimizations, with frozen ONNX FP32 as
the selectable reference and alternative.
B reduces graph size by 70.37% (889,982 versus 3,003,895 bytes). Browser
macro-F1 is 88.5870% versus 88.6172% for FP32 at BS1, a 0.0302 pp decrease;
these descriptive differences do not establish statistical significance.
Although B achieves 99.9313% CPU-WASM Top-1 agreement, it fails strict
numerical parity and remains sensitive to batch composition: both browsers
change 75 Top-1 labels between BS1 and BS32. Processing one text per request
avoids co-batch mixing but does not eliminate runtime drift. FP32 remains
preferred when strict agreement is prioritized. INT8 A is documented from
E05 but was not tested in E06. The timing results are specific to the tested
machine, sequential non-interleaved passes and uncontrolled cache, thermal
and scheduling conditions; no cross-browser speed ranking or universal
latency guarantee is established. Firefox has not been validated.
The [closure integrity manifest](../results/onnx_e06/closure/integrity_manifest.json)
records the independently verified external audit identities and local
fingerprints. Stage 7 is complete and owner-approved for the authorized
validation scope. The archived closure report retains its original review-gate
wording. After closure, the owner separately authorized and completed the
[frozen ONNX held-out extension](onnx_held_out_results.md) with Node.js WASM,
batch size 1; the deployment decision remains unchanged. The final
[presentation interface](browser_presentation.md) is a UI-only follow-up
with INT8 B, FP32 and Compare models modes. It preserves the frozen
preprocessing and runtime. See the [practical audit](browser_practical_audit.md)
and the presentation guide for the launch procedure and approved examples.

## 7. Original contribution and limitations

The original contribution is the design and implementation of a compact character-level Transformer for this task, an explicitly tested attention mechanism, a controlled comparative protocol, and empirical analysis of model capacity, text length and quantized deployment. Diacritic robustness is an optional additional investigation; E07 has now been completed on validation and independently audited. No claim of global methodological novelty is made.

Observed dataset limitations include incomplete writing system metadata, uneven textual diversity, conflicting labels, cross-partition overlap, imperfect whitespace-based word counting and the absence of a directly aligned sample-level source URL mapping. Further anticipated limitations include Wikipedia domain bias, ambiguous short inputs, related language varieties, unknown characters, a fixed label set, character-sequence truncation, limited training resources and variability across Colab sessions. The EDA-driven group-aware partition and complementary evaluation are methodological contributions to the experimental design, not claims of a new benchmark or complete leakage removal. The results will not be interpreted as evidence of generalization to arbitrary real-world texts without an independent evaluation.

## 8. Computational environment and reproducibility

The local development environment has been validated: Windows 10 x64, AMD Ryzen 7 5700U, 8 GB installed RAM, integrated AMD Radeon graphics, Python 3.12.10 and PyTorch 2.9.1+cpu. The initial Colab validation used Linux x86_64, Python 3.13.18, PyTorch 2.14.1+cu130, an NVIDIA Tesla T4 with 14.56 GiB reported GPU memory and 12.67 GiB RAM. These are observed initial environments, not guaranteed final runtime requirements.

The reference EDA run used a Colab CPU runtime with Python 3.13.18, Unicode 15.1.0 and Scikit-learn 1.6.1. The [EDA export inventory](../results/eda/export_manifest.json) records the exact package versions, source checksum, and sizes and SHA-256 fingerprints of 62 artifacts (63 files including the inventory). The saved outputs and integrated artifacts have been audited. A fresh-runtime end-to-end rerun of the original EDA notebook was not part of the final audit; the preserved results and manifests remain the reference. The preserved manifests are authoritative even if a different library version generates a different candidate split.

PyCharm is the principal development environment. Colab was used for earlier GPU validation and Kaggle for the Stage 6.8 CUDA validation. The initial local dependency inventory is recorded in `requirements-local-lock.txt`. The [computational environment guide](computational_environment.md) distinguishes CPU/GPU and Windows/Linux setup. Actual dependency versions are preserved with each experiment; cloud packages were not changed indiscriminately.

Each final experiment will record its identifier, UTC execution timestamp, Git commit, dataset checksum and split identifiers, configuration, seed, Python and library versions, hardware/device, training history, evaluation metrics, timing settings and model artifact references. Raw CSV/JSON results will be preserved and figures generated from these results. Checkpoints will be saved to persistent storage during long training runs, with a documented resume procedure.

Automated tests cover preprocessing, model component contracts, tensor shapes and masking, numerical references, gradients, serialization and synthetic pipeline integration. The historical Windows CPU audit collected 1,030 cases, with 1,022 passed and 8 CUDA-dependent cases skipped. Those eight cases passed separately on a Colab Tesla T4. Historical production coverage was 97.81% for statements and 95.00% for branches, with 96.96% combined coverage. See [Software Quality](software_quality.md) for the scope of this historical evidence. The owner-approved [final reproducibility audit](software_quality.md#7-final-reproducibility-audit) at revision `07548ea` passed 1,744 local Python tests with 17 environment-related skips, 25 targeted ONNX tests and 27 JavaScript tests. The targeted suite overlaps the full suite; the counts must not be added. No new coverage measurement or real-data experiment was performed.

The architecture analysis uses the pinned implementation revision and the saved preprocessing mappings. Its [export manifest](../results/model_architecture/export_manifest.json) records 90 artifacts in a 91-file export, including 18 figures in PNG and PDF formats. The [provenance metadata](../results/model_architecture/metadata/provenance.json) records the source revision, configuration, seed and preprocessing hashes. Runtime and benchmark conditions are preserved with the results. Reproduction instructions are in [Computational Environment](computational_environment.md).

Implementation correctness and computational feasibility were investigated in Stage 5. Stages 6.8 and 6.8.1 validated training infrastructure and preliminary deployment feasibility. The subsequent approved training, held-out comparison, text-length and validation-only deployment experiments provide the measured evidence within their respective scopes. Generalization beyond the observed benchmark remains unestablished. Dataset and model distribution will respect applicable licenses.

## 9. Development milestones and completion criteria

Stages 6.9–6.15 have completed pilot and full Transformer experiments,
seed-stability analysis, held-out protocol definition, FastText candidate
training and validation-based selection, and the approved held-out evaluation
and controlled CPU efficiency comparison, followed by extended comparative
and error analysis from stored predictions. The approved experimental protocol
remains unchanged. See [Held-Out Evaluation Results](held_out_results.md)
and [Comparative and Error Analysis](comparative_error_analysis.md). Stage
6.16 completed the approved [E04 validation experiment](text_length_results.md).
Stage 7 has completed E05 validation-only quantization evaluation, candidate
selection, E06 browser implementation, synthetic checks, validation execution
and the [deployment conclusions](onnx_stage7_closure.md). Stage 7 and the
[final reproducibility audit](software_quality.md#7-final-reproducibility-audit)
are complete and owner-approved. A separately authorized
[frozen ONNX held-out extension](onnx_held_out_protocol.md) has completed
using Node.js WASM at BS1 without changing model selection; see the
[audited results](onnx_held_out_results.md).

1. Initial environment validation, research plan, dependency configuration and Git setup — completed and published.
2. Dataset acquisition, integrity checks, exploratory analysis and fixed split preparation - executed, documented and artifacts validated.
3. Character tokenizer and Transformer implementation, with unit tests and pilot training - completed. See [Data Preprocessing](data_preprocessing.md) and [Notebook 03](../notebooks/03_model_architecture.ipynb).
4. Full-scope training, validation-based Transformer selection and held-out evaluation - completed.
5. FastText baseline training and selection, held-out evaluation, controlled CPU efficiency comparison and extended comparative/error analysis (E03, Stage 6.15) - completed.
6. Text-length sensitivity experiments (E04, Stage 6.16) - validation run completed and aggregate results audited; [results](text_length_results.md).
7. ONNX export and validation-based quantization (E05) and browser deployment
   evaluation (E06) - completed and audited within the authorized validation
   scope. INT8 B at BS1 is the documented deployment default, with FP32 as
   the alternative. The [closure report](onnx_stage7_closure.md) documents
   numerical drift, batch sensitivity, timing caveats and browser coverage;
   the closure is owner-approved. The practical browser demonstration and
   [presentation interface](browser_presentation.md) are complete. The owner subsequently authorized the
   [frozen ONNX held-out extension](onnx_held_out_protocol.md); the run is
   complete and [independently audited](onnx_held_out_results.md) using
   Node.js WASM at BS1. The 117,500 Official predictions provide the
   114,353 Non-overlap view without repeated inference. Neither candidate
   selection nor deployment policy has changed.
8. Additional architecture and robustness analyses - optional. E07 diacritic
   robustness is owner-authorized; the [protocol](diacritic_robustness_protocol.md)
   and [validation cohort audit](diacritic_robustness_cohort_audit.md) are complete.
   The private [Kaggle CPU run](diacritic_robustness_kaggle.md) is complete;
   the [paired results and independent audit](diacritic_robustness_results.md)
   are integrated. The supplementary [E07 error analysis](diacritic_robustness_error_analysis.md)
   reports directed confusion transitions and the original-length <=512
   subset. E07 uses only validation and does not alter earlier model
   selection or held-out results.
   Other additional analyses remain outside the approved scope.
9. Final reproducibility audit - completed and owner-approved; see
   [Software Quality](software_quality.md#7-final-reproducibility-audit).
   The final scientific report and scientific presentation remain to be prepared.

The assigned scope is complete when the core Transformer is implemented and evaluated, all three proposed extensions have been carried out and documented, the source and notebooks are publicly accessible, and measured results and step-by-step reproduction instructions are available. The final scientific report follows the seven sections specified by the course, within 5,000 words excluding source code, figures and tables; the oral PPT presentation is planned for 15 minutes. Uncompleted or infeasible experiments must be disclosed rather than presented as completed. Git commits reflect actual development milestones and experimental results. Final publication includes the approved presentation sources and documentation; private experimental assets remain external.

## 10. Preliminary references

[1] Thoma, M. (2018). *WiLI-2018 — Wikipedia Language Identification database*. Zenodo. https://doi.org/10.5281/zenodo.841984

[2] Thoma, M. (2018). *The WiLI benchmark dataset for written language identification*. https://arxiv.org/abs/1801.07779

[3] Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS. https://arxiv.org/abs/1706.03762

[4] Joulin, A., Grave, E., Bojanowski, P., & Mikolov, T. (2017). *Bag of Tricks for Efficient Text Classification*. EACL. https://aclanthology.org/E17-2068/

[5] fastText. *List of options*. https://fasttext.cc/docs/en/options.html

[6] ONNX Runtime. *Quantize ONNX models*. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

[7] ONNX Runtime. *Web documentation*. https://onnxruntime.ai/docs/tutorials/web/

[8] Bishop, C. M., & Bishop, H. (2024). *Deep Learning: Foundations and Concepts*. Springer. https://www.bishopbook.com/

[9] Sharma, A. (2020). *Language Identification using Transformers*. Tutorial recommended in the assigned topic. https://medium.com/swlh/language-identification-using-transformers-8511743604b7 — listed as a starting reference; full content and any code reuse must be reviewed before attribution or adaptation.

The course project specification (*30 Practical Deep Learning Projects*, Costin Bădică, 12 November 2026, Sections 1 and 5.6) and course lecture notes guide the project scope. The literature review will be expanded before final report preparation, particularly for short-text language identification and efficient deployment.
