# Stage 7 — E05 ONNX export and dynamic quantization

## Status and scope

The trained-model synthetic preparation is complete (Run 001). The subsequently approved validation-only
evaluation and independent audit are documented in the [validation results](onnx_e05_validation_results.md).
On 2026-12-19 the owner selected INT8 B for future E06; ONNX FP32 remains the reference and INT8 A is the
documented alternative. The [selection freeze](../results/onnx_e05/selection/freeze_manifest.json) records the
exact graph identities and decision. The [E06 plan](onnx_e06_plan.md) is prepared, not executed. No model was
retrained, no official-test source was accessed, and the historical synthetic preparation itself did not read
validation or official-test text.

The [research plan](research_plan.md) defines E05 as PyTorch-to-ONNX parity, dynamic INT8 quantization and
classification quality, serialized size and CPU latency analysis. The
[freeze manifest](../results/fasttext/metadata/held_out_freeze_manifest.json) remains authoritative.
The approved reference is Full Tiny Seed 42 Run 001, best epoch 18, generation
`dbdff1b3626c482c9f56a7a7afea487f`. The external checkpoint is 8,619,504 bytes
(SHA-256 `13b42bf99ccab73b3611b0f4fce7d3ac6361fa6025de236753f3a42170bc4f84`).
The original archive, generation manifest, selected checkpoint, model configuration and learned mappings
were verified before restricted CPU loading. The checkpoint contains training state and is not the appropriate
denominator for ONNX compression. All size reductions below use the ONNX FP32 file.

## Preliminary evidence and environment

The Stage 6.8.1.4 closure archive was independently rehashed and matched the research plan
(`8d8ae665499fb7a3d0dc9f6d52dfd19781991b441edf199ad8d70ba16c175ef3`).
The preliminary untrained Full Small experiment passed 54/54 CPU FP32 cases and documented two dynamic INT8
variants, batch-composition sensitivity, and failure of strict same-graph CPU-WASM quantized parity.
The present trained-model experiment uses the same legacy exporter and quantization settings. Browser
compatibility of the trained graphs has not been evaluated.

The previously provisioned isolated Windows CPU interpreter was reused without installing or upgrading
packages. Recorded versions are CPython 3.12.10, PyTorch 2.9.1+cpu, NumPy 2.5.5, ONNX 1.17.0 and
ONNX Runtime 1.23.2. The project environment lacks ONNX and ONNX Runtime. Use the existing isolated environment
or an equivalent isolated environment with those recorded versions. No project dependency file was changed.
All model sessions use CPUExecutionProvider, one intra-op thread, one inter-op thread, sequential execution
and ORT_ENABLE_ALL graph optimization. PyTorch uses CPU FP32, evaluation mode and one intra/inter-op thread.

## Export and input contract

Export the actual selected model without modifying its weights, architecture, normalization or label mapping.
Use legacy PyTorch ONNX export (`dynamo=False`), opset 18 and a single serialized file. Inputs are
`input_ids` (int64) and `attention_mask` (Boolean), with matching dynamic rank-two shapes [B, T],
1 <= T <= 512, B >= 1, ID range 0–10,362, mask equal to IDs != 0 and at least one valid token per row.
The output is finite FP32 logits [B, 235]. Apply the frozen NFC and whitespace normalization, the
512-Unicode-code-point prefix, frozen vocabulary and right padding. The synthetic interface also tests
noncontiguous valid masks. Empty normalized inputs are rejected.

The legacy tracer emitted 55 TracerWarnings and two DeprecationWarnings. Data-dependent Python validation
branches may be specialized during tracing, so the public runtime wrapper explicitly validates the inputs.
Dynamic shapes and numerical behavior are verified empirically. The complete warning record is retained.
The ONNX checker with full checking and actual CPU session creation passed for all three graphs.

## Quantization candidates

| Candidate | Eligible operators | Method |
|---|---|---|
| FP32 | None | Unquantized reference |
| A (`linear`) | Constant-weight linear MatMul, including Gemm converted to MatMul | Dynamic, QInt8 weights, QUInt8 activations |
| B (`linear_embedding`) | Same linear operations plus character embedding Gather | Same dynamic method, with quantized embedding |

Both quantized candidates use per-tensor quantization, `per_channel=False`, `reduce_range=False`,
`MatMulConstBOnly=True`, `WeightSymmetric=True`. They preserve the preliminary design.
The serialized graphs, rather than only the requested options, are inspected for actual MatMulInteger,
DynamicQuantizeLinear, Gather and initializer types. Both variants contain seven MatMulInteger nodes
(Q/K/V/output projections, two feed-forward projections and the classifier). Each has five
DynamicQuantizeLinear nodes. Variant A retains FP32 embedding and variant B has one Gather using a UINT8
initializer followed by DequantizeLinear. Two dynamic attention MatMul nodes, LayerNormalization, Softmax,
GELU-related arithmetic and other floating-point components remain. Neither graph is entirely INT8.
ORT emitted a recommendation to preprocess the graph before quantization. No separate preprocessing
graph was introduced, preserving the preliminary method. The checks describe serialized operators, not
kernel-level execution or browser compatibility.

## Synthetic results

The deterministic suite contains 20 batches and 87 sample evaluations (including repeated structural
inputs). It covers batch sizes 1–32, lengths 1–512, UNK and maximum valid ID, multi-script Unicode, NFC,
whitespace normalization, supplementary characters, truncation, varying right padding and noncontiguous
masks. The input tensors and model logits are retained in the external audit.

FP32 logits are compared against PyTorch with atol=2e-5 and rtol=1e-4. Quantized logits are compared against
ONNX FP32, with the same tolerance reported descriptively, not imposed as an INT8 acceptance threshold.
Top-1 uses the first maximum (lowest class ID on exact ties), and top-5 set agreement uses stable
descending ordering. No accuracy or macro-F1 is inferred from synthetic inputs.

| Graph | Bytes | Reduction vs FP32 | Max absolute logit difference | Cases within tolerance | Top-1 agreement | Top-5 set agreement |
|---|---:|---:|---:|---:|---:|---:|
| FP32 vs PyTorch | 3,003,895 | 0.00% | 7.6294e-6 | 20/20 | 87/87 | 87/87 |
| A vs FP32 | 2,879,145 | 4.15% | 0.482459 | 0/20 | 86/87 | 80/87 |
| B vs FP32 | 889,982 | 70.37% | 0.516331 | 0/20 | 86/87 | 75/87 |

The seven structural relations cover additional padding, a target alone versus with different neighbors,
permutation and duplicate samples. PyTorch and ONNX FP32 passed 7/7 relations. Both quantized graphs
passed 6/7. In the mixed-batch comparison the maximum absolute difference was 0.212583 (A) and 0.191955 (B),
with the target's top-1 label unchanged in that specific comparison. Every model produced bitwise identical
repeated outputs on the two repeated cases. A plausible explanation for composition sensitivity is the dynamic
activation quantization scale, which may depend on the batch's values. That mechanism was not isolated here.
Synthetic timing smoke measurements are preserved in the report. Different sequence lengths and a small
number of repeats prevent general performance conclusions from these measurements.

## Historical real-data evaluation proposal and remaining scope

Steps 1–3 below were completed in validation Run 001, and step 4 was reviewed
and approved on 2026-12-19 (see the unchanged
[predeclared validation protocol](onnx_e05_validation_protocol.md), the
[independent results](onnx_e05_validation_results.md) and the selection freeze).
Step 5 remains pending separate authorization. No E06 execution is authorized.

1. Reuse the exact exported graphs from the synthetic audit and verify its manifest and all source fingerprints.
   Verify the original `x_train.txt` and `y_train.txt` against the frozen hashes. Reconstruct only the
   approved 23,276-example validation split in fixed manifest order. No new partition or learned preprocessing.
2. Compare PyTorch FP32, ONNX FP32, A and B on identical tensors, initially with batch size 32. Repeat all
   validation records with batch size one to quantify composition-related changes. Record the fixed 235-label
   accuracy, macro-F1, macro precision/recall, per-language metrics, confusion counts, top-1 agreement and
   paired correctness counts. Report absolute differences in percentage points relative to ONNX FP32 and
   batch-one versus batch-32 agreement. Use zero division = 0. No test-based selection or tuning.
3. Use the first 1,000 sorted validation IDs for CPU timing, consistent with the earlier controlled comparison.
   Measure preencoded, checked inference with batch sizes 1 and 32, two warmup passes and five timed passes,
   rotating model order across repeats. Report median and p95 batch latency, throughput and raw timings.
   Encoding, loading and I/O are excluded from this model-only benchmark. It is not directly comparable to
   the earlier end-to-end E03 timings. Record the actual runtime and machine identity.
4. Report ONNX file sizes against the FP32 graph, with vocabulary and label mapping sizes separately where
   deployment footprint is considered. Review classification degradation and batch sensitivity before a
   decision on the quantized candidate. No numerical INT8 acceptance margin is prescribed by the research
   plan. Any selection criterion and selected deployment policy must be approved before official-test execution.
5. After validation review and separate authorization, evaluate the frozen FP32 and approved quantized
   candidate(s) on the same official and non-overlap scopes defined in Stage 6.11. The official-test extension
   of the research plan remains pending. The current CLI deliberately has no official-test option.
   No E06 work is undertaken here.

The validation entry point completed the first three steps locally. Individual predictions remain outside Git.
The verified original training members were available from the WiLI-2018 archive in `Desktop/Stage-6.14-Inputs`;
the script does not download the dataset or authorize test access. Use the existing audit rather than rerunning
inference solely to review the selection.

## Reproduction

From the repository root in PowerShell, use the existing isolated interpreter:

```powershell
$python = Join-Path $env:TEMP 'Language-Identification-ONNX-Feasibility-4c17cc38\venv\Scripts\python.exe'
& $python -B scripts/prepare_onnx_e05.py `
  --transformer-archive 'D:\Kaggle\Stage-6.10-Full-Tiny-Seed42-Run001.zip' `
  --output-dir "$env:TEMP\Stage-7-E05-Synthetic-new"
```

The following is a historical validation reproduction command, not authorization to repeat inference.
Run 001 is complete. Use the independent audit of existing results for review; a new execution would require
separate approval, verified development inputs and a fresh external output path.

```powershell
& $python -B scripts/evaluate_onnx_e05_validation.py `
  --authorize-validation `
  --data-root '<verified-training-source-directory>' `
  --transformer-archive 'D:\Kaggle\Stage-6.10-Full-Tiny-Seed42-Run001.zip' `
  --synthetic-run "$env:TEMP\Stage-7-E05-Synthetic-f6e010c6" `
  --expected-manifest-sha256 77898599bff8276b71078ad44885b8fd7c2ace6c5005efbcaf6080d657c564b6 `
  --output-dir "$env:TEMP\Stage-7-E05-Validation-New"
```

The [compact audit](../results/onnx_e05/preparation/run001/) contains the synthetic report, graph inventories,
warnings, provenance and integrity manifests. The full audit archive and its SHA-256 sidecar are external
(`%TEMP%\Stage-7-E05-Synthetic-f6e010c6-Audit.zip`, SHA-256
`922d9b4157c67b562ea008da3e46f8bcafa7f3f2b69a02bf26f4ea39a9e2671e`).
It includes the three ONNX model binaries and synthetic inputs/logits. The source manifest lists ten
original external files. The compact inventory lists only locally retained evidence.
The archive and its checksum are still available in `%TEMP%` and should be retained in durable private
storage (for example `D:\Kaggle`) before E06. The separate validation audit archive and its sidecar are
already verified in `D:\Kaggle`.
Project tests passed 45 with one ONNX-dependent skip. The isolated ONNX runtime passed all 14 E05 tests,
using pytest imported from the project environment without installing software. Test cases do not use
the raw dataset or train a model. The real-validation preflight verified the original export manifest
without opening any dataset during synthetic preparation. The later validation experiment and selection
are independently documented; do not treat these historical synthetic tests as browser validation.
