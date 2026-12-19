"""Trained Transformer ONNX export, quantization and model-independent evaluation."""
from __future__ import annotations

import collections
import time
import warnings
from pathlib import Path

import numpy as np

from language_identification.data.collation import collate_token_sequences
from language_identification.evaluation.inputs import prepare_input
from language_identification.evaluation.metrics import compute_classification_metrics

ATOL, RTOL = 2e-5, 1e-4
MAX_LENGTH = 512
CLASSES = 235
VARIANTS = {"linear": False, "linear_embedding": True}


def validate_inputs(ids: np.ndarray, mask: np.ndarray, vocab_size: int) -> None:
    """Enforce the traced graph's public input contract outside ONNX."""
    if not isinstance(ids, np.ndarray) or not isinstance(mask, np.ndarray):
        raise ValueError("Inputs must be NumPy arrays.")
    if ids.ndim != 2 or mask.shape != ids.shape or ids.dtype != np.int64 or mask.dtype != np.bool_:
        raise ValueError("Expected matching rank-two int64 IDs and Boolean mask.")
    if ids.shape[0] < 1 or not 1 <= ids.shape[1] <= MAX_LENGTH:
        raise ValueError("Invalid batch or sequence length.")
    if np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError("Token outside the frozen vocabulary.")
    if not np.array_equal(mask, ids != 0) or not np.all(mask.any(axis=1)):
        raise ValueError("PAD mask mismatch or empty sequence.")


def encode_batch(texts, vocabulary) -> tuple[np.ndarray, np.ndarray]:
    """Reuse the frozen Unicode preprocessing and right-padding policy."""
    sequences = [[vocabulary.get_id(c) for c in prepare_input(text).prefix] for text in texts]
    batch = collate_token_sequences(sequences, vocab_size=len(vocabulary), max_length=MAX_LENGTH)
    return np.asarray(batch.input_ids, dtype=np.int64), np.asarray(batch.attention_mask, dtype=np.bool_)


def export_fp32(model, target: Path) -> list[dict]:
    """Use the verified legacy exporter and retain all tracing warnings."""
    import torch
    import onnx

    if target.exists():
        raise FileExistsError(target)
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Export requires a CPU FP32 model.")
    ids = torch.tensor([[2, 3, 0], [4, 5, 6]], dtype=torch.long)
    mask = ids != 0
    with warnings.catch_warnings(record=True) as caught, torch.no_grad():
        warnings.simplefilter("always")
        torch.onnx.export(model.eval(), (ids, mask), str(target), dynamo=False,
                          opset_version=18, external_data=False,
                          input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "length"},
                                        "attention_mask": {0: "batch", 1: "length"},
                                        "logits": {0: "batch"}})
    onnx.checker.check_model(str(target), full_check=True)
    return [{"category": w.category.__name__, "message": str(w.message),
             "file": Path(w.filename).name, "line": w.lineno} for w in caught]


def make_session(path: Path):
    """Use a single-threaded CPU session, with the same settings for each graph."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if ([(i.name, i.type) for i in inputs] != [("input_ids", "tensor(int64)"), ("attention_mask", "tensor(bool)")]
            or len(outputs) != 1 or outputs[0].name != "logits" or outputs[0].type != "tensor(float)"
            or any(len(i.shape) != 2 or not all(isinstance(d, str) for d in i.shape) for i in inputs)
            or len(outputs[0].shape) != 2 or not isinstance(outputs[0].shape[0], str)
            or outputs[0].shape[1] != CLASSES):
        raise ValueError("Unexpected ONNX input/output contract.")
    return session


def checked_logits(logits: np.ndarray, batch: int) -> np.ndarray:
    if logits.shape != (batch, CLASSES) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("Expected finite FP32 logits of shape [B, 235].")
    return logits


def onnx_predict(session, ids, mask, vocab_size: int) -> np.ndarray:
    validate_inputs(ids, mask, vocab_size)
    return checked_logits(session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0], len(ids))


def torch_predict(model, ids, mask, vocab_size: int) -> np.ndarray:
    import torch
    validate_inputs(ids, mask, vocab_size)
    with torch.inference_mode():
        logits = model(torch.from_numpy(ids), torch.from_numpy(mask)).detach().cpu().numpy()
    return checked_logits(logits, len(ids))


def graph_inventory(path: Path) -> dict:
    """Describe serialized operators and initializer types without inferring runtime fusion."""
    import onnx
    graph = onnx.load(str(path)).graph
    tensors = {t.name: {"dtype": onnx.TensorProto.DataType.Name(t.data_type), "shape": list(t.dims),
                        "protobuf_bytes": t.ByteSize()} for t in graph.initializer}
    nodes = [{"name": n.name, "op": n.op_type, "domain": n.domain, "inputs": list(n.input),
              "outputs": list(n.output)} for n in graph.node]
    return {"operator_counts": dict(sorted(collections.Counter(n["op"] for n in nodes).items())),
            "initializer_type_counts": dict(sorted(collections.Counter(t["dtype"] for t in tensors.values()).items())),
            "initializers": tensors, "nodes": nodes}


def quantize_variant(source: Path, target: Path, variant: str) -> dict:
    """Quantize constant-weight linear layers, optionally the character embedding.

    The settings match the preliminary experiments. Dynamic attention products
    and index/shape gathers are not candidates.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if variant not in VARIANTS or target.exists():
        raise ValueError("Unknown variant or existing destination.")
    original = graph_inventory(source)
    initializers = original["initializers"]
    linear = [n for n in original["nodes"] if n["op"] in ("MatMul", "Gemm")
              and len(n["inputs"]) >= 2 and n["inputs"][1] in initializers
              and initializers[n["inputs"][1]]["dtype"] == "FLOAT"]
    embedding = [n for n in original["nodes"] if n["op"] == "Gather" and n["inputs"][0] in initializers
                 and initializers[n["inputs"][0]]["dtype"] == "FLOAT"
                 and "character" in n["inputs"][0].lower()]
    if not linear or len(embedding) != 1:
        raise ValueError("Could not uniquely identify eligible linear and embedding operations.")
    selected = [n["name"] + ("_MatMul" if n["op"] == "Gemm" else "") for n in linear]
    if VARIANTS[variant]:
        selected.append(embedding[0]["name"])
    args = {"op_types_to_quantize": ["MatMul"] + (["Gather"] if VARIANTS[variant] else []),
            "nodes_to_quantize": selected, "per_channel": False, "reduce_range": False,
            "extra_options": {"MatMulConstBOnly": True, "WeightSymmetric": True},
            "use_external_data_format": False}
    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8, **args)
    onnx.checker.check_model(str(target), full_check=True)
    actual = graph_inventory(target)
    integer_nodes = [n for n in actual["nodes"] if n["op"] == "MatMulInteger"]
    quantized_gathers = [n for n in actual["nodes"] if n["op"] == "Gather" and n["inputs"][0] in actual["initializers"]
                         and actual["initializers"][n["inputs"][0]]["dtype"] in ("INT8", "UINT8")]
    if len(integer_nodes) != len(linear) or len(quantized_gathers) != int(VARIANTS[variant]):
        raise ValueError("Quantized operator coverage differs from the declared variant.")
    return {"variant": variant, "weight_type": "QInt8", "settings": args, "original_linear_nodes": linear,
            "original_embedding_node": embedding[0], "actual_integer_matmuls": integer_nodes,
            "actual_quantized_gathers": quantized_gathers, "graph": actual}


def difference(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Measure numeric drift and deterministic top-k agreement."""
    if reference.shape != candidate.shape or reference.ndim != 2 or not reference.size:
        raise ValueError("Expected matching, nonempty logit arrays.")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("Nonfinite logits.")
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    a = np.argsort(-reference, axis=1, kind="stable")[:, :5]
    b = np.argsort(-candidate, axis=1, kind="stable")[:, :5]
    return {"samples": len(reference), "max_abs": float(np.max(np.abs(delta))),
            "mean_abs": float(np.mean(np.abs(delta))), "rmse": float(np.sqrt(np.mean(delta ** 2))),
            "allclose": bool(np.allclose(candidate, reference, atol=ATOL, rtol=RTOL)),
            "top1_agreement_count": int(np.count_nonzero(a[:, 0] == b[:, 0])),
            "top5_set_agreement_count": int(np.count_nonzero(np.all(np.sort(a, axis=1) == np.sort(b, axis=1), axis=1)))}


def synthetic_cases(vocabulary) -> tuple[dict, list]:
    """Deterministic token and Unicode cases plus paired structural comparisons."""
    rng = np.random.default_rng(42)
    cases = {}
    for batch, length in ((1, 1), (2, 2), (3, 7), (4, 16), (8, 32), (2, 63), (4, 128),
                          (3, 255), (2, 511), (1, 512), (32, 24), (4, 512)):
        ids = rng.integers(1, len(vocabulary), (batch, length), dtype=np.int64)
        ids[0, 0] = 1
        if length > 1:
            ids[0, -1] = len(vocabulary) - 1
        for row in range(1, batch):
            ids[row, max(1, length // (row % 3 + 1)):] = 0
        cases[f"grid_{batch}_{length}"] = (ids, ids != 0)
    ids = np.array([[2, 0, 3, 0, 1], [1, 2, 0, 4, 0]], dtype=np.int64)
    cases["noncontiguous_mask"] = (ids, ids != 0)
    cases["unicode"] = encode_batch(["  Cafe\u0301\tna\u00efve  ", "\u041f\u0440\u0438\u0432\u0435\u0442",
                                     "\u0627\u0644\u0639\u0631\u0628\u064a\u0629", "\u4e2d\u6587",
                                     "\U0001f600\U00020000", "\u0915\u093f", "a" * 511 + "\U0001f600" + "b"], vocabulary)
    target = np.array([1, 2, 3, len(vocabulary) - 1, 5, 6, 7], dtype=np.int64)
    for length in (7, 16, 512):
        ids = np.zeros((1, length), dtype=np.int64)
        ids[0, :7] = target
        cases[f"pad_{length}"] = (ids, ids != 0)
    mixed = rng.integers(1, len(vocabulary), (3, 16), dtype=np.int64)
    mixed[0] = cases["pad_16"][0][0]
    cases["mixed"] = (mixed, mixed != 0)
    permuted = mixed[[2, 0, 1]]
    cases["permuted"] = (permuted, permuted != 0)
    duplicate = np.repeat(mixed[:1], 3, axis=0)
    cases["duplicate"] = (duplicate, duplicate != 0)
    relations = [("pad_7", [0], "pad_16", [0]), ("pad_7", [0], "pad_512", [0]),
                 ("pad_16", [0], "mixed", [0]), ("mixed", [0, 1, 2], "permuted", [1, 2, 0]),
                 ("duplicate", [0], "duplicate", [1]), ("duplicate", [0], "duplicate", [2]),
                 ("pad_16", [0], "duplicate", [0])]
    return cases, relations


def evaluate_records(records, vocabulary, predictors: dict, *, batch_size: int = 32) -> dict:
    """Score paired records using identical tensors and the fixed label mapping.

    This function does not fetch or open source data. The caller must enforce
    approved split identity before invoking it.
    """
    if type(batch_size) is not int or batch_size < 1 or not records or not predictors:
        raise ValueError("Nonempty records, predictors and positive batch size required.")
    if len({r.sample_id for r in records}) != len(records):
        raise ValueError("Duplicate sample IDs.")
    truth = [r.true_label_id for r in records]
    predictions = {name: [] for name in predictors}
    for offset in range(0, len(records), batch_size):
        ids, mask = encode_batch([r.text for r in records[offset:offset + batch_size]], vocabulary)
        for name, predict in predictors.items():
            logits = checked_logits(predict(ids, mask), len(ids))
            predictions[name].extend(logits.argmax(axis=1).tolist())
    return {"samples": len(records), "batch_size": batch_size, "predictions": predictions,
            "metrics": {name: compute_classification_metrics(truth, values, CLASSES).to_dict()
                        for name, values in predictions.items()}}


def benchmark_batches(batches, predictors: dict, *, warmups: int = 2, repeats: int = 5) -> dict:
    """Model-only latency for preencoded tensors, with rotated model order."""
    if not batches or not predictors or warmups < 1 or repeats < 1:
        raise ValueError("Invalid benchmark configuration.")
    names = list(predictors)
    times = {name: [] for name in names}
    for _ in range(warmups):
        for predict in predictors.values():
            for ids, mask in batches:
                predict(ids, mask)
    for index in range(repeats):
        for name in names[index % len(names):] + names[:index % len(names)]:
            for ids, mask in batches:
                start = time.perf_counter_ns()
                predictors[name](ids, mask)
                times[name].append((time.perf_counter_ns() - start) / 1e6)
    samples = repeats * sum(len(ids) for ids, _ in batches)
    return {"warmup_passes": warmups, "timed_passes": repeats, "samples_per_model": samples,
            "boundary": "preencoded arrays through checked inference; excludes preprocessing, loading and I/O",
            "models": {name: {"median_batch_ms": float(np.median(values)),
                              "p95_batch_ms": float(np.quantile(values, .95)),
                              "examples_per_second": samples / (sum(values) / 1000),
                              "batch_ms": values} for name, values in times.items()}}
