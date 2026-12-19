"""Export and audit the frozen Full Tiny model on synthetic inputs only."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from language_identification.evaluation.held_out import (
    FREEZE_PATH, load_freeze, load_transformer, sha256_file, verify_archive, verify_transformer_archive,
)
from language_identification.evaluation.onnx_e05 import (
    ATOL, RTOL, VARIANTS, benchmark_batches, difference, export_fp32, graph_inventory,
    make_session, onnx_predict, quantize_variant, synthetic_cases, torch_predict,
)
from language_identification.models.config import TransformerConfig
from language_identification.preprocessing.vocabulary import CharacterVocabulary

CONFIG = "results/training/experiments/full/transformer_full_tiny_seed42_run001/model_config.json"
VOCABULARY = "results/preprocessing/full/vocabulary.json"
LABELS = "results/preprocessing/full/label_encoder.json"


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprint(path):
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def frozen_model(archive, temporary):
    freeze = load_freeze(ROOT)
    reference = freeze["transformer"]["approved_reference"]
    if reference["experiment_id"] != "transformer_full_tiny_seed42_run001" or reference["best_epoch"] != 18:
        raise ValueError("Unexpected frozen reference.")
    verify_transformer_archive(archive, freeze)
    checkpoint = temporary / "approved.pt"
    verify_archive(archive, reference["artifact"], checkpoint)
    config = TransformerConfig.load(ROOT / CONFIG)
    model = load_transformer(checkpoint, freeze, config)
    vocabulary = CharacterVocabulary.load(ROOT / VOCABULARY)
    if len(vocabulary) != config.vocab_size or config.num_classes != 235 or config.max_length != 512:
        raise ValueError("Frozen mapping/configuration mismatch.")
    return model, vocabulary, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() or out == ROOT or ROOT in out.parents:
        parser.error("Choose a fresh output directory outside the repository.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="e05-checkpoint-") as work:
        model, vocabulary, reference = frozen_model(args.transformer_archive, Path(work))
    out.mkdir(parents=True)
    try:
        fp32 = out / "transformer_fp32.onnx"
        exporter_warnings = export_fp32(model, fp32)
        write_json(out / "export_warnings.json", exporter_warnings)
        write_json(out / "fp32_graph.json", graph_inventory(fp32))
        predictors = {"pytorch": lambda ids, mask: torch_predict(model, ids, mask, len(vocabulary))}
        fp_session = make_session(fp32)
        predictors["fp32"] = lambda ids, mask: onnx_predict(fp_session, ids, mask, len(vocabulary))
        cases, relations = synthetic_cases(vocabulary)
        outputs = {name: {case: predict(*inputs) for case, inputs in cases.items()}
                   for name, predict in predictors.items()}
        parity = {case: difference(outputs["pytorch"][case], outputs["fp32"][case]) for case in cases}
        if not all(row["allclose"] and row["top1_agreement_count"] == row["samples"] for row in parity.values()):
            write_json(out / "failed_fp32_parity.json", parity)
            raise RuntimeError("FP32 synthetic parity gate failed; no quantization executed.")
        for variant in VARIANTS:
            path = out / f"transformer_{variant}.onnx"
            quantization = quantize_variant(fp32, path, variant)
            write_json(out / f"{variant}_graph.json", quantization)
            session = make_session(path)
            predictors[variant] = lambda ids, mask, session=session: onnx_predict(session, ids, mask, len(vocabulary))
            outputs[variant] = {case: predictors[variant](*inputs) for case, inputs in cases.items()}
        metrics = {name: {case: difference(outputs["pytorch" if name == "fp32" else "fp32"][case], values)
                          for case, values in by_case.items()} for name, by_case in outputs.items() if name != "pytorch"}
        structural = {}
        repeated = {}
        for name, by_case in outputs.items():
            structural[name] = [{"reference": a, "candidate": b, "reference_indices": ia, "candidate_indices": ib,
                                 **difference(by_case[a][ia], by_case[b][ib])} for a, ia, b, ib in relations]
            repeated[name] = {case: bool(np.array_equal(by_case[case], predictors[name](*cases[case])))
                              for case in ("pad_16", "mixed")}
        if not all(r["allclose"] and r["top1_agreement_count"] == r["samples"]
                   for model_name in ("pytorch", "fp32") for r in structural[model_name]):
            write_json(out / "failed_fp32_structure.json", structural)
            raise RuntimeError("FP32 structural gate failed.")
        if not all(all(rows.values()) for rows in repeated.values()):
            raise RuntimeError("Repeated synthetic predictions are not bitwise identical.")
        np.savez_compressed(out / "synthetic_inputs.npz",
                            **{f"{name}_{key}": values[i] for name, values in cases.items()
                               for i, key in enumerate(("ids", "mask"))})
        np.savez_compressed(out / "synthetic_logits.npz",
                            **{f"{name}_{key}": v for name, rows in outputs.items() for key, v in rows.items()})
        timing = {str(size): benchmark_batches([cases[case]], predictors, warmups=2, repeats=5)
                  for size, case in ((1, "pad_512"), (32, "grid_32_24"))}
        sizes = {p.stem: fingerprint(p) for p in sorted(out.glob("*.onnx"))}
        for name, item in sizes.items():
            item["reduction_from_fp32_percent"] = 100 * (1 - item["size_bytes"] / sizes["transformer_fp32"]["size_bytes"])
        report = {"scope": "synthetic only", "reference": reference, "environment": {
            "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "torch": torch.__version__, "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
            "provider": "CPUExecutionProvider", "intra_threads": 1, "inter_threads": 1,
            "graph_optimization": "ORT_ENABLE_ALL"},
            "opset": 18, "exporter": "legacy", "atol": ATOL, "rtol": RTOL,
            "cases": {name: {"batch": len(ids), "length": ids.shape[1], "valid_counts": mask.sum(axis=1).tolist()}
                      for name, (ids, mask) in cases.items()},
            "numeric_comparisons": metrics, "structural_comparisons": structural, "bitwise_repeats": repeated,
            "models": sizes, "synthetic_timing_smoke": timing, "official_source_accessed": False,
            "validation_source_accessed": False, "training_executed": False, "real_data_evaluation_executed": False}
        write_json(out / "synthetic_report.json", report)
        write_json(out / "integrity_manifest.json", {"schema_version": 1,
            "source_fingerprints": {name: fingerprint(ROOT / name) for name in
                                    (FREEZE_PATH, CONFIG, VOCABULARY, LABELS,
                                     "scripts/prepare_onnx_e05.py",
                                     "src/language_identification/evaluation/onnx_e05.py")},
            "artifacts": [{"path": p.name, **fingerprint(p)} for p in sorted(out.iterdir()) if p.is_file()]})
        print(f"E05 synthetic checks completed: {out}")
    except Exception as error:
        write_json(out / "failure.json", {"type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
