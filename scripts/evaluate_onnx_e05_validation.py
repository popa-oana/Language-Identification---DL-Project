"""Prepared validation-only E05 evaluation; requires explicit execution approval."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import shutil
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path

from prepare_onnx_e05 import ROOT, LABELS, fingerprint, frozen_model, write_json

import numpy as np
import torch
import onnx
import onnxruntime as ort

from language_identification.evaluation.held_out import development_records, load_freeze, sha256_file, verify_file
from language_identification.evaluation.onnx_e05 import (
    VARIANTS, benchmark_batches, checked_logits, difference, encode_batch, evaluate_records, make_session, onnx_predict, torch_predict,
)
from language_identification.preprocessing.labels import LanguageLabelEncoder

METRICS = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
PROTOCOL = ROOT / "docs/onnx_e05_validation_protocol.md"


def extract_development(archive: Path, target: Path, freeze: dict) -> None:
    """Verify the archive and extract ONLY the two training-source members."""
    source = freeze["dataset"]
    if sha256_file(archive) != source["verified_training_archive_sha256"]:
        raise ValueError("WiLI original archive fingerprint mismatch.")
    with zipfile.ZipFile(archive) as z:
        for name in ("x_train.txt", "y_train.txt"):
            matches = [i for i in z.infolist() if not i.is_dir() and Path(i.filename).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} member.")
            with z.open(matches[0]) as src, (target / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if sha256_file(target / name) != source["source_file_sha256"][name]:
                raise ValueError(f"Development source fingerprint mismatch: {name}.")


def paired_comparison(truth, reference, candidate, reference_metrics, candidate_metrics):
    """Paired agreement, correctness transitions and signed percentage-point changes."""
    truth, reference, candidate = map(np.asarray, (truth, reference, candidate))
    if truth.ndim != 1 or truth.shape != reference.shape or truth.shape != candidate.shape or not len(truth):
        raise ValueError("Paired nonempty one-dimensional arrays must match.")
    a, b = reference == truth, candidate == truth
    return {"agreement": float(np.mean(reference == candidate)),
            "disagreements": int(np.count_nonzero(reference != candidate)),
            "both_correct": int(np.count_nonzero(a & b)),
            "candidate_only_correct": int(np.count_nonzero(~a & b)),
            "reference_only_correct": int(np.count_nonzero(a & ~b)),
            "both_wrong": int(np.count_nonzero(~a & ~b)),
            **{f"{key}_delta_pp": 100 * (candidate_metrics[key] - reference_metrics[key]) for key in METRICS}}


def composition_logits(batches, predictors):
    """Hold each row's tensor width and mask constant across full and singleton batches."""
    outputs = {}
    for name, predict in predictors.items():
        mixed, single = [], []
        for ids, mask in batches:
            mixed.append(checked_logits(predict(ids, mask), len(ids)))
            single.extend(checked_logits(predict(ids[i:i+1], mask[i:i+1]), 1) for i in range(len(ids)))
        outputs[f"mixed_{name}"] = np.concatenate(mixed)
        outputs[f"singleton_{name}"] = np.concatenate(single)
    return outputs


def write_metrics_csv(out, results, predictions, truth, encoder):
    """Export named global and per-language rows, including batch-change counts."""
    with (out / "global_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["batch_size", "model", "total_support", *METRICS])
        writer.writeheader()
        for size, result in results.items():
            for name, metrics in result["metrics"].items():
                writer.writerow({"batch_size": size, "model": name, **{k: metrics[k] for k in ("total_support", *METRICS)}})
    with (out / "per_language_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ["batch_size", "model", "language", "class_id", "support", "true_positives", "false_positives", "false_negatives", "precision", "recall", "f1", "batch_size_prediction_changes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for size, result in results.items():
            for name, metrics in result["metrics"].items():
                changed = predictions["1"][name] != predictions["32"][name]
                for row in metrics["per_class"]:
                    i = row["class_id"]
                    writer.writerow({"batch_size": size, "model": name, "language": encoder.get_label(i), **row,
                                     "batch_size_prediction_changes": int(np.count_nonzero((truth == i) & changed))})


def verify_export(directory: Path, expected_sha256: str) -> dict:
    """Verify all exported artifacts and source fingerprints before real evaluation."""
    manifest_path = directory / "integrity_manifest.json"
    if sha256_file(manifest_path) != expected_sha256:
        raise ValueError("Approved synthetic manifest fingerprint mismatch.")
    inventory = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (directory / "failure.json").exists():
        raise ValueError("Synthetic run is marked failed.")
    for relative, ref in inventory["source_fingerprints"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Invalid source fingerprint path.")
        verify_file(path, ref["size_bytes"], ref["sha256"])
    names = [entry["path"] for entry in inventory["artifacts"]]
    required = {"synthetic_report.json", "transformer_fp32.onnx",
                *(f"transformer_{name}.onnx" for name in VARIANTS)}
    if len(set(names)) != len(names) or not required <= set(names):
        raise ValueError("Incomplete export inventory.")
    for entry in inventory["artifacts"]:
        name = entry["path"]
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Invalid artifact path.")
        verify_file(directory / name, entry["size_bytes"], entry["sha256"])
    report = json.loads((directory / "synthetic_report.json").read_text(encoding="utf-8"))
    if report["scope"] != "synthetic only" or report["real_data_evaluation_executed"] is not False:
        raise ValueError("Unexpected export scope.")
    if not all(row["allclose"] and row["top1_agreement_count"] == row["samples"]
               for row in report["numeric_comparisons"]["fp32"].values()):
        raise ValueError("FP32 synthetic parity did not pass.")
    expected = {"torch": torch.__version__, "numpy": np.__version__, "onnx": onnx.__version__,
                "onnxruntime": ort.__version__}
    if any(report["environment"][key] != value for key, value in expected.items()):
        raise ValueError("Evaluation environment differs from the verified export runtime.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-validation", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-root", type=Path)
    source.add_argument("--wili-archive", type=Path)
    parser.add_argument("--transformer-archive", type=Path, required=True)
    parser.add_argument("--synthetic-run", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true", help="Verify identities and validation membership without inference.")
    args = parser.parse_args()
    if not args.authorize_validation:
        parser.error("Separate owner authorization is required for real validation.")
    out = args.output_dir.resolve()
    if out.exists() or out == ROOT or ROOT in out.parents:
        parser.error("Choose a fresh output directory outside the repository.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source_report = verify_export(args.synthetic_run, args.expected_manifest_sha256)
    with tempfile.TemporaryDirectory(prefix="e05-eval-checkpoint-") as work:
        model, vocabulary, reference = frozen_model(args.transformer_archive, Path(work))
    if source_report["reference"] != reference:
        raise ValueError("Export reference mismatch.")
    predictors = {"pytorch": lambda ids, mask: torch_predict(model, ids, mask, len(vocabulary))}
    for variant in ("fp32", *VARIANTS):
        session = make_session(args.synthetic_run / f"transformer_{variant}.onnx")
        predictors[variant] = lambda ids, mask, session=session: onnx_predict(session, ids, mask, len(vocabulary))
    encoder = LanguageLabelEncoder.load(ROOT / LABELS)
    freeze = load_freeze(ROOT)
    with tempfile.TemporaryDirectory(prefix="e05-development-") as temp:
        data_root = args.data_root
        if args.wili_archive is not None:
            data_root = Path(temp)
            extract_development(args.wili_archive, data_root, freeze)
        development_fingerprints = {name: fingerprint(data_root / name) for name in ("x_train.txt", "y_train.txt")}
        records = development_records(data_root, ROOT, encoder)
    if len(records) != 23276 or len({r.true_label_id for r in records}) != 235:
        raise ValueError("Validation cardinality mismatch.")
    print(f"Verified {len(records):,} validation examples, 235 labels; official test not accessed.", flush=True)
    if args.preflight_only:
        return
    out.mkdir(parents=True)
    protocol_fingerprint = fingerprint(PROTOCOL)
    shutil.copyfile(PROTOCOL, out / "selection_protocol.md")
    write_json(out / "preflight.json", {"validation_samples": len(records), "classes": 235,
              "protocol": protocol_fingerprint, "freeze_manifest": fingerprint(ROOT / "results/fasttext/metadata/held_out_freeze_manifest.json"),
              "development_files": development_fingerprints, "split_manifests": freeze["dataset"]["split_manifest_fingerprints"],
              "wili_archive": fingerprint(args.wili_archive) if args.wili_archive else None,
              "synthetic_manifest": fingerprint(args.synthetic_run / "integrity_manifest.json"), "reference": reference,
              "official_source_accessed": False})
    results = {}
    evaluation_seconds = {}
    for size in (32, 1):
        print(f"Starting four-model validation, batch size {size}.", flush=True)
        start = time.perf_counter()
        results[str(size)] = evaluate_records(records, vocabulary, predictors, batch_size=size)
        evaluation_seconds[str(size)] = time.perf_counter() - start
        intermediate = results[str(size)]
        write_json(out / f"batch_{size}_metrics.json", intermediate["metrics"])
        np.savez_compressed(out / f"batch_{size}_predictions.npz", sample_ids=np.array([r.sample_id for r in records]),
                            truth=np.array([r.true_label_id for r in records]), **{name: np.asarray(values) for name, values in intermediate["predictions"].items()})
        print(f"Batch size {size} completed in {evaluation_seconds[str(size)]:.3f} s.", flush=True)
    truth = np.array([r.true_label_id for r in records])
    predictions = {size: {name: np.asarray(values) for name, values in result["predictions"].items()}
                   for size, result in results.items()}
    comparisons = {size: {name: paired_comparison(truth, predictions[size]["fp32"], values,
                   result["metrics"]["fp32"], result["metrics"][name]) for name, values in predictions[size].items()}
                   for size, result in results.items()}
    pairwise = {size: {f"{a}_vs_{b}": paired_comparison(truth, predictions[size][a], predictions[size][b],
                result["metrics"][a], result["metrics"][b]) for a, b in itertools.combinations(predictors, 2)}
                for size, result in results.items()}
    batch_effect = {name: paired_comparison(truth, predictions["1"][name], predictions["32"][name],
                    results["1"]["metrics"][name], results["32"]["metrics"][name]) for name in predictors}
    cohort = sorted(records, key=lambda row: row.sample_id)[:1000]
    if len(cohort) != 1000:
        raise ValueError("Expected 1,000 fixed validation inputs for efficiency.")
    timing = {}
    for size in (1, 32):
        print(f"Starting model-only timing, batch size {size}.", flush=True)
        batches = [encode_batch([r.text for r in cohort[i:i+size]], vocabulary) for i in range(0, len(cohort), size)]
        timing[str(size)] = benchmark_batches(batches, predictors, warmups=2, repeats=5)
        write_json(out / f"batch_{size}_timing.json", timing[str(size)])
    print("Starting fixed-width composition control.", flush=True)
    controlled = composition_logits(batches, predictors)
    composition = {name: difference(controlled[f"singleton_{name}"], controlled[f"mixed_{name}"]) for name in predictors}
    np.savez_compressed(out / "composition_logits.npz", sample_ids=np.array([r.sample_id for r in cohort]), **controlled)
    write_metrics_csv(out, results, predictions, truth, encoder)
    write_json(out / "validation_metrics.json", {
        "scope": "validation", "samples": len(records), "reference": reference,
        "source_export_manifest": fingerprint(args.synthetic_run / "integrity_manifest.json"),
        "evaluation_source": {"entrypoint": fingerprint(Path(__file__)), "selection_protocol": protocol_fingerprint,
                              "validation_manifest": fingerprint(ROOT / "data/splits/train_validation_manifest.csv"),
                              "development_files": development_fingerprints,
                              "wili_archive": fingerprint(args.wili_archive) if args.wili_archive else None},
        "benchmark_cohort_sha256": hashlib.sha256(
            ("\n".join(r.sample_id for r in cohort) + "\n").encode("utf-8")).hexdigest(),
        "runtime": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                    "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                    "processor": platform.processor(), "logical_cpus": os.cpu_count(), "unicode_version": unicodedata.unidata_version,
                    "provider": "CPUExecutionProvider", "threads": 1, "torch_build": torch.__config__.show()},
        "metrics": {size: result["metrics"] for size, result in results.items()},
        "comparisons_vs_fp32": comparisons,
        "pairwise_comparisons": pairwise, "batch_1_vs_32": batch_effect,
        "controlled_same_width_batch_composition": composition,
        "model_sizes": source_report["models"], "pytorch_training_checkpoint": reference["artifact"],
        "mapping_sizes": {name: fingerprint(ROOT / name) for name in (LABELS, "results/preprocessing/full/vocabulary.json")},
        "latency": timing, "evaluation_seconds_all_models": evaluation_seconds,
        "official_source_accessed": False, "training_executed": False})
    np.savez_compressed(out / "validation_predictions.npz", sample_ids=np.array([r.sample_id for r in records]),
                        truth=truth, **{f"batch_{size}_{name}": values for size, rows in predictions.items() for name, values in rows.items()})
    write_json(out / "integrity_manifest.json", {"artifacts": [{"path": p.name, **fingerprint(p)} for p in sorted(out.iterdir())]})


if __name__ == "__main__":
    main()
