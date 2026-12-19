"""Development-only FastText experiment preparation and execution."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from language_identification.baselines.fasttext import (
    FASTTEXT_VERSION, DevelopmentRecord, FastTextConfig, load_backend,
    predict_ids, prepare_subset, validation_metrics, write_corpus,
)
from language_identification.data.manifests import (
    ManifestKind, load_manifest, select_development_subsets,
)
from language_identification.data.wili import load_wili_partition
from language_identification.evaluation.inputs import ESCAPING_POLICY, MAX_CODE_POINTS, prepare_input
from language_identification.preprocessing.labels import LanguageLabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_COUNTS = (94_224, 23_276, 235)
TRAIN_FILES = ("x_train.txt", "y_train.txt")


def fingerprint(path: Path, algorithm: str = "sha256") -> str:
    """Hash the actual bytes of a file without modifying it."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "sha256": fingerprint(path)}


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write("\n")


def _verify(path: Path, expected: str, algorithm: str = "sha256") -> None:
    if fingerprint(path, algorithm) != expected:
        raise ValueError(f"{algorithm.upper()} mismatch: {path}.")


def extract_training_files(archive: Path, directory: Path) -> None:
    """Extract only exact training member names; never open test members."""
    with ZipFile(archive) as source:
        names = source.namelist()
        for name in TRAIN_FILES:
            if names.count(name) != 1:
                raise ValueError(f"Expected exactly one archive member {name!r}.")
            with source.open(name) as origin, (directory / name).open("xb") as target:
                shutil.copyfileobj(origin, target)


@dataclass(frozen=True, slots=True)
class PreparedDevelopment:
    training: tuple[DevelopmentRecord, ...]
    validation: tuple[DevelopmentRecord, ...]
    encoder: LanguageLabelEncoder
    provenance: dict[str, Any]


def prepare_development(data_root: Path, project_root: Path = PROJECT_ROOT) -> PreparedDevelopment:
    """Verify authoritative fingerprints and reconstruct development only."""
    preprocessing = project_root / "results" / "preprocessing"
    config_path = preprocessing / "metadata" / "experiment_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    export_path = preprocessing / "export_manifest.json"
    export = json.loads(export_path.read_text(encoding="utf-8"))
    inventory = {row["path"]: row for row in export["artifacts"]}
    for relative in ("metadata/experiment_config.json", "full/label_encoder.json"):
        path = preprocessing / relative
        _verify(path, inventory[relative]["sha256"])
        if path.stat().st_size != inventory[relative]["size_bytes"]:
            raise ValueError(f"Size mismatch: {path}.")
    manifest_path = project_root / "data" / "splits" / "train_validation_manifest.csv"
    entry = dataset["manifest_checksums"]["data/splits/train_validation_manifest.csv"]
    _verify(manifest_path, entry["sha256"])
    if manifest_path.stat().st_size != entry["size_bytes"]:
        raise ValueError("Development manifest size mismatch.")
    for name in TRAIN_FILES:
        _verify(data_root / name, dataset["source_file_sha256"][name])
    encoder_path = preprocessing / "full" / "label_encoder.json"
    encoder = LanguageLabelEncoder.load(encoder_path)
    manifest = load_manifest(manifest_path, ManifestKind.FULL_TRAIN_VALIDATION)
    source = load_wili_partition(data_root, "train")
    training, validation = select_development_subsets(manifest, source)
    counts = (len(training.samples), len(validation.samples), encoder.num_classes)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected development cardinalities: {counts}.")
    for subset in (training, validation):
        if {item.sample.label for item in subset.samples} != set(encoder.id_to_label):
            raise ValueError(f"Class membership mismatch: {subset.partition.value}.")
    if set(item.sample.sample_id for item in training.samples) & set(item.sample.sample_id for item in validation.samples):
        raise ValueError("Training and validation IDs overlap.")
    result = PreparedDevelopment(
        prepare_subset(training, encoder), prepare_subset(validation, encoder), encoder,
        {"source_files": [file_record(data_root / name) for name in TRAIN_FILES],
         "development_manifest": file_record(manifest_path), "label_encoder": file_record(encoder_path),
         "preprocessing_configuration": file_record(config_path), "preprocessing_inventory": file_record(export_path),
         "archive_expected_md5": dataset["archive_md5"], "official_test_used": False},
    )
    return result


def environment() -> dict[str, Any]:
    """Capture the actual CPU training runtime and binding version."""
    cpu_model = platform.processor()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    native_module = sys.modules.get("fasttext_pybind")
    binding_path = getattr(native_module, "__file__", None)
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "processor": cpu_model, "logical_cpu_count": os.cpu_count(), "device": "cpu",
            "unicode_database": unicodedata.unidata_version,
            "fasttext": metadata.version("fasttext"), "numpy": metadata.version("numpy"),
            "native_binding": file_record(Path(binding_path)) if binding_path else None,
            "pybind11": metadata.version("pybind11") if _has_distribution("pybind11") else None}


def _has_distribution(name: str) -> bool:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def native_smoke_check(backend: Any) -> None:
    """Train only synthetic data and verify native serialization and scores."""
    encoder = LanguageLabelEncoder(("eng", "nan"))
    records = tuple(DevelopmentRecord(f"synthetic:{i}", label, prepare_input(text))
                    for i, (label, text) in enumerate(((0, "hello __label__nan </s>"),
                                                       (1, "漢字 \\literal é")) * 12))
    config = FastTextConfig(8, 0.3, 5, 1, 2, 5, 100, "softmax", 1, 42)
    with tempfile.TemporaryDirectory(prefix="fasttext-smoke-") as temporary:
        path = Path(temporary)
        corpus, model_path = path / "train.txt", path / "model.bin"
        write_corpus(corpus, records, encoder)
        model = backend.train_supervised(input=str(corpus), **config.arguments())
        effective_arguments(model, config)
        before = predict_ids(model, records, encoder)
        model.save_model(str(model_path))
        reloaded = backend.load_model(str(model_path))
        if before != predict_ids(reloaded, records, encoder) or not model_path.stat().st_size:
            raise ValueError("Native FastText save/load smoke check failed.")
        words = set(reloaded.get_words())
        if not {"\\__label__nan", "\\</s>", "\\\\literal"}.issubset(words):
            raise ValueError("Native FastText reserved-token transport check failed.")


def effective_arguments(model: Any, config: FastTextConfig) -> dict[str, Any]:
    """Record and verify the binding's effective requested hyperparameters."""
    native = model.f.getArgs()
    actual = {}
    for key in ("dim", "lr", "epoch", "wordNgrams", "minn", "maxn", "bucket", "loss", "thread", "seed"):
        value = getattr(native, key)
        expected = getattr(config, key)
        if key == "loss":
            value = str(value).rsplit(".", 1)[-1]
        if key == "lr":
            matches = math.isclose(value, expected, rel_tol=1e-6)
        else:
            matches = value == expected
        if not matches:
            raise ValueError(f"Effective FastText argument mismatch: {key}: {value!r} != {expected!r}.")
        actual[key] = value
    return actual


def _lengths(records: tuple[DevelopmentRecord, ...], encoder: LanguageLabelEncoder) -> dict[str, Any]:
    counts = Counter(encoder.get_label(row.true_label_id) for row in records)
    return {"samples": len(records), "class_support": dict(counts),
            "truncated": sum(row.text.normalized_length > MAX_CODE_POINTS for row in records),
            "normalized_code_points": sum(row.text.normalized_length for row in records),
            "effective_code_points": sum(row.text.effective_length for row in records)}


def _code_provenance(root: Path) -> dict[str, Any]:
    commit = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
                            cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    paths = [root / "scripts" / "train_fasttext.py", *sorted((root / "src" / "language_identification").rglob("*.py"))]
    return {"git_head": commit, "source_files": [file_record(path) for path in paths]}


def run_candidate(*, name: str, config: FastTextConfig, candidates_path: Path,
                  output_dir: Path, archive: Path | None, data_root: Path | None) -> None:
    """Run one declared candidate; all outputs belong to its external run directory."""
    if (archive is None) == (data_root is None):
        raise ValueError("Provide exactly one of archive or data_root.")
    backend = load_backend()
    native_smoke_check(backend)
    print("Native synthetic smoke check passed.", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="fasttext-development-", dir=output_dir) as temporary:
        working = Path(temporary)
        archive_record = None
        if archive is not None:
            expected_md5 = json.loads((PROJECT_ROOT / "results/preprocessing/metadata/experiment_config.json").read_text(encoding="utf-8"))["dataset"]["archive_md5"]
            _verify(archive, expected_md5, "md5")
            archive_record = {**file_record(archive), "md5": expected_md5}
            extract_training_files(archive, working)
            data_root = working
        assert data_root is not None
        prepared = prepare_development(data_root)
        print(f"Verified development: {len(prepared.training)} training, {len(prepared.validation)} validation.", flush=True)
        train_path = working / "train.fasttext.txt"
        corpus_hash = write_corpus(train_path, prepared.training, prepared.encoder)
        _write_json(output_dir / "configuration.json", {
            "candidate": name, "training_arguments": config.arguments(), "library": f"fasttext=={FASTTEXT_VERSION}",
            "input_policy": {"normalization": "NFC plus Python whitespace collapse and strip", "max_code_points": MAX_CODE_POINTS,
                             "escaping": ESCAPING_POLICY, "tie_break": "lowest fixed class ID"},
            "declared_candidates": file_record(candidates_path), "environment": environment(),
            "started_at_utc": started, "code": _code_provenance(PROJECT_ROOT),
        })
        _write_json(output_dir / "data_provenance.json", {
            **prepared.provenance, "archive": archive_record, "archive_md5_verified": archive_record is not None,
            "training": _lengths(prepared.training, prepared.encoder),
            "validation": _lengths(prepared.validation, prepared.encoder),
            "training_corpus": {"sha256": corpus_hash, "size_bytes": train_path.stat().st_size,
                                "encoding": "UTF-8 LF", "retained": False},
        })
        prepared.encoder.save(output_dir / "label_encoder.json")
        print(f"Training candidate {name}.", flush=True)
        start = time.perf_counter()
        model = backend.train_supervised(input=str(train_path), **config.arguments())
        seconds = time.perf_counter() - start
        _write_json(output_dir / "effective_arguments.json", effective_arguments(model, config))
        model_path = output_dir / "model.bin"
        model.save_model(str(model_path))
        del model
        reloaded = backend.load_model(str(model_path))
        predicted = predict_ids(reloaded, prepared.validation, prepared.encoder)
        metrics = validation_metrics(prepared.validation, predicted, prepared.encoder)
        with (output_dir / "validation_predictions.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("sample_id", "true_label_id", "predicted_label_id", "normalized_length", "effective_length"))
            for record, prediction in zip(prepared.validation, predicted, strict=True):
                writer.writerow((record.sample_id, record.true_label_id, prediction, record.text.normalized_length, record.text.effective_length))
        _write_json(output_dir / "validation_metrics.json", metrics.to_dict())
        _write_json(output_dir / "summary.json", {
            "candidate": name, "status": "completed", "validation_samples": metrics.total_support,
            "accuracy": metrics.accuracy, "macro_f1": metrics.macro_f1,
            "training_seconds": seconds, "model": file_record(model_path),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(), "selected": False,
        })
        print(f"Completed {name}: accuracy={metrics.accuracy:.8f}, macro_f1={metrics.macro_f1:.8f}", flush=True)


def write_integrity_manifest(directory: Path, *, exit_code: int) -> None:
    """Inventory all retained artifacts, including the closed native runtime log."""
    _write_json(directory / "integrity_manifest.json", {
        "status": "completed" if exit_code == 0 else "failed", "exit_code": exit_code,
        "artifacts": [{**file_record(path), "relative_path": path.name}
                      for path in sorted(directory.iterdir()) if path.is_file()],
    })
