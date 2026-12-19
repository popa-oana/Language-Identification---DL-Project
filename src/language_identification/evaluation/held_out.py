"""Read-only verification of frozen models, mappings and dataset identities."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from language_identification.data.manifests import (
    ManifestKind, load_manifest, select_development_subsets,
)
from language_identification.data.wili import load_wili_partition
from language_identification.evaluation.comparison import EvaluationRecord
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash

FREEZE_PATH = "results/fasttext/metadata/held_out_freeze_manifest.json"
FREEZE_SHA256 = "22790012848ecf9a31efb69f65993da07cc7ce2db397e18c49e3184adb9a6a24"


def sha256_file(path: Path) -> str:
    """Hash a file without loading large artifacts into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path: Path, size: int, digest: str) -> None:
    """Require both the recorded size and digest."""
    if not path.is_file() or path.stat().st_size != size or sha256_file(path) != digest:
        raise ValueError(f"File fingerprint mismatch: {path}.")


def load_freeze(root: Path) -> dict:
    """Verify the approved freeze and all locally retained referenced files."""
    path = root / FREEZE_PATH
    if sha256_file(path) != FREEZE_SHA256:
        raise ValueError("The approved freeze manifest has changed.")
    freeze = json.loads(path.read_text(encoding="utf-8"))
    if freeze["fasttext"]["candidate"] != "ft_base" or freeze["transformer"]["approved_reference"]["experiment_id"] != "transformer_full_tiny_seed42_run001":
        raise ValueError("Unexpected frozen model identities.")

    def verify_refs(item: object) -> None:
        if isinstance(item, dict):
            if {"path", "size_bytes", "sha256"} <= item.keys():
                path = Path(item["path"])
                if not item["path"].startswith("/kaggle/") and not path.is_absolute():
                    verify_file(root / path, item["size_bytes"], item["sha256"])
            for value in item.values():
                verify_refs(value)
        elif isinstance(item, list):
            for value in item:
                verify_refs(value)

    verify_refs(freeze)
    for path, ref in freeze["dataset"]["split_manifest_fingerprints"].items():
        verify_file(root / path, ref["size_bytes"], ref["sha256"])
    for ref in freeze["source_revision"]["fasttext_training_code_sha256"]:
        if sha256_file(root / ref["path"]) != ref["sha256"]:
            raise ValueError(f"Frozen training code differs: {ref['path']}.")
    ref = freeze["source_revision"]["candidate_configuration"]
    verify_file(root / ref["path"], ref["size_bytes"], ref["sha256"])
    return freeze


def verify_archive(archive: Path, reference: dict, destination: Path | None = None) -> None:
    """Verify the archive and exactly one member, optionally copying that member.

    A destination is supplied only for loading a verified model. Archive paths
    are never extracted directly, preventing path traversal.
    """
    if sha256_file(archive) != reference["archive_sha256"]:
        raise ValueError(f"Archive fingerprint mismatch: {archive}.")
    with zipfile.ZipFile(archive) as source:
        member = reference["member_path"]
        if source.namelist().count(member) != 1 or source.getinfo(member).file_size != reference["size_bytes"]:
            raise ValueError(f"Invalid archive member: {member}.")
        digest = hashlib.sha256()
        with source.open(member) as stream:
            if destination is None:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
            else:
                with destination.open("xb") as output:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
                        output.write(chunk)
        if digest.hexdigest() != reference["sha256"]:
            raise ValueError(f"Archive member fingerprint mismatch: {member}.")


def verify_native(wheel: Path, freeze: dict) -> dict:
    """Require the recorded wheel and the actually imported native extension."""
    import importlib.metadata
    import platform
    import sys

    expected = freeze["fasttext"]
    if sha256_file(wheel) != expected["wheel_sha256"]:
        raise ValueError("FastText wheel fingerprint mismatch.")
    if sys.version_info[:2] != (3, 13) or platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The verified wheel requires Linux x86_64 CPython 3.13.")
    import fasttext_pybind
    import fasttext
    import numpy as np

    if importlib.metadata.version("fasttext") != "0.9.3" or sha256_file(Path(fasttext_pybind.__file__)) != expected["binding_sha256"]:
        raise ValueError("The imported FastText native binding differs from the frozen build.")
    package_root = Path(fasttext.__file__).resolve().parent.parent
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("fasttext/") and name.endswith(".py"):
                path = package_root / name
                if not path.is_file() or sha256_file(path) != hashlib.sha256(archive.read(name)).hexdigest():
                    raise ValueError("The imported FastText Python package differs from the frozen wheel.")
    return {"fasttext": "0.9.3", "numpy": np.__version__, "binding_sha256": expected["binding_sha256"],
            "wheel_sha256": expected["wheel_sha256"], "python": sys.version}


def development_records(data_root: Path, root: Path, encoder: LanguageLabelEncoder) -> tuple[EvaluationRecord, ...]:
    """Load only the original training source and select the fixed validation split."""
    freeze = load_freeze(root)
    for name in ("x_train.txt", "y_train.txt"):
        if sha256_file(data_root / name) != freeze["dataset"]["source_file_sha256"][name]:
            raise ValueError(f"Training source fingerprint mismatch: {name}.")
    manifest = load_manifest(root / "data/splits/train_validation_manifest.csv", ManifestKind.FULL_TRAIN_VALIDATION)
    training, validation = select_development_subsets(manifest, load_wili_partition(data_root, "train"))
    if (len(training.samples), len(validation.samples), encoder.num_classes) != (94224, 23276, 235):
        raise ValueError("Unexpected development cardinalities.")
    result = []
    for item in validation.samples:
        if compute_normalized_hash(item.sample.text) != item.normalized_hash:
            raise ValueError(f"Normalized hash mismatch: {item.sample.sample_id}.")
        result.append(EvaluationRecord(item.sample.sample_id, encoder.get_id(item.sample.label), False, item.sample.text))
    return tuple(result)


def official_records(data_root: Path, root: Path, encoder: LanguageLabelEncoder, *, authorized: bool = False) -> tuple[EvaluationRecord, ...]:
    """Load the official source only after explicit held-out execution is authorized."""
    if authorized is not True:
        raise PermissionError("Official source access requires explicit held-out authorization.")
    freeze = load_freeze(root)
    for name in ("x_test.txt", "y_test.txt"):
        if sha256_file(data_root / name) != freeze["dataset"]["source_file_sha256"][name]:
            raise ValueError(f"Official source fingerprint mismatch: {name}.")
    manifest = load_manifest(root / "data/splits/test_overlap_manifest.csv", ManifestKind.FULL_TEST_OVERLAP)
    source = load_wili_partition(data_root, "test")
    flags = {row.sample_id: row.overlaps_official_training for row in manifest.records}
    if len(source) != 117500 or {s.sample_id for s in source} != flags.keys():
        raise ValueError("Official source and overlap manifest do not match.")
    if sum(not flag for flag in flags.values()) != 114353:
        raise ValueError("Unexpected non-overlap cardinality.")
    return tuple(EvaluationRecord(s.sample_id, encoder.get_id(s.label), flags[s.sample_id], s.text) for s in source)


def verify_transformer_archive(archive: Path, freeze: dict) -> None:
    """Check the frozen archive and its best-generation metadata without loading weights."""
    ref = freeze["transformer"]["approved_reference"]
    artifact = ref["artifact"]
    verify_archive(archive, artifact)
    with zipfile.ZipFile(archive) as source:
        manifest_name = f"experiment/generations/{ref['generation']}.manifest.json"
        if source.namelist().count(manifest_name) != 1:
            raise ValueError("Missing or duplicate generation manifest.")
        generation = json.loads(source.read(manifest_name))["best"]
        best = json.loads(source.read("experiment/checkpoint_manifest.json"))["best"]
        for item in (generation, best):
            if (item["generation"] != ref["generation"] or item["epoch"] != ref["best_epoch"]
                    or item["artifact"]["sha256"] != artifact["sha256"]
                    or item["artifact"]["size_bytes"] != artifact["size_bytes"]):
                raise ValueError("Transformer generation identity mismatch.")


def load_transformer(checkpoint: Path, freeze: dict, config):
    """Load the selected verified checkpoint on CPU with restricted deserialization."""
    import torch
    from language_identification.models.classifier import CharacterTransformerClassifier

    ref = freeze["transformer"]["approved_reference"]
    verify_file(checkpoint, ref["artifact"]["size_bytes"], ref["artifact"]["sha256"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = json.loads(payload["metadata_json"])
    state = json.loads(payload["state_json"])
    if metadata["experiment_id"] != ref["experiment_id"] or metadata["configurations"]["model"] != freeze["transformer"]["model_config"]:
        raise ValueError("Checkpoint experiment or architecture does not match the freeze.")
    if (state["experiment_id"] != ref["experiment_id"]
            or state["records"][-1]["early_stopping"]["best_epoch"] != ref["best_epoch"]
            or state["records"][-1]["epoch"] != ref["best_epoch"]):
        raise ValueError("Checkpoint epoch does not match the approved generation.")
    if json.loads(config.to_json()) != freeze["transformer"]["model_config"]:
        raise ValueError("Transformer configuration differs from the freeze.")
    model = CharacterTransformerClassifier(config)
    model.load_state_dict(payload["model_state"], strict=True)
    return model.eval()
