"""Tests for experiment identity, provenance, and artifact integrity."""

from __future__ import annotations

import json
import subprocess
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from language_identification.data.manifests import ExperimentScope
from language_identification.models import TransformerConfig
from language_identification.preprocessing import CharacterVocabulary, LanguageLabelEncoder
from language_identification.training import (
    ArtifactFingerprint,
    ExperimentManifest,
    ExperimentMetadata,
    GitProvenance,
    TrainingConfig,
    collect_git_provenance,
    create_experiment_directory,
    create_experiment_metadata,
    fingerprint_file,
    make_experiment_id,
    verify_experiment_manifest,
    write_experiment_manifest,
)
from language_identification.training import experiments


def _write_artifacts(root: Path) -> dict[str, str]:
    """Write small synthetic inputs using the existing preprocessing formats."""
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "split_train_validation": "train_validation.csv",
        "split_test": "test.csv",
        "vocabulary": "vocabulary.json",
        "label_encoder": "labels.json",
        "preprocessing_config": "preprocessing.json",
    }
    (root / paths["split_train_validation"]).write_text("sample,partition\n1,train\n", encoding="utf-8")
    (root / paths["split_test"]).write_text("sample\n2\n", encoding="utf-8")
    vocabulary = CharacterVocabulary.from_texts(["ab", "ba"])
    vocabulary.save(root / paths["vocabulary"])
    LanguageLabelEncoder.from_labels(["eng", "ron"]).save(root / paths["label_encoder"])
    config = {
        "schema_version": 1, "scope": "pilot", "attention_mask": {"padding": False, "valid_token": True},
        "normalization": {"preserve_case": True, "unicode_form": "NFC", "whitespace": "collapse_and_strip"},
        "batch_size": 32, "max_length": 8, "min_frequency": 1, "num_classes": 2,
        "num_workers": 0, "pad_id": 0, "padding": "dynamic_right", "pin_memory": False,
        "pipeline_commit": "a" * 40, "seed": 42, "tokenization": "unicode_code_point",
        "truncation": "prefix", "unk_id": 1, "vocabulary_size": len(vocabulary),
    }
    (root / paths["preprocessing_config"]).write_text(json.dumps(config), encoding="utf-8")
    return paths


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    paths = _write_artifacts(root)
    monkeypatch.setattr(experiments, "collect_git_provenance", lambda root: GitProvenance(None, None))
    return {
        "scope": ExperimentScope.PILOT, "profile": "small", "run_id": 1,
        "model_config": TransformerConfig.small(4, 2, max_length=8),
        "training_config": TrainingConfig(), "artifact_root": root, "artifact_paths": paths,
        "resolved_device": "cpu",
    }


def test_identifier_is_descriptive_and_run_specific():
    assert make_experiment_id("transformer", ExperimentScope.PILOT, "small", 42, 1) == (
        "transformer_pilot_small_seed42_run001"
    )
    assert make_experiment_id("transformer", "pilot", "small", 42, 2).endswith("run002")
    assert make_experiment_id("transformer", "full", "tiny", 0, 1000).endswith("seed0_run1000")


@pytest.mark.parametrize("args", [
    ("../transformer", "pilot", "small", 42, 1),
    ("Transformer", "pilot", "small", 42, 1),
    ("transformer", "other", "small", 42, 1),
    ("transformer", "pilot", "../small", 42, 1),
    ("transformer", "pilot", "small", -1, 1),
    ("transformer", "pilot", "small", 2**32, 1),
    ("transformer", "pilot", "small", True, 1),
    ("transformer", "pilot", "small", 42, 0),
    ("transformer", "pilot", "small", 42, True),
    ("x" * 241, "pilot", "small", 42, 1),
])
def test_invalid_identifiers(args):
    with pytest.raises((ValueError, TypeError)):
        make_experiment_id(*args)


def test_directory_reservation_never_overwrites(tmp_path):
    identifier = make_experiment_id("transformer", "pilot", "small", 42, 1)
    directory = create_experiment_directory(tmp_path / "runs", identifier)
    marker = directory / "marker.txt"
    marker.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        create_experiment_directory(tmp_path / "runs", identifier)
    assert marker.read_text(encoding="utf-8") == "original"
    for bad in ("../escape", "transformer_pilot_small_seed042_run001", identifier + "/other"):
        with pytest.raises(ValueError):
            create_experiment_directory(tmp_path / "runs", bad)


@pytest.mark.parametrize(("content", "digest"), [
    (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
])
def test_known_sha256(tmp_path, content, digest):
    (tmp_path / "data.bin").write_bytes(content)
    result = fingerprint_file(tmp_path, "data.bin")
    assert result == ArtifactFingerprint("data.bin", len(content), digest)


def test_manifest_is_deterministic_and_round_trips(tmp_path):
    roots = [tmp_path / "one", tmp_path / "two"]
    for root in roots:
        root.mkdir()
        (root / "a.txt").write_text("alpha", encoding="utf-8")
        (root / "b.txt").write_text("beta", encoding="utf-8")
    first = write_experiment_manifest(roots[0], ["b.txt", "a.txt"])
    second = write_experiment_manifest(roots[1], ["a.txt", "b.txt"])
    assert first == second == ExperimentManifest.load(roots[0] / "experiment_manifest.json")
    assert first.to_json() == second.to_json()
    assert [item.path for item in first.artifacts] == ["a.txt", "b.txt"]
    verify_experiment_manifest(roots[0], first)
    with pytest.raises(FileExistsError):
        write_experiment_manifest(roots[0], ["a.txt"])


@pytest.mark.parametrize("mutation", ["missing", "size", "hash"])
def test_manifest_detects_changed_files(tmp_path, mutation):
    file = tmp_path / "data"
    file.write_bytes(b"abc")
    manifest = write_experiment_manifest(tmp_path, ["data"])
    if mutation == "missing":
        file.unlink()
    elif mutation == "size":
        file.write_bytes(b"abcd")
    else:
        file.write_bytes(b"abd")
    with pytest.raises(ValueError, match={"missing": "Missing", "size": "size", "hash": "SHA-256"}[mutation]):
        verify_experiment_manifest(tmp_path, manifest)


@pytest.mark.parametrize("path", [
    "", ".", "../escape", "a/../b", "/absolute", "C:/absolute", "C:relative",
    r"a\b", r"\\server\share", "a//b", "a/./b", "a/", "nul.txt", "a. ",
    "a:b", "a\x00b", "a?b",
])
def test_invalid_portable_paths(tmp_path, path):
    with pytest.raises((TypeError, ValueError)):
        fingerprint_file(tmp_path, path)


def test_symlink_cannot_escape_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    try:
        (root / "link").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"Creating symlinks is unavailable (OS error {exc.errno}, Windows error {getattr(exc, 'winerror', None)})")
    with pytest.raises(ValueError, match="escapes"):
        fingerprint_file(root, "link")


def test_resolved_path_outside_root_is_rejected_without_symlink_privileges(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    resolve = Path.resolve

    def simulated_resolve(path, *args, **kwargs):
        if path == root / "link":
            return outside
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", simulated_resolve)
    with pytest.raises(ValueError, match="escapes"):
        fingerprint_file(root, "link")


def test_manifest_rejects_duplicates_self_and_invalid_hash(tmp_path):
    (tmp_path / "a").write_bytes(b"a")
    for paths in (["a", "a"], ["a", "A"], ["experiment_manifest.json"]):
        with pytest.raises(ValueError):
            write_experiment_manifest(tmp_path, paths)
    with pytest.raises(TypeError):
        write_experiment_manifest(tmp_path, "a")
    with pytest.raises(ValueError):
        ArtifactFingerprint("a", 1, "not-a-hash")
    with pytest.raises(TypeError):
        ArtifactFingerprint("a", True, "a" * 64)


@pytest.mark.parametrize("mutation", ["version", "bool_version", "duplicate", "hash", "extra", "self", "unsorted"])
def test_manifest_rejects_invalid_json(tmp_path, mutation):
    (tmp_path / "a").write_bytes(b"a")
    (tmp_path / "b").write_bytes(b"b")
    payload = json.loads(write_experiment_manifest(tmp_path, ["a", "b"]).to_json())
    if mutation == "version":
        payload["schema_version"] = 2
    elif mutation == "bool_version":
        payload["schema_version"] = True
    elif mutation == "duplicate":
        payload["artifacts"].append(payload["artifacts"][0])
    elif mutation == "hash":
        payload["artifacts"][0]["sha256"] = "A" * 64
    elif mutation == "extra":
        payload["extra"] = 1
    elif mutation == "self":
        payload["artifacts"][0]["path"] = payload["manifest_path"]
    else:
        payload["artifacts"].reverse()
    with pytest.raises((ValueError, TypeError)):
        ExperimentManifest.from_json(json.dumps(payload))
    with pytest.raises(ValueError, match="Duplicate JSON"):
        ExperimentManifest.from_json('{"schema_version":1,"schema_version":1}')


def test_metadata_records_effective_configuration_and_round_trips(inputs, tmp_path):
    metadata = create_experiment_metadata(**inputs)
    assert metadata.experiment_id == "transformer_pilot_small_seed42_run001"
    assert metadata.git == GitProvenance(None, None)
    assert datetime.fromisoformat(metadata.created_utc).utcoffset() == timedelta(0)
    assert metadata.runtime.resolved_device == "cpu"
    assert metadata.runtime.cuda_device_name is None
    assert metadata.training_config.device == "auto"
    assert metadata.model_config == inputs["model_config"]
    assert set(dict(metadata.artifacts)) == set(inputs["artifact_paths"])
    assert ExperimentMetadata.from_json(metadata.to_json()) == metadata
    metadata.verify_artifacts(inputs["artifact_root"])
    copy = metadata.preprocessing_config
    copy["scope"] = "full"
    assert metadata.preprocessing_config["scope"] == "pilot"
    with pytest.raises(FrozenInstanceError):
        metadata.run_id = 2
    target = tmp_path / "metadata.json"
    metadata.save(target)
    assert ExperimentMetadata.load(target) == metadata
    with pytest.raises(FileExistsError):
        metadata.save(target)
    text = metadata.to_json()
    assert str(tmp_path) not in text and str(inputs["artifact_root"]) not in text
    payload = json.loads(text)
    assert payload["configurations"]["training"]["optimizer"]["learning_rate"] == 0.0003
    assert set(payload["fingerprints"]) == {
        "model_config_sha256", "training_config_sha256", "preprocessing_config_sha256", "artifacts",
    }


@pytest.mark.parametrize("mutation", [
    "scope", "profile", "family", "length", "vocabulary_size", "classes", "device",
    "missing_role", "duplicate_path", "bad_policy", "bad_boolean", "bad_commit",
    "wrong_vocabulary", "wrong_labels",
])
def test_inconsistent_metadata_is_rejected(inputs, mutation):
    root = inputs["artifact_root"]
    if mutation == "scope":
        inputs["scope"] = "full"
    elif mutation == "profile":
        inputs["profile"] = "tiny"
    elif mutation == "family":
        inputs["model_family"] = "fasttext"
    elif mutation == "length":
        inputs["model_config"] = replace(inputs["model_config"], max_length=9)
    elif mutation == "vocabulary_size":
        inputs["model_config"] = replace(inputs["model_config"], vocab_size=5)
    elif mutation == "classes":
        inputs["model_config"] = replace(inputs["model_config"], num_classes=3)
    elif mutation == "device":
        inputs["training_config"] = TrainingConfig(device="cuda")
    elif mutation == "missing_role":
        del inputs["artifact_paths"]["vocabulary"]
    elif mutation == "duplicate_path":
        inputs["artifact_paths"]["split_test"] = inputs["artifact_paths"]["split_train_validation"]
    elif mutation in ("bad_policy", "bad_boolean", "bad_commit"):
        path = root / inputs["artifact_paths"]["preprocessing_config"]
        config = json.loads(path.read_text(encoding="utf-8"))
        if mutation == "bad_policy":
            config["normalization"]["unicode_form"] = "NFKC"
        elif mutation == "bad_boolean":
            config["attention_mask"]["valid_token"] = 1
        else:
            config["pipeline_commit"] = "unknown"
        path.write_text(json.dumps(config), encoding="utf-8")
    elif mutation == "wrong_vocabulary":
        CharacterVocabulary.from_texts(["abc"]).save(root / inputs["artifact_paths"]["vocabulary"])
    else:
        LanguageLabelEncoder.from_labels(["eng"]).save(root / inputs["artifact_paths"]["label_encoder"])
    with pytest.raises((ValueError, TypeError)):
        create_experiment_metadata(**inputs)


@pytest.mark.parametrize("mutation", ["schema", "id", "hash", "time", "device", "missing", "artifact"])
def test_metadata_deserialization_detects_tampering(inputs, mutation):
    payload = json.loads(create_experiment_metadata(**inputs).to_json())
    if mutation == "schema":
        payload["schema_version"] = 2
    elif mutation == "id":
        payload["experiment_id"] += "x"
    elif mutation == "hash":
        payload["fingerprints"]["model_config_sha256"] = "0" * 64
    elif mutation == "time":
        payload["created_utc"] = "2026-01-01T10:00:00"
    elif mutation == "device":
        payload["configurations"]["training"]["device"] = "cuda"
    elif mutation == "missing":
        del payload["runtime"]["python"]
    else:
        payload["fingerprints"]["artifacts"]["vocabulary"]["path"] = "../vocabulary.json"
    with pytest.raises((ValueError, TypeError)):
        ExperimentMetadata.from_json(json.dumps(payload))


def test_metadata_rechecks_artifacts(inputs):
    metadata = create_experiment_metadata(**inputs)
    path = inputs["artifact_root"] / inputs["artifact_paths"]["vocabulary"]
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"a"', b'"z"'))
    assert path.read_bytes() != original
    with pytest.raises(ValueError, match="SHA-256"):
        metadata.verify_artifacts(inputs["artifact_root"])


def test_cpu_metadata_does_not_query_cuda_or_collect_arbitrary_environment(inputs, monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("CUDA must not be queried for CPU execution.")

    for name in ("is_available", "current_device", "device_count", "get_device_name", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, name, forbid)
    monkeypatch.setenv("PRIVATE_ACCESS_TOKEN", "test-secret-value")
    text = create_experiment_metadata(**inputs).to_json()
    assert "PRIVATE_ACCESS_TOKEN" not in text and "test-secret-value" not in text


def test_cuda_runtime_metadata_is_sanitized_simulated(inputs, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Synthetic GPU")
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 9000)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "private-unrecognized-value")
    inputs["resolved_device"] = "cuda"
    metadata = create_experiment_metadata(**inputs)
    assert metadata.runtime.resolved_device == "cuda"
    assert metadata.runtime.cuda_device_name == "Synthetic GPU"
    assert metadata.runtime.cuda_device_count == 1
    assert metadata.runtime.cublas_workspace_config == "unrecognized"
    assert "private-unrecognized-value" not in metadata.to_json()


def test_git_provenance_uses_read_only_commands(tmp_path, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["cwd"] == tmp_path.resolve()
        args = command[command.index("core.fsmonitor=false") + 1:]
        outputs = {
            ("rev-parse", "--show-toplevel"): str(tmp_path),
            ("rev-parse", "--verify", "HEAD"): "b" * 40,
            ("status", "--porcelain=v1", "--untracked-files=normal"): "?? file.py",
        }
        return SimpleNamespace(stdout=outputs[tuple(args)])

    monkeypatch.setattr(subprocess, "run", run)
    assert collect_git_provenance(tmp_path) == GitProvenance("b" * 40, True)
    assert len(commands) == 3
    assert all("--no-optional-locks" in command for command in commands)


def test_unavailable_git_is_explicit(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git unavailable")

    monkeypatch.setattr(subprocess, "run", unavailable)
    assert collect_git_provenance(tmp_path) == GitProvenance(None, None)
