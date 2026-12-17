"""Synthetic integration tests for development-only training."""

import csv
import hashlib
import json
import random
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from language_identification.models import TransformerConfig
from language_identification.preprocessing import CharacterVocabulary, LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash
from language_identification.training import (
    TrainingConfig, TrainingRequest, capture_random_state, load_checkpoint, CheckpointManager,
    TrainingRunError, recover_training_pipeline, restore_random_state, run_training_pipeline, validate_training_pipeline,
)
from language_identification.training import pipeline


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def preserve_state():
    rng = capture_random_state(device="cpu")
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    restore_random_state(rng, device="cpu")
    torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags[2:]


def digest(path):
    content = path.read_bytes()
    return {"size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def refresh_provenance(root):
    pre = root / "preprocessing"
    provenance = {
        "dataset": {
            "source_file_sha256": {name: digest(root / "raw" / name)["sha256"]
                                   for name in ("x_train.txt", "y_train.txt")},
            "manifest_checksums": {
                f"data/splits/{path.name}": digest(path) for path in (root / "splits").glob("*.csv")
            },
        }
    }
    write_json(pre / "metadata" / "experiment_config.json", provenance)
    files = [pre / "metadata" / "experiment_config.json"]
    files += [pre / scope / name for scope in ("pilot", "full")
              for name in ("vocabulary.json", "label_encoder.json", "preprocessing_config.json")]
    entries = [{"path": path.relative_to(pre).as_posix(), **digest(path)} for path in files]
    write_json(pre / "export_manifest.json", {"artifact_count": len(entries), "artifacts": entries})


@pytest.fixture
def synthetic_request(tmp_path, monkeypatch):
    root = tmp_path
    raw, splits, pre, architecture = (root / name for name in ("raw", "splits", "preprocessing", "architecture"))
    for path in (raw, splits, pre, architecture):
        path.mkdir()
    texts = ("alpha 1", "beta 2", "gamma 3", "delta 4", "alpha 5", "beta 6")
    labels = ("eng", "ron", "eng", "ron", "eng", "ron")
    (raw / "x_train.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    (raw / "y_train.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    vocab = CharacterVocabulary.from_texts(texts[:4])
    encoder = LanguageLabelEncoder.from_labels(labels[:4])
    for scope in ("pilot", "full"):
        directory = pre / scope
        directory.mkdir()
        vocab.save(directory / "vocabulary.json")
        encoder.save(directory / "label_encoder.json")
        write_json(directory / "preprocessing_config.json", {
            "schema_version": 1, "scope": scope, "attention_mask": {"padding": False, "valid_token": True},
            "normalization": {"preserve_case": True, "unicode_form": "NFC", "whitespace": "collapse_and_strip"},
            "batch_size": 32, "max_length": 512, "min_frequency": 1, "num_classes": 2, "num_workers": 0,
            "pad_id": 0, "padding": "dynamic_right", "pin_memory": False, "pipeline_commit": "a" * 40,
            "seed": 42, "tokenization": "unicode_code_point", "truncation": "prefix", "unk_id": 1,
            "vocabulary_size": len(vocab),
        })
        development = splits / ("pilot_train_validation_manifest.csv" if scope == "pilot"
                                else "train_validation_manifest.csv")
        with development.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("sample_id", "label", "normalized_hash", "partition"))
            for index, (text, label) in enumerate(zip(texts, labels, strict=True), 1):
                writer.writerow((f"train:{index:06d}", label, compute_normalized_hash(text),
                                 "train" if index <= 4 else "validation"))
        test = splits / ("pilot_test_manifest.csv" if scope == "pilot" else "test_overlap_manifest.csv")
        test.write_text("synthetic test manifest, used only for hashing\n", encoding="utf-8")
        for profile in ("tiny", "small", "medium"):
            getattr(TransformerConfig, profile)(len(vocab), 2).save(architecture / f"{scope}_{profile}.json")
    refresh_provenance(root)
    monkeypatch.setitem(pipeline._REFERENCE_COUNTS, "pilot", (4, 2, 2))
    monkeypatch.setitem(pipeline._REFERENCE_COUNTS, "full", (4, 2, 2))
    return TrainingRequest(
        scope="pilot", profile="tiny", config=TrainingConfig(batch_size=2, seed=123, device="cpu", max_epochs=3,
                                                            early_stopping_patience=3),
        data_root=raw, preprocessing_root=pre, output_dir=root / "runs", run_id=1,
        manifest_root=splits, architecture_root=architecture,
    )


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_nested_equal(a, b)
    else:
        assert left == right


def numeric_history(state):
    return tuple(replace(record, training=replace(record.training, duration_seconds=0),
                         validation=replace(record.validation, duration_seconds=0))
                 for record in state.history.records)


@pytest.mark.parametrize("scope", ["pilot", "full"])
@pytest.mark.parametrize("profile", ["tiny", "small", "medium"])
def test_preflight_profiles_and_configurations(synthetic_request, scope, profile):
    request = replace(synthetic_request, scope=scope, profile=profile)
    result = validate_training_pipeline(request)
    assert (result.training_samples, result.validation_samples, result.num_classes) == (4, 2, 2)
    assert result.device == "cpu" and result.completed_epochs is None
    assert not request.output_dir.exists()


@pytest.mark.parametrize(("batch_size", "seed"), [(32, 42), (64, 42), (32, 123), (32, 2026)])
def test_effective_config_is_independent_of_provenance(synthetic_request, batch_size, seed):
    request = replace(synthetic_request, config=replace(synthetic_request.config, batch_size=batch_size, seed=seed))
    validate_training_pipeline(request)
    prepared = pipeline._prepare(request, "cpu")
    assert prepared.metadata.preprocessing_config["seed"] == 42
    assert prepared.metadata.preprocessing_config["batch_size"] == 32
    assert prepared.training_loader.batch_size == prepared.validation_loader.batch_size == batch_size
    assert prepared.generators["training"].initial_seed() == seed
    assert prepared.generators["validation"].initial_seed() == seed + 1


def test_no_official_test_sources_are_accessed(synthetic_request, monkeypatch):
    request = synthetic_request
    for name in ("x_test.txt", "y_test.txt"):
        (request.data_root / name).write_bytes(b"forbidden synthetic sentinel")
    original_open = Path.open
    original_load = pipeline.load_wili_partition
    seen = []

    def guarded_open(path, *args, **kwargs):
        assert path.name not in ("x_test.txt", "y_test.txt")
        return original_open(path, *args, **kwargs)

    def guarded_load(root, partition):
        seen.append(partition)
        assert partition == "train"
        return original_load(root, partition)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(pipeline, "load_wili_partition", guarded_load)
    validate_training_pipeline(request)
    result = run_training_pipeline(request, until_epoch=1)
    resumed = run_training_pipeline(replace(request, resume=True))
    assert result.fit.completed_epochs == 1 and resumed.fit.completed_epochs == 3
    assert seen == ["train", "train", "train"]
    assert not any(role.startswith("dataset_test_") for role, _ in resumed.metadata.artifacts)


@pytest.mark.parametrize("target", ["source", "development", "test_manifest", "vocabulary", "labels", "preprocessing"])
def test_historical_fingerprint_mismatch(synthetic_request, target):
    r = synthetic_request
    paths = {
        "source": r.data_root / "x_train.txt",
        "development": r.manifest_root / "pilot_train_validation_manifest.csv",
        "test_manifest": r.manifest_root / "pilot_test_manifest.csv",
        "vocabulary": r.preprocessing_root / "pilot" / "vocabulary.json",
        "labels": r.preprocessing_root / "pilot" / "label_encoder.json",
        "preprocessing": r.preprocessing_root / "pilot" / "preprocessing_config.json",
    }
    paths[target].write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch|SHA-256 mismatch"):
        validate_training_pipeline(r)
    assert not r.output_dir.exists()


@pytest.mark.parametrize("damage", ["missing", "identifier", "label", "text_hash", "count"])
def test_development_integrity_beyond_file_hashes(synthetic_request, monkeypatch, damage):
    r = synthetic_request
    manifest = r.manifest_root / "pilot_train_validation_manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if damage == "missing":
        rows.pop()
    elif damage == "identifier":
        rows[1][0] = "train:000099"
    elif damage == "label":
        rows[1][1] = "ron"
    elif damage == "text_hash":
        rows[1][2] = "0" * 64
    else:
        monkeypatch.setitem(pipeline._REFERENCE_COUNTS, "pilot", (5, 2, 2))
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    refresh_provenance(r.data_root.parent)
    with pytest.raises(ValueError):
        validate_training_pipeline(r)


def test_preflight_preserves_rng_and_determinism(synthetic_request):
    before = capture_random_state(device="cpu")
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    validate_training_pipeline(synthetic_request)
    assert_nested_equal(before, capture_random_state(device="cpu"))
    assert flags == (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                     torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)


def test_end_to_end_resume_matches_uninterrupted(synthetic_request):
    request = synthetic_request
    full = run_training_pipeline(replace(request, output_dir=request.output_dir / "full"))
    events = []

    def reporting(event):
        events.append(event)
        random.random()
        np.random.random()
        torch.rand(3)

    partial = run_training_pipeline(request, until_epoch=1, progress=reporting)
    resumed = run_training_pipeline(replace(request, resume=True), progress=reporting)
    assert partial.fit.completed_epochs == 1
    assert resumed.fit.completed_epochs == full.fit.completed_epochs == 3
    assert resumed.fit.status == "max_epochs" and [event.epoch for event in events] == [1, 2, 3]
    assert numeric_history(full.fit.state) == numeric_history(resumed.fit.state)
    root, _ = pipeline._artifact_paths(request, pipeline.ExperimentScope.PILOT)
    a = load_checkpoint(CheckpointManager(full.experiment_dir), expected_metadata=full.metadata, artifact_root=root)
    b = load_checkpoint(CheckpointManager(resumed.experiment_dir), expected_metadata=resumed.metadata, artifact_root=root)
    for field in ("model_state", "optimizer_state", "random_state"):
        assert_nested_equal(a.payload[field], b.payload[field])
    assert a.manifest.best.epoch == b.manifest.best.epoch == resumed.fit.best_epoch
    assert len(list((resumed.experiment_dir / "generations").glob("*.pt"))) == 3
    summary = json.loads((resumed.experiment_dir / "experiment_summary.json").read_text(encoding="utf-8"))
    assert summary["global_step"] == resumed.fit.global_step
    assert summary["best"]["generation"] == resumed.fit.best.generation
    completed = run_training_pipeline(replace(request, resume=True))
    assert completed.fit.completed_epochs == 3
    assert len(list((resumed.experiment_dir / "generations").glob("*.pt"))) == 3


def test_collision_explicit_resume_and_config_mismatch(synthetic_request):
    r = synthetic_request
    run_training_pipeline(r, until_epoch=1)
    with pytest.raises(FileExistsError):
        validate_training_pipeline(r)
    with pytest.raises(ValueError, match="Resume configuration"):
        validate_training_pipeline(replace(r, resume=True, config=replace(r.config, batch_size=3)))
    assert validate_training_pipeline(replace(r, resume=True)).completed_epochs == 1


def test_corrupt_static_metadata_is_rejected(synthetic_request):
    result = run_training_pipeline(synthetic_request, until_epoch=1)
    (result.experiment_dir / "training_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        validate_training_pipeline(replace(synthetic_request, resume=True))


def test_explicit_recovery_reports_generation_without_training(synthetic_request):
    request = synthetic_request
    result = run_training_pipeline(request, until_epoch=2)
    latest = result.fit.latest
    (result.experiment_dir / latest.artifact.path).write_bytes(b"corrupt")
    resumed = replace(request, resume=True)
    with pytest.raises(ValueError, match="Active checkpoint"):
        validate_training_pipeline(resumed)
    recovered = recover_training_pipeline(resumed)
    assert recovered.epoch == 1 and recovered.reason
    assert recovered.generation != latest.generation
    assert validate_training_pipeline(resumed).completed_epochs == 1
    assert run_training_pipeline(resumed).fit.completed_epochs == 3


def test_early_stopping_does_not_restart_on_resume(synthetic_request):
    request = replace(synthetic_request, config=replace(
        synthetic_request.config, max_epochs=4, early_stopping_patience=1, min_delta=1.0,
    ))
    result = run_training_pipeline(request)
    assert result.fit.status == "early_stopping" and result.fit.completed_epochs == 2
    resumed = run_training_pipeline(replace(request, resume=True))
    assert resumed.fit.status == "early_stopping" and resumed.fit.completed_epochs == 2
    assert resumed.fit.best == result.fit.best and resumed.fit.latest == result.fit.latest


def test_reporting_failure_identifies_published_epoch(synthetic_request):
    def fail(_event):
        raise RuntimeError("synthetic reporting failure")

    with pytest.raises(TrainingRunError) as error:
        run_training_pipeline(synthetic_request, progress=fail)
    assert error.value.last_published_epoch == 1
    assert validate_training_pipeline(replace(synthetic_request, resume=True)).completed_epochs == 1


def test_invalid_profile_workers_and_missing_resume(synthetic_request):
    r = synthetic_request
    with pytest.raises(ValueError):
        validate_training_pipeline(replace(r, profile="unknown"))
    with pytest.raises(ValueError, match="num_workers=0"):
        validate_training_pipeline(replace(r, config=replace(r.config, num_workers=1)))
    with pytest.raises(ValueError, match="existing experiment"):
        validate_training_pipeline(replace(r, resume=True))


@pytest.mark.parametrize("failure", ["profile", "path", "collision", "resume_configuration"])
def test_invalid_run_preserves_global_state(synthetic_request, tmp_path, failure):
    request = synthetic_request
    if failure in ("collision", "resume_configuration"):
        run_training_pipeline(request, until_epoch=1)
    if failure == "profile":
        request = replace(request, profile="invalid")
    elif failure == "path":
        request = replace(request, data_root=tmp_path / "missing")
    elif failure == "resume_configuration":
        request = replace(request, resume=True, config=replace(request.config, batch_size=3))
    # Use nondefault flags and distinct RNG streams to detect any unintended reseeding.
    random.seed(987)
    np.random.seed(654)
    torch.random.default_generator.manual_seed(321)
    torch.use_deterministic_algorithms(False, warn_only=True)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    before = capture_random_state(device=device)
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    with pytest.raises((ValueError, OSError)):
        run_training_pipeline(request)
    assert_nested_equal(before, capture_random_state(device=device))
    assert flags == (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                     torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)


def test_separate_roots_expose_relative_path_components_and_resume(synthetic_request, tmp_path):
    repo = tmp_path / "Users" / "ExamplePerson" / "ExampleRepo"
    data = tmp_path / "Users" / "ExamplePerson" / "ExampleData"
    repo.mkdir(parents=True)
    data.mkdir(parents=True)
    for source, target in ((synthetic_request.data_root, data / "raw"),
                           (synthetic_request.preprocessing_root, repo / "preprocessing"),
                           (synthetic_request.manifest_root, repo / "splits"),
                           (synthetic_request.architecture_root, repo / "architecture")):
        shutil.copytree(source, target)
    request = replace(synthetic_request, data_root=data / "raw", preprocessing_root=repo / "preprocessing",
                      manifest_root=repo / "splits", architecture_root=repo / "architecture",
                      output_dir=tmp_path / "ExampleRun" / "runs")
    root, paths = pipeline._artifact_paths(request, pipeline.ExperimentScope.PILOT)
    assert root == repo.parent
    assert paths["dataset_train_text"].startswith("ExampleData/")
    assert paths["vocabulary"].startswith("ExampleRepo/")
    assert all("ExamplePerson" not in path for path in paths.values())
    # When the common ancestor is above the user directory, its name is exported too.
    outside = tmp_path / "ExternalData"
    shutil.copytree(data / "raw", outside)
    request = replace(request, data_root=outside)
    _, paths = pipeline._artifact_paths(request, pipeline.ExperimentScope.PILOT)
    assert paths["vocabulary"].startswith("Users/ExamplePerson/ExampleRepo/")
    partial = run_training_pipeline(request, until_epoch=1)
    resumed = run_training_pipeline(replace(request, resume=True))
    assert partial.fit.completed_epochs == 1 and resumed.fit.completed_epochs == 3
    assert partial.metadata.artifacts == resumed.metadata.artifacts
