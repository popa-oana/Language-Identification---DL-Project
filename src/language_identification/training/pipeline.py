"""Development-only Transformer experiments using the fixed project artifacts."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from language_identification.data.dataloaders import (
    LanguageIdentificationCollator, _create_loader,
)
from language_identification.data.dataset import LanguageIdentificationDataset
from language_identification.data.manifests import (
    ExperimentScope, ManifestKind, _FILE_NAMES, _join_development, load_manifest,
)
from language_identification.data.wili import load_wili_partition
from language_identification.models.classifier import CharacterTransformerClassifier
from language_identification.models.config import TransformerConfig
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash
from language_identification.preprocessing.tokenizer import CharacterLevelTokenizer
from language_identification.preprocessing.vocabulary import CharacterVocabulary
from language_identification.training.checkpoints import (
    CheckpointManager, _atomic_text, _check_runtime, load_checkpoint,
)
from language_identification.training.config import TrainingConfig
from language_identification.training.engine import build_optimizer
from language_identification.training.experiments import (
    ArtifactFingerprint, ExperimentManifest, ExperimentMetadata, _json_text, _parse_json,
    create_experiment_directory, create_experiment_metadata, fingerprint_file,
    make_experiment_id, verify_experiment_manifest, write_experiment_manifest,
)
from language_identification.training.reproducibility import (
    capture_random_state, resolve_device, restore_random_state, seed_everything,
)
from language_identification.training.runner import FitResult, TrainingRunError, fit, resume_training

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_REFERENCE_COUNTS = {"pilot": (8016, 1984, 20), "full": (94224, 23276, 235)}
_PROFILES = ("tiny", "small", "medium")
_STATIC_FILES = ("experiment_metadata.json", "model_config.json", "training_config.json")


@dataclass(frozen=True, slots=True)
class TrainingRequest:
    """Paths point to extracted training sources and the existing artifact roots.

    The output directory is a parent of the canonical experiment ID. Resume
    always targets that exact ID and requires the original training config.
    """

    scope: str
    profile: str
    config: TrainingConfig
    data_root: Path
    preprocessing_root: Path
    output_dir: Path
    run_id: int
    manifest_root: Path = PROJECT_ROOT / "data" / "splits"
    architecture_root: Path = PROJECT_ROOT / "results" / "model_architecture" / "configurations"
    resume: bool = False


@dataclass(frozen=True, slots=True)
class PreflightResult:
    """A validation result without training, predictions, or filesystem writes."""

    experiment_id: str
    experiment_dir: Path
    device: str
    training_samples: int
    validation_samples: int
    num_classes: int
    completed_epochs: int | None


@dataclass(frozen=True, slots=True)
class TrainingProgress:
    """An observation of a successfully published epoch."""

    experiment_id: str
    scope: str
    profile: str
    device: str
    epoch: int
    global_step: int
    training_loss: float
    validation_loss: float
    validation_accuracy: float
    validation_macro_f1: float
    best_epoch: int
    epochs_without_improvement: int
    duration_seconds: float
    latest: str
    best: str
    status: str


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """The authoritative checkpoint-derived result and its persistent location."""

    experiment_dir: Path
    metadata: ExperimentMetadata
    fit: FitResult


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    """The generation selected by an explicit checkpoint recovery request."""

    experiment_id: str
    experiment_dir: Path
    generation: str
    epoch: int
    reason: str | None


@dataclass(slots=True)
class _Prepared:
    metadata: ExperimentMetadata
    artifact_root: Path
    experiment_dir: Path
    training_loader: object
    validation_loader: object
    generators: dict
    completed_epochs: int | None


def _check_fingerprint(root: Path, relative: str, expected: object) -> None:
    """Compare an existing file with a historical, independently stored digest."""
    if type(expected) is not dict:
        raise ValueError(f"Missing historical fingerprint for {relative!r}.")
    expected = {"path": relative, **expected} if set(expected) == {"size_bytes", "sha256"} else expected
    actual = fingerprint_file(root, relative)
    if actual != ArtifactFingerprint.from_dict(expected):
        raise ValueError(f"Historical artifact fingerprint mismatch: {relative}.")


def _artifact_paths(request: TrainingRequest, scope: ExperimentScope) -> tuple[Path, dict[str, str]]:
    pre = Path(request.preprocessing_root).resolve()
    data = Path(request.data_root).resolve()
    splits = Path(request.manifest_root).resolve()
    architecture = Path(request.architecture_root).resolve()
    development_kind, test_kind = (
        (ManifestKind.PILOT_TRAIN_VALIDATION, ManifestKind.PILOT_TEST)
        if scope is ExperimentScope.PILOT else
        (ManifestKind.FULL_TRAIN_VALIDATION, ManifestKind.FULL_TEST_OVERLAP)
    )
    paths = {
        "dataset_train_text": data / "x_train.txt",
        "dataset_train_labels": data / "y_train.txt",
        "split_train_validation": splits / _FILE_NAMES[development_kind],
        "split_test": splits / _FILE_NAMES[test_kind],
        "vocabulary": pre / scope.value / "vocabulary.json",
        "label_encoder": pre / scope.value / "label_encoder.json",
        "preprocessing_config": pre / scope.value / "preprocessing_config.json",
        "preprocessing_provenance": pre / "metadata" / "experiment_config.json",
        "preprocessing_inventory": pre / "export_manifest.json",
        "model_config": architecture / f"{scope.value}_{request.profile}.json",
    }
    # Never follow a training-source symlink into an official test source.
    if any(paths[role].is_symlink() for role in ("dataset_train_text", "dataset_train_labels")):
        raise ValueError("Training source files must not be symbolic links.")
    resolved = {role: path.resolve(strict=True) for role, path in paths.items()}
    if any(path.name.casefold() in ("x_test.txt", "y_test.txt") for path in resolved.values()):
        raise ValueError("Official test source files are forbidden in development.")
    try:
        root = Path(os.path.commonpath([str(path.parent) for path in resolved.values()]))
    except ValueError as exc:
        raise ValueError("Artifact roots must share a filesystem root.") from exc
    return root, {role: path.relative_to(root).as_posix() for role, path in resolved.items()}


def _verify_historical(request: TrainingRequest, root: Path, paths: dict[str, str]) -> None:
    pre = Path(request.preprocessing_root).resolve()
    provenance = _parse_json((root / paths["preprocessing_provenance"]).read_text(encoding="utf-8"))
    inventory = _parse_json((root / paths["preprocessing_inventory"]).read_text(encoding="utf-8"))
    if type(provenance) is not dict or type(inventory) is not dict:
        raise ValueError("Invalid preprocessing provenance or inventory.")
    entries = inventory.get("artifacts")
    if type(entries) is not list or inventory.get("artifact_count") != len(entries):
        raise ValueError("Invalid preprocessing inventory.")
    fingerprints = [ArtifactFingerprint.from_dict(entry) for entry in entries]
    by_path = {item.path: asdict(item) for item in fingerprints}
    if len(by_path) != len(fingerprints):
        raise ValueError("Duplicate preprocessing inventory entries.")
    for role in ("preprocessing_provenance", "vocabulary", "label_encoder", "preprocessing_config"):
        relative = (root / paths[role]).relative_to(pre).as_posix()
        _check_fingerprint(pre, relative, by_path.get(relative))
    dataset = provenance.get("dataset", {})
    if type(dataset) is not dict:
        raise ValueError("Invalid historical dataset provenance.")
    source_hashes = dataset.get("source_file_sha256", {})
    for role, name in (("dataset_train_text", "x_train.txt"), ("dataset_train_labels", "y_train.txt")):
        actual = fingerprint_file(root, paths[role])
        if type(source_hashes) is not dict or source_hashes.get(name) != actual.sha256:
            raise ValueError(f"Historical training source SHA-256 mismatch: {name}.")
    checksums = dataset.get("manifest_checksums", {})
    if type(checksums) is not dict:
        raise ValueError("Invalid historical manifest checksums.")
    for role in ("split_train_validation", "split_test"):
        name = (root / paths[role]).name
        _check_fingerprint(root, paths[role], checksums.get(f"data/splits/{name}"))


def _development_data(request: TrainingRequest, scope: ExperimentScope, root: Path, paths: dict):
    vocabulary = CharacterVocabulary.load(root / paths["vocabulary"])
    labels = LanguageLabelEncoder.load(root / paths["label_encoder"])
    preprocessing = _parse_json((root / paths["preprocessing_config"]).read_text(encoding="utf-8"))
    if (type(preprocessing) is not dict or preprocessing.get("scope") != scope.value
            or preprocessing.get("min_frequency") != 1 or vocabulary.min_frequency != 1
            or preprocessing.get("max_length") != 512):
        raise ValueError("The reference preprocessing policy is incompatible.")
    kind = (ManifestKind.PILOT_TRAIN_VALIDATION if scope is ExperimentScope.PILOT
            else ManifestKind.FULL_TRAIN_VALIDATION)
    manifest = load_manifest(root / paths["split_train_validation"], kind)
    source = load_wili_partition(request.data_root, "train")
    training, validation = _join_development(
        manifest, source, scope=scope,
        expected_pilot_labels=set(labels.id_to_label) if scope is ExperimentScope.PILOT else None,
    )
    counts = len(training.samples), len(validation.samples), labels.num_classes
    if counts != _REFERENCE_COUNTS[scope.value]:
        raise ValueError(f"Unexpected {scope.value} development cardinalities: {counts}.")
    expected_labels = set(labels.id_to_label)
    for subset in (training, validation):
        if {item.sample.label for item in subset.samples} != expected_labels:
            raise ValueError("Development labels differ from the saved label mapping.")
        for item in subset.samples:
            if compute_normalized_hash(item.sample.text) != item.normalized_hash:
                raise ValueError(f"Normalized text fingerprint mismatch: {item.sample.sample_id}.")
    train_hashes = {item.normalized_hash for item in training.samples}
    if train_hashes.intersection(item.normalized_hash for item in validation.samples):
        raise ValueError("Training and validation share a normalized text group.")
    tokenizer = CharacterLevelTokenizer(vocabulary)
    return (
        vocabulary, labels,
        LanguageIdentificationDataset((item.sample for item in training.samples), tokenizer, labels),
        LanguageIdentificationDataset((item.sample for item in validation.samples), tokenizer, labels),
    )


def _prepare(request: TrainingRequest, device: str, *, load_active: bool = True) -> _Prepared:
    if type(request) is not TrainingRequest or type(request.config) is not TrainingConfig:
        raise TypeError("A TrainingRequest with a TrainingConfig is required.")
    scope = ExperimentScope(request.scope)
    if request.profile not in _PROFILES:
        raise ValueError(f"profile must be one of {_PROFILES}.")
    if type(request.resume) is not bool:
        raise TypeError("resume must be boolean.")
    if request.config.num_workers != 0:
        raise ValueError("The reference resume protocol requires num_workers=0.")
    identifier = make_experiment_id("transformer", scope, request.profile, request.config.seed, request.run_id)
    parent = Path(request.output_dir).resolve()
    target = parent / identifier
    if parent.exists() and not parent.is_dir():
        raise ValueError("The output parent must be a directory.")
    if request.resume:
        if not target.is_dir() or target.is_symlink():
            raise ValueError(f"Resume requires an existing experiment directory: {target}.")
    elif target.exists() or target.is_symlink():
        raise FileExistsError(f"Experiment already exists: {target}. Use explicit resume.")
    root, paths = _artifact_paths(request, scope)
    _verify_historical(request, root, paths)
    vocabulary, labels, training, validation = _development_data(request, scope, root, paths)
    model_config = TransformerConfig.load(root / paths["model_config"])
    expected_model = getattr(TransformerConfig, request.profile)(
        len(vocabulary), labels.num_classes, pad_id=vocabulary.PAD_ID, max_length=512,
    )
    if model_config != expected_model:
        raise ValueError("Model configuration differs from the selected profile or mappings.")
    completed = None
    if request.resume:
        manifest = ExperimentManifest.load(target / "experiment_manifest.json")
        if {item.path for item in manifest.artifacts} != set(_STATIC_FILES):
            raise ValueError("Experiment inventory does not contain the expected static files.")
        verify_experiment_manifest(target, manifest)
        metadata = ExperimentMetadata.load(target / "experiment_metadata.json")
        saved_model = TransformerConfig.load(target / "model_config.json")
        saved_training = TrainingConfig.load(target / "training_config.json")
        if (metadata.experiment_id != identifier or metadata.scope != scope.value
                or metadata.profile != request.profile or metadata.training_config != request.config
                or saved_training != metadata.training_config or saved_model != metadata.model_config
                or model_config != metadata.model_config):
            raise ValueError("Resume configuration differs from the original experiment.")
        if {role: item.path for role, item in metadata.artifacts} != paths:
            raise ValueError("Resume artifact locations differ from the original experiment.")
        metadata.verify_artifacts(root)
        _check_runtime(metadata, device)
        if not (target / "generations").is_dir():
            raise ValueError("Checkpoint generations directory is missing.")
        if load_active:
            loaded = load_checkpoint(CheckpointManager(target), expected_metadata=metadata,
                                     artifact_root=root, device=device)
            completed = loaded.state.completed_epochs
    else:
        metadata = create_experiment_metadata(
            scope=scope, profile=request.profile, run_id=request.run_id,
            model_config=model_config, training_config=request.config,
            artifact_root=root, artifact_paths=paths, resolved_device=device, git_root=PROJECT_ROOT,
        )
    collator = LanguageIdentificationCollator(len(vocabulary), labels.num_classes, 512)
    loaders = [
        _create_loader(
            dataset, collator=collator, batch_size=request.config.batch_size, shuffle=shuffle,
            num_workers=request.config.num_workers, pin_memory=request.config.pin_memory,
            worker_timeout=30.0, seed=request.config.seed + offset, multiprocessing_context=None,
        )
        for dataset, shuffle, offset in ((training, True, 0), (validation, False, 1))
    ]
    return _Prepared(metadata, root, target, *loaders,
                     dict(zip(("training", "validation"), (loader.generator for loader in loaders))), completed)


@contextmanager
def _validation_runtime(config: TrainingConfig):
    """Set the reference runtime temporarily for read-only validation."""
    device = resolve_device(config.device).type
    rng = capture_random_state(device=device)
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        seed_everything(config.seed, device=device)
        yield device
    finally:
        restore_random_state(rng, device=device)
        torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags[2:]


@contextmanager
def _initialization_guard(device: str):
    """Restore caller state if initialization fails before training begins."""
    rng = capture_random_state(device=device)
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        yield
    except BaseException:
        try:
            restore_random_state(rng, device=device)
        finally:
            torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags[2:]
        raise


def validate_training_pipeline(request: TrainingRequest) -> PreflightResult:
    """Validate sources, configuration, destination and any explicit resume without writes."""
    if type(request) is not TrainingRequest or type(request.config) is not TrainingConfig:
        raise TypeError("A TrainingRequest with a TrainingConfig is required.")
    with _validation_runtime(request.config) as device:
        prepared = _prepare(request, device)
        return PreflightResult(
            prepared.metadata.experiment_id, prepared.experiment_dir, device,
            len(prepared.training_loader.dataset), len(prepared.validation_loader.dataset),
            prepared.metadata.model_config.num_classes, prepared.completed_epochs,
        )


def _publish_summary(prepared: _Prepared, result: FitResult) -> None:
    state = result.state
    summary = {
        "experiment_id": prepared.metadata.experiment_id,
        "scope": prepared.metadata.scope, "profile": prepared.metadata.profile,
        "device": prepared.metadata.runtime.resolved_device,
        "status": state.status, "stop_reason": state.stop_reason,
        "completed_epochs": state.completed_epochs, "global_step": state.global_step,
        "best_epoch": state.best_epoch, "best_validation_macro_f1": state.best_metric,
        "latest": asdict(result.latest) if result.latest else None,
        "best": asdict(result.best) if result.best else None,
    }
    _atomic_text(prepared.experiment_dir / "experiment_summary.json", _json_text(summary))


def _report(prepared: _Prepared, result: FitResult, progress: Callable[[TrainingProgress], None] | None) -> None:
    try:
        _publish_summary(prepared, result)
        if progress is None:
            return
        record = result.state.history.records[-1]
        event = TrainingProgress(
            prepared.metadata.experiment_id, prepared.metadata.scope, prepared.metadata.profile,
            prepared.metadata.runtime.resolved_device, record.epoch, record.global_step,
            record.training.loss, record.validation.loss, record.validation.accuracy, record.validation.macro_f1,
            result.best_epoch, record.early_stopping.epochs_without_improvement,
            record.training.duration_seconds + record.validation.duration_seconds,
            result.latest.generation, result.best.generation, result.status,
        )
        # Reporting may use Python/NumPy/Torch randomness. Keep the training stream unchanged.
        rng = capture_random_state(device=event.device, generators=prepared.generators)
        try:
            progress(event)
        finally:
            restore_random_state(rng, device=event.device, generators=prepared.generators)
    except (Exception, KeyboardInterrupt) as exc:
        raise TrainingRunError("progress reporting", result.completed_epochs, exc) from exc


def run_training_pipeline(
    request: TrainingRequest, *, until_epoch: int | None = None,
    progress: Callable[[TrainingProgress], None] | None = None,
) -> TrainingResult:
    """Run or explicitly resume at epoch boundaries using the reference runner.

    until_epoch is an absolute boundary for controlled pauses. Checkpoints
    remain authoritative for history and best-model selection.
    """
    if type(request) is not TrainingRequest or type(request.config) is not TrainingConfig:
        raise TypeError("A TrainingRequest with a TrainingConfig is required.")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable.")
    if until_epoch is not None and (type(until_epoch) is not int or not 1 <= until_epoch <= request.config.max_epochs):
        raise ValueError("until_epoch must be a permitted positive epoch boundary.")
    device = resolve_device(request.config.device).type
    with _initialization_guard(device):
        seed_everything(request.config.seed, device=device)
        prepared = _prepare(request, device)
        metadata, target = prepared.metadata, prepared.experiment_dir
        limit = request.config.max_epochs if until_epoch is None else until_epoch
        if prepared.completed_epochs is not None and limit < prepared.completed_epochs:
            raise ValueError("until_epoch precedes the persisted progress.")
        model = optimizer = None
        if not request.resume:
            target = create_experiment_directory(target.parent, metadata.experiment_id)
            metadata.save(target / "experiment_metadata.json")
            for filename, config in (("model_config.json", metadata.model_config), ("training_config.json", metadata.training_config)):
                with (target / filename).open("x", encoding="utf-8", newline="\n") as stream:
                    stream.write(config.to_json())
            write_experiment_manifest(target, _STATIC_FILES)
        manager = CheckpointManager(target)
        if not request.resume:
            model = CharacterTransformerClassifier(metadata.model_config).to(device)
            optimizer = build_optimizer(model, metadata.training_config.optimizer)
    args = dict(metadata=metadata, artifact_root=prepared.artifact_root, manager=manager,
                generators=prepared.generators, device=device)
    if request.resume:
        boundary = min(limit, prepared.completed_epochs + 1)
        result, model, optimizer = resume_training(
            prepared.training_loader, prepared.validation_loader, until_epoch=boundary, **args,
        )
        if result.completed_epochs > prepared.completed_epochs:
            _report(prepared, result, progress)
        else:
            _publish_summary(prepared, result)
    else:
        result = fit(model, prepared.training_loader, prepared.validation_loader, optimizer,
                     until_epoch=1, **args)
        _report(prepared, result, progress)
    while result.status == "running" and result.completed_epochs < limit:
        result = fit(model, prepared.training_loader, prepared.validation_loader, optimizer,
                     state=result.state, until_epoch=result.completed_epochs + 1, **args)
        _report(prepared, result, progress)
    return TrainingResult(target, metadata, result)


def recover_training_pipeline(request: TrainingRequest) -> RecoveryResult:
    """Explicitly promote a verified fallback generation without training."""
    if type(request) is not TrainingRequest or type(request.config) is not TrainingConfig or not request.resume:
        raise ValueError("Recovery requires an explicit resume request.")
    with _validation_runtime(request.config) as device:
        prepared = _prepare(request, device, load_active=False)
        manager = CheckpointManager(prepared.experiment_dir)
        options = dict(expected_metadata=prepared.metadata, artifact_root=prepared.artifact_root, device=device)
        reason = manager.recover(**options)
        loaded = load_checkpoint(manager, **options)
        result = FitResult(loaded.state, loaded.manifest.latest, loaded.manifest.best)
        _publish_summary(prepared, result)
        return RecoveryResult(prepared.metadata.experiment_id, prepared.experiment_dir,
                              loaded.generation.generation, loaded.generation.epoch, reason)
