"""Epoch-boundary orchestration for the reference training protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from language_identification.data.dataloaders import LanguageIdentificationCollator
from language_identification.data.dataset import LanguageIdentificationDataset
from language_identification.data.manifests import (
    ExperimentScope, ManifestKind, _join_development, load_manifest,
)
from language_identification.data.wili import WiliSample, load_wili_partition
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash
from language_identification.preprocessing.tokenizer import CharacterLevelTokenizer
from language_identification.preprocessing.vocabulary import CharacterVocabulary
from language_identification.training.checkpoints import (
    CheckpointGeneration, CheckpointManager, _check_runtime, _copy_cpu, _parameter_names, load_checkpoint,
    restore_checkpoint, save_checkpoint,
)
from language_identification.training.engine import build_criterion, build_optimizer, train_one_epoch, validate_one_epoch
from language_identification.training.experiments import ExperimentMetadata, _artifact_path
from language_identification.training.reproducibility import _named_generators, capture_random_state
from language_identification.training.state import TrainingState


def _equal(left: object, right: object) -> bool:
    if isinstance(left, Tensor) and isinstance(right, Tensor):
        return left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if type(left) in (tuple, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


class TrainingRunError(RuntimeError):
    """A run failed; in-memory updates may require checkpoint restoration."""

    def __init__(self, operation: str, last_published_epoch: int, cause: BaseException) -> None:
        self.operation = operation
        self.last_published_epoch = last_published_epoch
        self.interrupted = isinstance(cause, KeyboardInterrupt)
        super().__init__(f"{operation} failed; last verified published epoch={last_published_epoch}: {cause}. "
                         "Restore the latest checkpoint before continuing if memory was modified.")


@dataclass(frozen=True, slots=True)
class FitResult:
    """Published training progress and explicit latest/best references."""

    state: TrainingState
    latest: CheckpointGeneration | None
    best: CheckpointGeneration | None

    @property
    def completed_epochs(self) -> int:
        return self.state.completed_epochs

    @property
    def global_step(self) -> int:
        return self.state.global_step

    @property
    def best_epoch(self) -> int | None:
        return self.state.best_epoch

    @property
    def best_validation_macro_f1(self) -> float | None:
        return self.state.best_metric

    @property
    def status(self) -> str:
        return self.state.status

    @property
    def stop_reason(self) -> str | None:
        return self.state.stop_reason


def _check_loaders(
    training: DataLoader, validation: DataLoader, metadata: ExperimentMetadata,
    artifact_root: Path | str, generators: Mapping,
) -> dict:
    """Bind the supported loader protocol to verified source and split artifacts."""
    config = metadata.training_config
    metadata.verify_artifacts(artifact_root)
    artifacts = dict(metadata.artifacts)
    if not {"dataset_train_text", "dataset_train_labels"} <= artifacts.keys():
        raise ValueError("Loader verification requires training source fingerprints.")
    paths = {role: _artifact_path(artifact_root, item.path, must_exist=True)
             for role, item in artifacts.items()
             if role in {"dataset_train_text", "dataset_train_labels", "split_train_validation",
                         "vocabulary", "label_encoder"}}
    text, labels = paths["dataset_train_text"], paths["dataset_train_labels"]
    if text.name != "x_train.txt" or labels.name != "y_train.txt" or text.parent != labels.parent:
        raise ValueError("Loader verification requires the paired training source files.")
    vocabulary = CharacterVocabulary.load(paths["vocabulary"])
    encoder = LanguageLabelEncoder.load(paths["label_encoder"])
    scope = ExperimentScope(metadata.scope)
    kind = (ManifestKind.PILOT_TRAIN_VALIDATION if scope is ExperimentScope.PILOT
            else ManifestKind.FULL_TRAIN_VALIDATION)
    manifest = load_manifest(paths["split_train_validation"], kind)
    source = load_wili_partition(text.parent, "train")
    subsets = _join_development(manifest, source, scope=scope,
                                expected_pilot_labels=set(encoder.id_to_label))
    named = _named_generators(generators)
    if set(named) != {"training", "validation"}:
        raise ValueError("Exactly the named training and validation generators are required.")
    for (name, loader), subset in zip((("training", training), ("validation", validation)), subsets, strict=True):
        if type(loader) is not DataLoader or loader.generator is None or named.get(name) is not loader.generator:
            raise ValueError(f"{name} must use its named DataLoader generator.")
        if (loader.num_workers != 0 or config.num_workers != 0 or loader.persistent_workers
                or loader.batch_size != config.batch_size or loader.pin_memory != config.pin_memory
                or loader.drop_last or loader.timeout != 0 or loader.worker_init_fn is not None
                or loader.multiprocessing_context is not None or loader.prefetch_factor is not None
                or getattr(loader, "pin_memory_device", "") or not getattr(loader, "in_order", True)):
            raise ValueError("Reference resume requires matching loader settings and num_workers=0.")
        dataset = loader.dataset
        if (type(dataset) is not LanguageIdentificationDataset or type(dataset.tokenizer) is not CharacterLevelTokenizer
                or type(dataset.tokenizer.vocabulary) is not CharacterVocabulary
                or type(dataset.label_encoder) is not LanguageLabelEncoder
                or dataset.tokenizer.vocabulary != vocabulary or dataset.label_encoder != encoder):
            raise ValueError(f"{name} dataset or preprocessing mapping differs from the experiment.")
        expected = tuple(item.sample for item in subset.samples)
        if (any(type(sample) is not WiliSample for sample in dataset.samples) or dataset.samples != expected
                or any(compute_normalized_hash(item.sample.text) != item.normalized_hash for item in subset.samples)):
            raise ValueError(f"{name} dataset content or ordered membership differs from the experiment.")
        collator = loader.collate_fn
        if (type(collator) is not LanguageIdentificationCollator or collator.vocab_size != len(vocabulary)
                or collator.num_classes != encoder.num_classes or collator.max_length != metadata.model_config.max_length):
            raise ValueError(f"{name} collator differs from the experiment.")
        sampler, batches = loader.sampler, loader.batch_sampler
        if (type(batches) is not BatchSampler or batches.sampler is not sampler
                or batches.batch_size != config.batch_size or batches.drop_last):
            raise ValueError(f"{name} batch sampler differs from the reference protocol.")
        if name == "training":
            if (type(sampler) is not RandomSampler or sampler.data_source is not dataset or sampler.replacement
                    or sampler._num_samples is not None or sampler.generator is not loader.generator):
                raise ValueError("Training requires the reference shuffled sampler and its named generator.")
        elif type(sampler) is not SequentialSampler or sampler.data_source is not dataset:
            raise ValueError("Validation requires the reference sequential sampler.")
    if training.generator is validation.generator:
        raise ValueError("Training and validation require distinct generators.")
    return named


def fit(
    model: nn.Module, training_loader: DataLoader, validation_loader: DataLoader,
    optimizer: torch.optim.AdamW, *, metadata: ExperimentMetadata, artifact_root: Path | str,
    manager: CheckpointManager, generators: Mapping[str, torch.Generator], device: str | torch.device,
    state: TrainingState | None = None, until_epoch: int | None = None,
) -> FitResult:
    """Train and publish complete epochs. An optional boundary pauses an active run.

    To continue, restore the latest checkpoint and pass its fresh objects and
    state. No best model is loaded. A completed experiment performs no work.
    """
    selected = _check_runtime(metadata, device)
    if getattr(model, "config", None) != metadata.model_config:
        raise ValueError("Model configuration differs from the experiment.")
    named = _check_loaders(training_loader, validation_loader, metadata, artifact_root, generators)
    _parameter_names(model, optimizer)
    expected_groups = build_optimizer(model, metadata.training_config.optimizer).state_dict()["param_groups"]
    if optimizer.state_dict()["param_groups"] != expected_groups:
        raise ValueError("Optimizer configuration differs from the experiment.")
    manifest = None
    if state is None:
        if (manager.root / "checkpoint_manifest.json").exists() or (
            manager.root / "checkpoint_manifest.previous.json"
        ).exists():
            raise ValueError("An existing run requires explicit latest checkpoint restoration.")
        state = TrainingState(metadata.experiment_id, metadata.training_config)
    else:
        if state.experiment_id != metadata.experiment_id or state.config != metadata.training_config:
            raise ValueError("Training state differs from the experiment.")
        if state.completed_epochs:
            loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=artifact_root, device=selected)
            manifest = loaded.manifest
            if (state != loaded.state or not _equal(_copy_cpu(dict(model.state_dict())), loaded.payload["model_state"])
                    or not _equal(_copy_cpu(optimizer.state_dict()), loaded.payload["optimizer_state"])
                    or not _equal(capture_random_state(device=selected, generators=named), loaded.payload["random_state"])):
                raise ValueError("Model, optimizer, state, or RNG differs from the latest checkpoint.")
        elif (manager.root / "checkpoint_manifest.json").exists():
            raise ValueError("An empty state cannot replace a published run.")
    if until_epoch is None:
        until_epoch = metadata.training_config.max_epochs
    if type(until_epoch) is not int or not state.completed_epochs <= until_epoch <= metadata.training_config.max_epochs:
        raise ValueError("until_epoch must be a permitted absolute epoch boundary.")
    criterion = build_criterion()
    while state.status == "running" and state.completed_epochs < until_epoch:
        operation = "training"
        try:
            training = train_one_epoch(model, training_loader, optimizer, criterion, device=selected,
                                       num_classes=metadata.model_config.num_classes, global_step=state.global_step)
            operation = "validation"
            validation = validate_one_epoch(model, validation_loader, criterion, device=selected,
                                            num_classes=metadata.model_config.num_classes, global_step=training.global_step)
            operation = "record epoch"
            candidate = state.append(training, validation, learning_rate=metadata.training_config.optimizer.learning_rate)
            operation = "checkpoint publication"
            published = save_checkpoint(manager, model=model, optimizer=optimizer, state=candidate, metadata=metadata,
                                        artifact_root=artifact_root, generators=named)
            manifest, state = published, candidate
        except (Exception, KeyboardInterrupt) as exc:
            last = state.completed_epochs
            try:
                verified, _ = manager._select(allow_recovery=False, expected_metadata=metadata,
                                               artifact_root=artifact_root, device=selected)
                last = verified.latest.epoch
            except Exception:
                pass
            raise TrainingRunError(operation, last, exc) from exc
    return FitResult(state, manifest.latest if manifest else None, manifest.best if manifest else None)


def resume_training(
    training_loader: DataLoader, validation_loader: DataLoader, *, metadata: ExperimentMetadata,
    artifact_root: Path | str, manager: CheckpointManager, generators: Mapping[str, torch.Generator],
    device: str | torch.device, until_epoch: int | None = None,
) -> tuple[FitResult, nn.Module, torch.optim.AdamW]:
    """Restore latest into fresh objects before creating any loader iterator."""
    _check_loaders(training_loader, validation_loader, metadata, artifact_root, generators)
    loaded = load_checkpoint(manager, expected_metadata=metadata, artifact_root=artifact_root, device=device)
    restored = restore_checkpoint(loaded, expected_metadata=metadata, artifact_root=artifact_root,
                                  generators=generators, device=device)
    result = fit(restored.model, training_loader, validation_loader, restored.optimizer, metadata=metadata,
                 artifact_root=artifact_root, manager=manager, generators=generators, device=device,
                 state=restored.state, until_epoch=until_epoch)
    return result, restored.model, restored.optimizer
