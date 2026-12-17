"""Verified, epoch-boundary checkpoints for a single training writer.

Each generation is immutable. A single atomic manifest replacement publishes
the latest and best references together. Local rename is atomic within one
filesystem. File fsync and directory fsync where supported improve durability.
Mounted cloud filesystems may provide weaker guarantees. Verify checksums after
transfer and retain the previous generation. SHA-256 detects changes and does
not authenticate the source. Load only checkpoints from trusted sources.
"""

from __future__ import annotations

import os
import re
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, Self

import torch
from torch import Tensor, nn

from language_identification.models.classifier import CharacterTransformerClassifier
from language_identification.training.engine import _check_optimizer, build_optimizer
from language_identification.training.experiments import (
    ArtifactFingerprint, ExperimentMetadata, _artifact_path, _collect_runtime, _fields,
    _json_text, _parse_json, fingerprint_file,
)
from language_identification.training.reproducibility import (
    RandomState, _byte_state, _execution_device, _named_generators, _numpy_state,
    _validate_cpu_state, _validate_python_state, capture_random_state, restore_random_state,
)
from language_identification.training.state import TrainingState

_GENERATION = re.compile(r"[0-9a-f]{32}\Z")
_DATASET_ROLES = {"dataset_train_text", "dataset_train_labels"}


def _copy_cpu(value: object) -> object:
    """Copy only the primitive containers and tensors supported by weights_only."""
    if isinstance(value, Tensor):
        return value.detach().to(device="cpu", copy=True)
    if type(value) is dict:
        if any(type(key) not in (str, int) for key in value):
            raise TypeError("Unsupported checkpoint dictionary key.")
        return {key: _copy_cpu(item) for key, item in value.items()}
    if type(value) in (tuple, list):
        return type(value)(_copy_cpu(item) for item in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}.")


def _metadata_matches(actual: ExperimentMetadata, expected: ExperimentMetadata) -> None:
    # Creation time is descriptive and can differ when metadata is reconstructed.
    left, right = _parse_json(actual.to_json()), _parse_json(expected.to_json())
    left.pop("created_utc")
    right.pop("created_utc")
    if left != right:
        differing = sorted(key for key in left if left[key] != right[key])
        raise ValueError(f"Checkpoint experiment metadata mismatch: {differing}.")


def _finite_tensor(value: object, name: str) -> Tensor:
    if (not isinstance(value, Tensor) or value.device.type != "cpu" or value.layout != torch.strided
            or value.is_complex() or not bool(torch.isfinite(value).all())):
        raise ValueError(f"Invalid or non-finite CPU tensor: {name}.")
    return value


def _parameter_names(model: nn.Module, optimizer: torch.optim.AdamW) -> list[list[str]]:
    _check_optimizer(model, optimizer)
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]


def _validate_model_optimizer(
    payload: dict, model: nn.Module, optimizer: torch.optim.AdamW, global_step: int,
) -> None:
    expected = model.state_dict()
    saved = payload["model_state"]
    if type(saved) is not dict or set(saved) != set(expected):
        raise ValueError("Model state keys do not match.")
    for name, reference in expected.items():
        tensor = _finite_tensor(saved[name], name)
        if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
            raise ValueError(f"Model tensor shape or dtype mismatch: {name}.")
    names = _parameter_names(model, optimizer)
    if payload["optimizer_parameter_names"] != names:
        raise ValueError("Optimizer parameter association does not match.")
    opt = _fields(payload["optimizer_state"], {"state", "param_groups"}, context="optimizer state")
    fresh_groups = optimizer.state_dict()["param_groups"]
    groups = opt["param_groups"]
    if type(groups) is not list or len(groups) != len(fresh_groups):
        raise ValueError("Optimizer parameter groups do not match.")
    parameters = dict(model.named_parameters())
    ids = []
    for group, fresh, group_names in zip(groups, fresh_groups, names, strict=True):
        if type(group) is not dict or group != fresh:
            raise ValueError("Optimizer group configuration or parameter IDs do not match.")
        ids.extend(zip(group["params"], group_names, strict=True))
    states = opt["state"]
    if type(states) is not dict or set(states) != {index for index, _ in ids}:
        raise ValueError("Optimizer state must cover every trainable parameter.")
    for index, name in ids:
        entry = _fields(states[index], {"step", "exp_avg", "exp_avg_sq"}, context="AdamW parameter state")
        step = _finite_tensor(entry["step"], f"{name}.step")
        if step.ndim != 0 or step.dtype != torch.float32 or step.item() != global_step:
            raise ValueError(f"Optimizer step mismatch for {name}.")
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = _finite_tensor(entry[key], f"{name}.{key}")
            parameter = parameters[name]
            if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
                raise ValueError(f"Optimizer moment shape or dtype mismatch: {name}.{key}.")
            if key == "exp_avg_sq" and bool((tensor < 0).any()):
                raise ValueError(f"Negative AdamW second moment: {name}.")


def _validate_rng(state: object, device: str) -> None:
    data = _fields(state, {"schema_version", "device", "python", "numpy", "torch_cpu",
                           "torch_cuda", "generators"}, context="random state")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1 or data["device"] != device:
        raise ValueError("Random state schema or device mismatch.")
    _validate_python_state(data["python"])
    _numpy_state(data["numpy"])
    _validate_cpu_state(data["torch_cpu"], name="torch_cpu")
    generators = data["generators"]
    if (type(generators) is not dict or not {"training", "validation"} <= set(generators)
            or any(type(k) is not str or not k for k in generators)):
        raise ValueError("Invalid named generator states.")
    for name, value in generators.items():
        _validate_cpu_state(value, name=f"generator {name}")
    cuda = data["torch_cuda"]
    if device == "cpu" and cuda is not None:
        raise ValueError("CPU checkpoints cannot contain CUDA RNG states.")
    if device == "cuda":
        if type(cuda) is not list or not cuda:
            raise ValueError("CUDA checkpoints require CUDA RNG states.")
        for value in cuda:
            _byte_state(value, name="CUDA RNG state")


def _check_runtime(metadata: ExperimentMetadata, device: str | torch.device) -> str:
    selected = _execution_device(device)
    runtime = _collect_runtime(selected)
    if selected != metadata.runtime.resolved_device or runtime != metadata.runtime:
        raise ValueError("Resume device or runtime does not match the recorded environment.")
    if (not runtime.deterministic_algorithms or runtime.deterministic_warn_only
            or not runtime.cudnn_deterministic or runtime.cudnn_benchmark):
        raise ValueError("Reference training requires strict deterministic runtime settings.")
    if selected == "cuda" and runtime.cublas_workspace_config not in (":4096:8", ":16:8"):
        raise ValueError("Deterministic CUDA requires a supported CUBLAS_WORKSPACE_CONFIG before initialization.")
    return selected


def validate_checkpoint(
    payload: object, *, expected_metadata: ExperimentMetadata, artifact_root: Path | str,
    device: str | torch.device | None = None,
) -> tuple[ExperimentMetadata, TrainingState]:
    """Validate a CPU-mapped payload. An explicit device also checks live runtime.

    The training source fingerprints are required. Optional test source
    fingerprints, when declared, are verified like every other artifact.
    The artifact root must contain all listed files, including the test manifest.
    """
    return _validate_checkpoint(payload, expected_metadata=expected_metadata, artifact_root=artifact_root,
                                device=device, verify_artifacts=True)


def _validate_checkpoint(
    payload: object, *, expected_metadata: ExperimentMetadata, artifact_root: Path | str,
    device: str | torch.device | None, verify_artifacts: bool,
) -> tuple[ExperimentMetadata, TrainingState]:
    data = _fields(payload, {"schema_version", "metadata_json", "state_json", "model_state",
                             "optimizer_state", "optimizer_parameter_names", "random_state"},
                   context="checkpoint")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported checkpoint schema.")
    metadata = ExperimentMetadata.from_json(data["metadata_json"])
    _metadata_matches(metadata, expected_metadata)
    if not _DATASET_ROLES <= set(dict(metadata.artifacts)):
        raise ValueError("Checkpoint metadata must include the training dataset source fingerprints.")
    if verify_artifacts:
        metadata.verify_artifacts(artifact_root)
    state = TrainingState.from_json(data["state_json"])
    if (state.experiment_id != metadata.experiment_id or state.config != metadata.training_config
            or not state.completed_epochs):
        raise ValueError("Checkpoint training state does not match the experiment.")
    selected = metadata.runtime.resolved_device
    if device is not None:
        _check_runtime(metadata, device)
    _validate_rng(data["random_state"], selected)
    if selected == "cuda" and len(data["random_state"]["torch_cuda"]) != metadata.runtime.cuda_device_count:
        raise ValueError("CUDA RNG state count does not match recorded devices.")
    # Construct only on CPU and preserve the global CPU RNG during inspection.
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("The reference protocol requires the default float32 dtype.")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        reference = CharacterTransformerClassifier(metadata.model_config)
    optimizer = build_optimizer(reference, metadata.training_config.optimizer)
    _validate_model_optimizer(data, reference, optimizer, state.global_step)
    return metadata, state


@dataclass(frozen=True, slots=True)
class CheckpointGeneration:
    """An immutable training generation and its verified file fingerprint."""

    generation: str
    epoch: int
    kind: str
    artifact: ArtifactFingerprint

    def __post_init__(self) -> None:
        if type(self.generation) is not str or not _GENERATION.fullmatch(self.generation):
            raise ValueError("Invalid checkpoint generation identifier.")
        if type(self.epoch) is not int or self.epoch < 1 or self.kind != "training":
            raise ValueError("Invalid checkpoint epoch or type.")
        if type(self.artifact) is not ArtifactFingerprint or self.artifact.path != f"generations/{self.generation}.pt":
            raise ValueError("Invalid checkpoint generation path.")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        data = _fields(value, {"generation", "epoch", "kind", "artifact"}, context="generation")
        return cls(data["generation"], data["epoch"], data["kind"], ArtifactFingerprint.from_dict(data["artifact"]))


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    """One published snapshot of the latest, best, and previous generations."""

    latest: CheckpointGeneration
    best: CheckpointGeneration
    previous: CheckpointGeneration | None = None
    previous_best: CheckpointGeneration | None = None
    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if type(self.latest) is not CheckpointGeneration or type(self.best) is not CheckpointGeneration:
            raise TypeError("Latest and best generations are required.")
        if self.best.epoch > self.latest.epoch or (
            self.best.epoch == self.latest.epoch and self.best != self.latest
        ):
            raise ValueError("Invalid best generation reference.")
        if (self.previous is None) != (self.previous_best is None):
            raise ValueError("Previous generation and its best must be provided together.")
        if self.previous is not None and (
            type(self.previous) is not CheckpointGeneration or type(self.previous_best) is not CheckpointGeneration
            or self.previous.epoch != self.latest.epoch - 1 or self.previous_best.epoch > self.previous.epoch
        ):
            raise ValueError("Invalid previous generation references.")

    def to_json(self) -> str:
        return _json_text({"schema_version": self.SCHEMA_VERSION, **asdict(self)})

    @classmethod
    def from_json(cls, text: str) -> Self:
        data = _fields(_parse_json(text), {"schema_version", "latest", "best", "previous", "previous_best"},
                       context="checkpoint manifest")
        if type(data["schema_version"]) is not int or data["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint manifest schema.")
        return cls(CheckpointGeneration.from_dict(data["latest"]), CheckpointGeneration.from_dict(data["best"]),
                   CheckpointGeneration.from_dict(data["previous"]) if data["previous"] is not None else None,
                   CheckpointGeneration.from_dict(data["previous_best"]) if data["previous_best"] is not None else None)


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """A verified checkpoint with explicit recovery information."""

    payload: dict
    metadata: ExperimentMetadata
    state: TrainingState
    manifest: CheckpointManifest
    generation: CheckpointGeneration
    role: str
    recovery_reason: str | None = None


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _atomic_text(path: Path, text: str) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


class CheckpointManager:
    """Manage a configurable experiment directory. Use one writer per directory.

    Unreferenced temporary files and generations are ignored after interruption.
    Recovery is opt-in and publication after recovery requires explicit promotion.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        _artifact_path(self.root, "generations", must_exist=False).mkdir(exist_ok=True)

    def _read_manifest(self, name: str = "checkpoint_manifest.json") -> CheckpointManifest:
        path = _artifact_path(self.root, name, must_exist=True)
        return CheckpointManifest.from_json(path.read_text(encoding="utf-8"))

    def _snapshot_for(self, latest: CheckpointGeneration, best: CheckpointGeneration) -> CheckpointManifest:
        """Read a snapshot only for a generation already referenced by a published manifest."""
        fallback = CheckpointManifest(latest, best)
        try:
            snapshot = self._read_manifest(f"generations/{latest.generation}.manifest.json")
            if snapshot.latest == latest and snapshot.best == best:
                return snapshot
        except (OSError, ValueError, TypeError):
            pass
        return fallback

    def _read_generation(
        self, ref: CheckpointGeneration, *, expected_metadata: ExperimentMetadata,
        artifact_root: Path | str, device: str | torch.device | None, verify_artifacts: bool = True,
    ) -> tuple[dict, ExperimentMetadata, TrainingState]:
        actual = fingerprint_file(self.root, ref.artifact.path)
        if actual != ref.artifact:
            raise ValueError(f"Checkpoint size or SHA-256 mismatch: {ref.artifact.path}.")
        path = _artifact_path(self.root, ref.artifact.path, must_exist=True)
        # Always inspect on CPU. Never retry with weights_only=False.
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata, state = _validate_checkpoint(payload, expected_metadata=expected_metadata,
                                               artifact_root=artifact_root, device=device,
                                               verify_artifacts=verify_artifacts)
        if state.completed_epochs != ref.epoch:
            raise ValueError("Checkpoint epoch does not match the manifest.")
        return payload, metadata, state

    def _verify_manifest(self, manifest: CheckpointManifest, *, verify_artifacts: bool = True, **kwargs: object) -> tuple:
        latest = self._read_generation(manifest.latest, verify_artifacts=verify_artifacts, **kwargs)
        best = (latest if manifest.best == manifest.latest
                else self._read_generation(manifest.best, verify_artifacts=False, **kwargs))
        if latest[2].best_epoch != manifest.best.epoch or best[2].best_epoch != manifest.best.epoch:
            raise ValueError("Best checkpoint does not match the latest history.")
        if latest[2].history.records[:manifest.best.epoch] != best[2].history.records:
            raise ValueError("Best checkpoint history differs from the latest generation.")
        return latest, best

    def _select(self, *, allow_recovery: bool, **kwargs: object) -> tuple[CheckpointManifest, str | None]:
        manifest = None
        try:
            manifest = self._read_manifest()
            self._verify_manifest(manifest, **kwargs)
            return manifest, None
        except Exception as exc:
            if not allow_recovery:
                raise ValueError(f"Active checkpoint is unavailable or invalid: {exc}") from exc
            reason = f"Active checkpoint is unavailable or invalid: {exc}"
        backup = None
        try:
            backup = self._read_manifest("checkpoint_manifest.previous.json")
        except Exception:
            pass
        candidates = []
        if manifest is None and backup is not None:
            candidate = backup
        elif manifest is not None and manifest.previous is not None:
            candidate = self._snapshot_for(manifest.previous, manifest.previous_best)
            if (candidate.previous is None and backup is not None and backup.latest == manifest.previous
                    and backup.best == manifest.previous_best and backup.previous is not None):
                candidate = backup
        elif manifest is not None:
            # A recovered manifest may omit an invalid predecessor. Its original
            # published snapshot can still lead to older, independently verified generations.
            snapshot = self._snapshot_for(manifest.latest, manifest.best)
            candidate = (self._snapshot_for(snapshot.previous, snapshot.previous_best)
                         if snapshot.previous is not None else None)
        else:
            candidate = None
        seen = set()
        while candidate is not None and candidate.latest.generation not in seen:
            seen.add(candidate.latest.generation)
            candidates.append(candidate)
            if candidate.previous is None:
                candidate = self._snapshot_for(candidate.latest, candidate.best)
                if candidate.previous is None:
                    break
            try:
                candidate = self._snapshot_for(candidate.previous, candidate.previous_best)
            except (TypeError, ValueError):
                # An invalid older reference cannot be followed. Candidates
                # already collected still require independent verification.
                break
        failures = []
        for candidate in candidates:
            try:
                latest, _ = self._verify_manifest(candidate, **kwargs)
                if candidate.previous is not None:
                    try:
                        _, _, previous = self._read_generation(candidate.previous, **kwargs)
                    except Exception:
                        # The candidate is independently valid. Do not mark an
                        # unavailable or invalid predecessor as verified.
                        candidate = CheckpointManifest(candidate.latest, candidate.best)
                    else:
                        if latest[2].history.records[:-1] != previous.history.records:
                            raise ValueError("Recovered generation history does not extend its predecessor.")
                        try:
                            predecessor = CheckpointManifest(candidate.previous, candidate.previous_best)
                            self._verify_manifest(predecessor, **kwargs)
                        except Exception:
                            # The predecessor's required best is invalid even
                            # though its latest checkpoint and history are valid.
                            candidate = CheckpointManifest(candidate.latest, candidate.best)
                return candidate, reason
            except Exception as exc:
                failures.append(str(exc))
        raise ValueError(f"No valid checkpoint generation. {reason} Recovery errors: {failures}.")

    def recover(self, *, expected_metadata: ExperimentMetadata, artifact_root: Path | str,
                device: str | torch.device | None = None) -> str | None:
        """Explicitly promote a verified fallback. Return the recovery reason."""
        manifest, reason = self._select(allow_recovery=True, expected_metadata=expected_metadata,
                                        artifact_root=artifact_root, device=device)
        if reason is not None:
            _atomic_text(self.root / "checkpoint_manifest.json", manifest.to_json())
            previous = (self._snapshot_for(manifest.previous, manifest.previous_best)
                        if manifest.previous is not None else manifest)
            _atomic_text(self.root / "checkpoint_manifest.previous.json", previous.to_json())
        return reason


def load_checkpoint(
    manager: CheckpointManager, *, expected_metadata: ExperimentMetadata, artifact_root: Path | str,
    role: str = "latest", allow_recovery: bool = False, device: str | torch.device | None = None,
) -> LoadedCheckpoint:
    """Load latest for resume or best for explicit model selection, on CPU."""
    if role not in ("latest", "best"):
        raise ValueError("Checkpoint role must be latest or best.")
    options = dict(expected_metadata=expected_metadata, artifact_root=artifact_root, device=device)
    manifest, reason = manager._select(allow_recovery=allow_recovery, **options)
    ref = manifest.latest if role == "latest" else manifest.best
    payload, metadata, state = manager._read_generation(ref, verify_artifacts=False, **options)
    return LoadedCheckpoint(payload, metadata, state, manifest, ref, role, reason)


def save_checkpoint(
    manager: CheckpointManager, *, model: nn.Module, optimizer: torch.optim.AdamW,
    state: TrainingState, metadata: ExperimentMetadata, artifact_root: Path | str,
    generators: Mapping[str, torch.Generator],
) -> CheckpointManifest:
    """Publish one completed epoch. Never replace a referenced generation."""
    if getattr(model, "config", None) != metadata.model_config or state.config != metadata.training_config:
        raise ValueError("Model or training configuration does not match metadata.")
    if state.experiment_id != metadata.experiment_id or not state.completed_epochs:
        raise ValueError("Only completed epochs of this experiment can be saved.")
    device = metadata.runtime.resolved_device
    _check_runtime(metadata, device)
    named = _named_generators(generators)
    # Nonpersistent positional buffers are reconstructed from the configuration.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        reference = CharacterTransformerClassifier(metadata.model_config)
    actual_buffers, expected_buffers = dict(model.named_buffers()), dict(reference.named_buffers())
    if actual_buffers.keys() != expected_buffers.keys() or any(
        actual_buffers[name].dtype != expected.dtype or not torch.equal(actual_buffers[name].cpu(), expected)
        for name, expected in expected_buffers.items()
    ):
        raise ValueError("Model buffers differ from the reconstructible reference configuration.")
    payload = {
        "schema_version": 1, "metadata_json": metadata.to_json(), "state_json": state.to_json(),
        "model_state": _copy_cpu(dict(model.state_dict())),
        "optimizer_state": _copy_cpu(optimizer.state_dict()),
        "optimizer_parameter_names": _parameter_names(model, optimizer),
        "random_state": capture_random_state(device=device, generators=named),
    }
    validate_checkpoint(payload, expected_metadata=metadata, artifact_root=artifact_root, device=device)
    active = manager.root / "checkpoint_manifest.json"
    prior = None
    if active.exists():
        prior, _ = manager._select(allow_recovery=False, expected_metadata=metadata,
                                   artifact_root=artifact_root, device=device, verify_artifacts=False)
        _, _, previous_state = manager._read_generation(prior.latest, expected_metadata=metadata,
                                                       artifact_root=artifact_root, device=device,
                                                       verify_artifacts=False)
        if (state.completed_epochs != previous_state.completed_epochs + 1
                or state.history.records[:-1] != previous_state.history.records):
            raise ValueError("New checkpoint must extend the published history by one epoch.")
    elif (manager.root / "checkpoint_manifest.previous.json").exists():
        raise ValueError("The active manifest is missing. Recover the previous generation explicitly.")
    elif state.completed_epochs != 1:
        raise ValueError("The first published generation must be epoch one.")
    generation = uuid.uuid4().hex
    relative = f"generations/{generation}.pt"
    destination = _artifact_path(manager.root, relative, must_exist=False)
    if destination.exists():
        raise FileExistsError("Checkpoint generation already exists.")
    descriptor, name = tempfile.mkstemp(prefix=".pending-", dir=destination.parent)
    temporary = Path(name)
    temporary_relative = temporary.relative_to(manager.root).as_posix()
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        fingerprint = fingerprint_file(manager.root, temporary_relative)
        checked = torch.load(temporary, map_location="cpu", weights_only=True)
        _validate_checkpoint(checked, expected_metadata=metadata, artifact_root=artifact_root,
                             device=device, verify_artifacts=False)
        os.replace(temporary, destination)
        _sync_directory(destination.parent)
        published = fingerprint_file(manager.root, relative)
        if (published.size_bytes, published.sha256) != (fingerprint.size_bytes, fingerprint.sha256):
            raise ValueError("Published checkpoint checksum differs from the temporary file.")
        latest = CheckpointGeneration(generation, state.completed_epochs, "training", published)
        best = latest if state.best_epoch == state.completed_epochs else prior.best
        manifest = CheckpointManifest(latest, best, prior.latest if prior else None, prior.best if prior else None)
        manager._verify_manifest(manifest, expected_metadata=metadata, artifact_root=artifact_root,
                                 device=device, verify_artifacts=False)
        # A snapshot is reachable only through a published manifest reference.
        # Interrupted publication can leave an orphan, which recovery never scans.
        snapshot = _artifact_path(manager.root, f"generations/{generation}.manifest.json", must_exist=False)
        if snapshot.exists():
            raise FileExistsError("Checkpoint generation manifest already exists.")
        _atomic_text(snapshot, manifest.to_json())
        if prior is not None:
            _atomic_text(manager.root / "checkpoint_manifest.previous.json", prior.to_json())
        _atomic_text(active, manifest.to_json())
        return manifest
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class RestoredTraining:
    """Fresh model and optimizer with the latest saved progress."""

    model: CharacterTransformerClassifier
    optimizer: torch.optim.AdamW
    state: TrainingState


def restore_checkpoint(
    loaded: LoadedCheckpoint, *, expected_metadata: ExperimentMetadata, artifact_root: Path | str,
    generators: Mapping[str, torch.Generator], device: str | torch.device,
) -> RestoredTraining:
    """Restore into fresh objects and apply RNG states after initialization.

    A best checkpoint is never implicitly used for resume. Recovered checkpoints
    must first be explicitly promoted with CheckpointManager.recover().
    """
    if loaded.recovery_reason is not None:
        raise ValueError("Promote the recovered generation explicitly before resuming.")
    if loaded.role != "latest" or loaded.generation != loaded.manifest.latest:
        raise ValueError("Resume requires the latest checkpoint.")
    metadata, state = validate_checkpoint(loaded.payload, expected_metadata=expected_metadata,
                                         artifact_root=artifact_root, device=device)
    named = _named_generators(generators)
    selected = _execution_device(device)
    backup = capture_random_state(device=selected, generators=named)
    try:
        with torch.device("cpu"):
            model = CharacterTransformerClassifier(metadata.model_config)
        model = model.to(selected)
        optimizer = build_optimizer(model, metadata.training_config.optimizer)
        model.load_state_dict(loaded.payload["model_state"], strict=True)
        optimizer.load_state_dict(loaded.payload["optimizer_state"])
        for parameter, values in optimizer.state.items():
            for key in ("exp_avg", "exp_avg_sq"):
                if values[key].device != parameter.device:
                    raise ValueError(f"Optimizer {key} is on the wrong device.")
        restore_random_state(loaded.payload["random_state"], device=selected, generators=named)
    except Exception:
        restore_random_state(backup, device=selected, generators=named)
        raise
    return RestoredTraining(model, optimizer, state)
