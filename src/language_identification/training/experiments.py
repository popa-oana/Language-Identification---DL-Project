"""Experiment identity, runtime provenance, and artifact integrity inventories."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import ClassVar, Self

import numpy as np
import torch

from language_identification.data.manifests import ExperimentScope
from language_identification.models.config import TransformerConfig
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.vocabulary import CharacterVocabulary
from language_identification.training.config import TrainingConfig
from language_identification.training.reproducibility import _execution_device


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_SLUG = re.compile(r"[a-z][a-z0-9]*\Z")
_ROLE = re.compile(r"[a-z][a-z0-9_]*\Z")
_ID = re.compile(
    r"([a-z][a-z0-9]*)_(pilot|full)_([a-z][a-z0-9]*)_seed([0-9]+)_run([0-9]{3,})\Z"
)
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|\Z)", re.IGNORECASE)
_REQUIRED_ARTIFACTS = frozenset({
    "split_train_validation", "split_test", "vocabulary", "label_encoder",
    "preprocessing_config",
})


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key!r}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}.")


def _parse_json(text: str) -> object:
    if not isinstance(text, str):
        raise TypeError("JSON input must be a string.")
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def _json_text(value: object, *, canonical: bool = False) -> str:
    if canonical:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def _fields(value: object, expected: set[str], *, context: str) -> dict:
    if type(value) is not dict or set(value) != expected:
        raise ValueError(f"Invalid {context} fields.")
    return value


def _integer(value: object, *, name: str, minimum: int, maximum: int | None = None) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside the supported range.")


def _relative_path(value: str) -> str:
    """Require a portable, canonical relative path with forward separators."""
    if type(value) is not str:
        raise TypeError("Artifact paths must be strings.")
    path = PurePosixPath(value)
    if (
        not value or path.is_absolute() or PureWindowsPath(value).drive
        or str(path) != value or "\\" in value
        or any(part in (".", "..") or part.endswith((".", " "))
               or _RESERVED.match(part) or any(ord(char) < 32 or char in '<>:"|?*' for char in part)
               for part in path.parts)
        or not path.parts
    ):
        raise ValueError(f"Invalid portable relative artifact path: {value!r}.")
    return value


def _artifact_path(root: Path | str, relative: str, *, must_exist: bool) -> Path:
    relative = _relative_path(relative)
    base = Path(root).resolve(strict=True)
    if not base.is_dir():
        raise ValueError("Artifact root must be a directory.")
    target = (base / relative).resolve(strict=must_exist)
    if not target.is_relative_to(base):
        raise ValueError(f"Artifact path escapes its root: {relative!r}.")
    if must_exist and not target.is_file():
        raise ValueError(f"Artifact is not a regular file: {relative!r}.")
    return target


@dataclass(frozen=True, slots=True)
class ArtifactFingerprint:
    """Size and SHA-256 of a file at a portable relative path."""

    path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _relative_path(self.path)
        _integer(self.size_bytes, name="size_bytes", minimum=0)
        if type(self.sha256) is not str or _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("sha256 must be a lowercase 64-character hexadecimal digest.")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        return cls(**_fields(value, {"path", "size_bytes", "sha256"}, context="artifact"))


def fingerprint_file(root: Path | str, relative_path: str) -> ArtifactFingerprint:
    """Hash a file in chunks without loading the complete artifact into memory."""
    path = _artifact_path(root, relative_path, must_exist=True)
    digest = hashlib.sha256()
    size = 0
    before = path.stat()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != after.st_size:
        raise ValueError(f"Artifact changed while being hashed: {relative_path!r}.")
    return ArtifactFingerprint(relative_path, size, digest.hexdigest())


def _check_fingerprints(artifacts: tuple[ArtifactFingerprint, ...]) -> None:
    if type(artifacts) is not tuple or any(type(item) is not ArtifactFingerprint for item in artifacts):
        raise TypeError("artifacts must be a tuple of ArtifactFingerprint objects.")
    paths = [item.path for item in artifacts]
    if len({path.casefold() for path in paths}) != len(paths):
        raise ValueError("Duplicate artifact paths are not allowed.")
    if paths != sorted(paths):
        raise ValueError("Artifact paths must be sorted.")


@dataclass(frozen=True, slots=True)
class ExperimentManifest:
    """Versioned inventory of artifacts, excluding the manifest itself."""

    manifest_path: str
    artifacts: tuple[ArtifactFingerprint, ...]
    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        _relative_path(self.manifest_path)
        _check_fingerprints(self.artifacts)
        if any(item.path.casefold() == self.manifest_path.casefold() for item in self.artifacts):
            raise ValueError("The manifest must not include itself.")

    def to_json(self) -> str:
        return _json_text({
            "schema_version": self.SCHEMA_VERSION,
            "manifest_path": self.manifest_path,
            "artifacts": [asdict(item) for item in self.artifacts],
        })

    @classmethod
    def from_json(cls, text: str) -> Self:
        value = _fields(_parse_json(text), {"schema_version", "manifest_path", "artifacts"},
                        context="manifest")
        if type(value["schema_version"]) is not int or value["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported manifest schema_version.")
        if type(value["artifacts"]) is not list:
            raise ValueError("Manifest artifacts must be a list.")
        return cls(value["manifest_path"], tuple(ArtifactFingerprint.from_dict(x) for x in value["artifacts"]))

    @classmethod
    def load(cls, path: Path | str) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def write_experiment_manifest(
    root: Path | str, paths: Iterable[str], *, manifest_path: str = "experiment_manifest.json"
) -> ExperimentManifest:
    """Write a deterministic inventory without replacing an existing manifest."""
    _relative_path(manifest_path)
    if isinstance(paths, (str, bytes)):
        raise TypeError("paths must be an iterable of relative path strings.")
    names = [_relative_path(path) for path in paths]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Duplicate artifact paths are not allowed.")
    if any(name.casefold() == manifest_path.casefold() for name in names):
        raise ValueError("The manifest must not include itself.")
    manifest = ExperimentManifest(manifest_path, tuple(fingerprint_file(root, name) for name in sorted(names)))
    target = _artifact_path(root, manifest_path, must_exist=False)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(manifest.to_json())
    return manifest


def verify_experiment_manifest(root: Path | str, manifest: ExperimentManifest) -> None:
    """Verify every listed file. Unlisted files are outside the inventory."""
    if type(manifest) is not ExperimentManifest:
        raise TypeError("manifest must be an ExperimentManifest.")
    _verify_fingerprints(root, manifest.artifacts)


def make_experiment_id(
    model_family: str, scope: str | ExperimentScope, profile: str, seed: int, run_id: int
) -> str:
    """Build a descriptive, path-safe ID. Run numbers start at one."""
    for name, value in (("model_family", model_family), ("profile", profile)):
        if type(value) is not str or _SLUG.fullmatch(value) is None:
            raise ValueError(f"{name} must be a lowercase alphanumeric identifier starting with a letter.")
    try:
        scope_value = ExperimentScope(scope).value
    except (TypeError, ValueError) as exc:
        raise ValueError("scope must be pilot or full.") from exc
    _integer(seed, name="seed", minimum=0, maximum=TrainingConfig.MAX_SEED)
    _integer(run_id, name="run_id", minimum=1)
    identifier = f"{model_family}_{scope_value}_{profile}_seed{seed}_run{run_id:03d}"
    if len(identifier) > 240:
        raise ValueError("Experiment ID exceeds the portable filename length limit.")
    return identifier


def create_experiment_directory(root: Path | str, experiment_id: str) -> Path:
    """Reserve a new experiment directory; an existing ID always raises."""
    if type(experiment_id) is not str:
        raise TypeError("experiment_id must be a string.")
    match = _ID.fullmatch(experiment_id)
    if match is None:
        raise ValueError("Invalid experiment_id.")
    family, scope, profile, seed, run = match.groups()
    if make_experiment_id(family, scope, profile, int(seed), int(run)) != experiment_id:
        raise ValueError("Experiment ID must use canonical numeric formatting.")
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    target = base / experiment_id
    target.mkdir(exist_ok=False)
    return target


@dataclass(frozen=True, slots=True)
class GitProvenance:
    """Read-only Git identity. None denotes unavailable information."""

    revision: str | None
    dirty: bool | None

    def __post_init__(self) -> None:
        if self.revision is not None and (
            type(self.revision) is not str or _REVISION.fullmatch(self.revision) is None
        ):
            raise ValueError("Invalid Git revision.")
        if self.dirty is not None and type(self.dirty) is not bool:
            raise TypeError("Git dirty status must be boolean or None.")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        return cls(**_fields(value, {"revision", "dirty"}, context="Git provenance"))


def collect_git_provenance(root: Path | str) -> GitProvenance:
    """Read the repository revision and dirty flag without changing Git settings."""
    base = Path(root).resolve()
    command = [
        "git", "--no-optional-locks", "-c", f"safe.directory={base.as_posix()}",
        "-c", "core.fsmonitor=false",
    ]

    def read_git(*args: str) -> str:
        result = subprocess.run(
            [*command, *args], cwd=base, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=10, check=True,
        )
        return result.stdout.strip()

    try:
        if Path(read_git("rev-parse", "--show-toplevel")).resolve() != base:
            return GitProvenance(None, None)
        revision = read_git("rev-parse", "--verify", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return GitProvenance(None, None)
    try:
        dirty = bool(read_git("status", "--porcelain=v1", "--untracked-files=normal"))
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return GitProvenance(revision, dirty)


@dataclass(frozen=True, slots=True)
class RuntimeMetadata:
    """Observed runtime settings, with unavailable CUDA fields represented by None."""

    python: str
    torch: str
    numpy: str
    system: str
    release: str
    machine: str
    unicode_version: str
    resolved_device: str
    cpu_threads: int
    interop_threads: int
    deterministic_algorithms: bool
    deterministic_warn_only: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    cuda_build: str | None
    cuda_device_index: int | None
    cuda_device_count: int | None
    cuda_device_name: str | None
    cudnn_version: int | None
    cublas_workspace_config: str | None

    def __post_init__(self) -> None:
        for name in ("python", "torch", "numpy", "system", "release", "machine", "unicode_version"):
            if type(getattr(self, name)) is not str:
                raise TypeError(f"Runtime {name} must be a string.")
        if self.resolved_device not in ("cpu", "cuda"):
            raise ValueError("Runtime device must be cpu or cuda.")
        for name in ("cpu_threads", "interop_threads"):
            _integer(getattr(self, name), name=name, minimum=1)
        for name in ("deterministic_algorithms", "deterministic_warn_only", "cudnn_deterministic", "cudnn_benchmark"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"Runtime {name} must be boolean.")
        for name in ("cuda_build", "cuda_device_name", "cublas_workspace_config"):
            if getattr(self, name) is not None and type(getattr(self, name)) is not str:
                raise TypeError(f"Runtime {name} must be a string or None.")
        if self.cublas_workspace_config not in (None, ":4096:8", ":16:8", "unrecognized"):
            raise ValueError("Invalid recorded CUBLAS workspace setting.")
        for name in ("cuda_device_index", "cudnn_version"):
            if getattr(self, name) is not None:
                _integer(getattr(self, name), name=name, minimum=0)
        if self.cuda_device_count is not None:
            _integer(self.cuda_device_count, name="cuda_device_count", minimum=1)
        if self.resolved_device == "cpu" and any(value is not None for value in (
            self.cuda_device_index, self.cuda_device_count, self.cuda_device_name,
            self.cudnn_version, self.cublas_workspace_config,
        )):
            raise ValueError("CPU runtime must not claim CUDA execution details.")
        if self.resolved_device == "cuda" and (
            self.cuda_device_index is None or self.cuda_device_count is None
            or self.cuda_device_name is None or self.cuda_device_index >= self.cuda_device_count
        ):
            raise ValueError("CUDA runtime requires a valid device index, count and name.")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        return cls(**_fields(value, {item.name for item in fields(cls)}, context="runtime"))


def _collect_runtime(device: str) -> RuntimeMetadata:
    index = count = name = cudnn = workspace = None
    if device == "cuda":
        index = torch.cuda.current_device()
        count = torch.cuda.device_count()
        name = torch.cuda.get_device_name(index)
        cudnn = torch.backends.cudnn.version()
        raw = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        workspace = raw if raw in (None, ":4096:8", ":16:8") else "unrecognized"
    return RuntimeMetadata(
        python=platform.python_version(), torch=str(torch.__version__), numpy=str(np.__version__),
        system=platform.system(), release=platform.release(), machine=platform.machine(),
        unicode_version=unicodedata.unidata_version, resolved_device=device,
        cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cuda_build=torch.version.cuda, cuda_device_index=index, cuda_device_count=count,
        cuda_device_name=name, cudnn_version=cudnn, cublas_workspace_config=workspace,
    )


def _validate_preprocessing(value: object, scope: str, model: TransformerConfig) -> dict:
    """Validate the saved preprocessing protocol against the effective model."""
    config = _fields(value, {
        "schema_version", "scope", "attention_mask", "normalization", "batch_size",
        "max_length", "min_frequency", "num_classes", "num_workers", "pad_id",
        "padding", "pin_memory", "pipeline_commit", "seed", "tokenization",
        "truncation", "unk_id", "vocabulary_size",
    }, context="preprocessing")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported preprocessing schema_version.")
    if type(config["scope"]) is not str or config["scope"] != scope:
        raise ValueError("Preprocessing scope does not match the experiment.")
    for name in ("batch_size", "max_length", "min_frequency", "num_classes", "vocabulary_size"):
        _integer(config[name], name=name, minimum=1)
    _integer(config["num_workers"], name="num_workers", minimum=0)
    _integer(config["seed"], name="seed", minimum=0, maximum=TrainingConfig.MAX_SEED)
    _integer(config["pad_id"], name="pad_id", minimum=0)
    _integer(config["unk_id"], name="unk_id", minimum=0)
    if type(config["pin_memory"]) is not bool:
        raise TypeError("Preprocessing pin_memory must be boolean.")
    if type(config["pipeline_commit"]) is not str or not _REVISION.fullmatch(config["pipeline_commit"]):
        raise ValueError("Invalid preprocessing pipeline_commit.")
    fixed = {
        "attention_mask": {"padding": False, "valid_token": True},
        "normalization": {
            "preserve_case": True, "unicode_form": "NFC", "whitespace": "collapse_and_strip",
        },
        "padding": "dynamic_right", "tokenization": "unicode_code_point",
        "truncation": "prefix", "pad_id": CharacterVocabulary.PAD_ID,
        "unk_id": CharacterVocabulary.UNK_ID,
    }
    if any(_json_text(config[key], canonical=True) != _json_text(expected, canonical=True)
           for key, expected in fixed.items()):
        raise ValueError("Unsupported preprocessing policy.")
    if (config["vocabulary_size"], config["num_classes"], config["pad_id"], config["max_length"]) != (
        model.vocab_size, model.num_classes, model.pad_id, model.max_length,
    ):
        raise ValueError("Preprocessing dimensions do not match the model configuration.")
    return config


def _validate_profile(family: str, profile: str, model: TransformerConfig) -> None:
    if type(model) is not TransformerConfig:
        raise TypeError("model_config must be a TransformerConfig.")
    if family != "transformer":
        raise ValueError("Only the transformer model family is supported.")
    if profile in ("tiny", "small", "medium"):
        expected = getattr(TransformerConfig, profile)(
            model.vocab_size, model.num_classes, pad_id=model.pad_id, max_length=model.max_length,
        )
        if model != expected:
            raise ValueError("Model configuration does not match the named architectural profile.")


def _validate_artifacts(artifacts: tuple[tuple[str, ArtifactFingerprint], ...]) -> None:
    if type(artifacts) is not tuple:
        raise TypeError("artifacts must be a tuple of role and fingerprint pairs.")
    roles: list[str] = []
    for item in artifacts:
        if type(item) is not tuple or len(item) != 2:
            raise TypeError("Each artifact must be a role and fingerprint pair.")
        role, fingerprint = item
        if type(role) is not str or not _ROLE.fullmatch(role):
            raise ValueError("Invalid artifact role.")
        if type(fingerprint) is not ArtifactFingerprint:
            raise TypeError("Each artifact must contain an ArtifactFingerprint.")
        roles.append(role)
    if roles != sorted(set(roles)) or not _REQUIRED_ARTIFACTS.issubset(roles):
        raise ValueError("Artifact roles must be unique, sorted, and include all required roles.")
    paths = [item.path.casefold() for _, item in artifacts]
    if len(set(paths)) != len(paths):
        raise ValueError("Artifact roles must refer to distinct paths.")


def _verify_fingerprints(root: Path | str, artifacts: Iterable[ArtifactFingerprint]) -> None:
    for expected in artifacts:
        try:
            actual = fingerprint_file(root, expected.path)
        except OSError as exc:
            raise ValueError(f"Missing or unreadable artifact: {expected.path!r}.") from exc
        if actual.size_bytes != expected.size_bytes:
            raise ValueError(f"Artifact size mismatch: {expected.path!r}.")
        if actual.sha256 != expected.sha256:
            raise ValueError(f"Artifact SHA-256 mismatch: {expected.path!r}.")


def _verify_preprocessing_artifacts(
    root: Path | str, artifacts: tuple[tuple[str, ArtifactFingerprint], ...],
    config: dict, model: TransformerConfig,
) -> None:
    paths = {role: _artifact_path(root, item.path, must_exist=True) for role, item in artifacts}
    stored = _parse_json(paths["preprocessing_config"].read_text(encoding="utf-8"))
    if _json_text(stored, canonical=True) != _json_text(config, canonical=True):
        raise ValueError("Preprocessing artifact does not match the recorded configuration.")
    vocabulary = CharacterVocabulary.load(paths["vocabulary"])
    labels = LanguageLabelEncoder.load(paths["label_encoder"])
    if (len(vocabulary), vocabulary.min_frequency, labels.num_classes) != (
        model.vocab_size, config["min_frequency"], model.num_classes,
    ):
        raise ValueError("Vocabulary or label mapping does not match the effective configuration.")


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ExperimentMetadata:
    """Immutable experiment configuration and observed execution provenance."""

    model_family: str
    scope: str
    profile: str
    run_id: int
    created_utc: str
    git: GitProvenance
    runtime: RuntimeMetadata
    model_config: TransformerConfig
    training_config: TrainingConfig
    preprocessing_json: str
    artifacts: tuple[tuple[str, ArtifactFingerprint], ...]

    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if type(self.training_config) is not TrainingConfig:
            raise TypeError("training_config must be a TrainingConfig.")
        make_experiment_id(self.model_family, self.scope, self.profile, self.training_config.seed, self.run_id)
        _validate_profile(self.model_family, self.profile, self.model_config)
        if type(self.git) is not GitProvenance or type(self.runtime) is not RuntimeMetadata:
            raise TypeError("Git and runtime provenance must use their validated metadata types.")
        if type(self.created_utc) is not str:
            raise TypeError("created_utc must be an ISO 8601 UTC string.")
        try:
            timestamp = datetime.fromisoformat(self.created_utc)
        except ValueError as exc:
            raise ValueError("Invalid UTC timestamp.") from exc
        if timestamp.utcoffset() != timedelta(0):
            raise ValueError("created_utc must have an explicit UTC offset.")
        if self.training_config.device not in ("auto", self.runtime.resolved_device):
            raise ValueError("Requested and resolved devices are inconsistent.")
        config = _validate_preprocessing(_parse_json(self.preprocessing_json), self.scope, self.model_config)
        object.__setattr__(self, "preprocessing_json", _json_text(config, canonical=True))
        _validate_artifacts(self.artifacts)

    @property
    def experiment_id(self) -> str:
        return make_experiment_id(
            self.model_family, self.scope, self.profile, self.training_config.seed, self.run_id,
        )

    @property
    def preprocessing_config(self) -> dict:
        """Return a fresh copy of the saved preprocessing configuration."""
        return _parse_json(self.preprocessing_json)

    def _config_hashes(self) -> dict[str, str]:
        return {
            "model_config_sha256": _sha_text(self.model_config.to_json()),
            "training_config_sha256": _sha_text(self.training_config.to_json()),
            "preprocessing_config_sha256": _sha_text(self.preprocessing_json),
        }

    def to_json(self) -> str:
        """Serialize configurations through their existing versioned JSON formats."""
        return _json_text({
            "schema_version": self.SCHEMA_VERSION, "experiment_id": self.experiment_id,
            "model_family": self.model_family, "scope": self.scope, "profile": self.profile,
            "run_id": self.run_id, "created_utc": self.created_utc,
            "git": asdict(self.git), "runtime": asdict(self.runtime),
            "configurations": {
                "model": _parse_json(self.model_config.to_json()),
                "training": _parse_json(self.training_config.to_json()),
                "preprocessing": self.preprocessing_config,
            },
            "fingerprints": {
                **self._config_hashes(),
                "artifacts": {role: asdict(item) for role, item in self.artifacts},
            },
        })

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Restore metadata and verify its derived ID and configuration hashes."""
        data = _fields(_parse_json(text), {
            "schema_version", "experiment_id", "model_family", "scope", "profile", "run_id",
            "created_utc", "git", "runtime", "configurations", "fingerprints",
        }, context="experiment metadata")
        if type(data["schema_version"]) is not int or data["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported metadata schema_version.")
        configs = _fields(data["configurations"], {"model", "training", "preprocessing"},
                          context="configurations")
        hashes = _fields(data["fingerprints"], {
            "model_config_sha256", "training_config_sha256", "preprocessing_config_sha256", "artifacts",
        }, context="fingerprints")
        if type(hashes["artifacts"]) is not dict:
            raise ValueError("Artifact fingerprints must be an object.")
        result = cls(
            model_family=data["model_family"], scope=data["scope"], profile=data["profile"],
            run_id=data["run_id"], created_utc=data["created_utc"],
            git=GitProvenance.from_dict(data["git"]), runtime=RuntimeMetadata.from_dict(data["runtime"]),
            model_config=TransformerConfig.from_json(_json_text(configs["model"])),
            training_config=TrainingConfig.from_json(_json_text(configs["training"])),
            preprocessing_json=_json_text(configs["preprocessing"], canonical=True),
            artifacts=tuple((role, ArtifactFingerprint.from_dict(value))
                            for role, value in sorted(hashes["artifacts"].items())),
        )
        if data["experiment_id"] != result.experiment_id:
            raise ValueError("Experiment ID does not match the effective configuration.")
        if any(hashes[key] != value for key, value in result._config_hashes().items()):
            raise ValueError("Configuration fingerprint mismatch.")
        return result

    def save(self, path: Path | str) -> None:
        """Save metadata without replacing an existing file."""
        with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(self.to_json())

    @classmethod
    def load(cls, path: Path | str) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def verify_artifacts(self, root: Path | str) -> None:
        """Verify recorded files and the preprocessing mappings at their original root."""
        _verify_fingerprints(root, (item for _, item in self.artifacts))
        _verify_preprocessing_artifacts(root, self.artifacts, self.preprocessing_config, self.model_config)


def create_experiment_metadata(
    *, scope: str | ExperimentScope, profile: str, run_id: int,
    model_config: TransformerConfig, training_config: TrainingConfig,
    artifact_root: Path | str, artifact_paths: Mapping[str, str],
    resolved_device: str | torch.device, model_family: str = "transformer",
    git_root: Path | str | None = None,
) -> ExperimentMetadata:
    """Collect metadata for existing artifacts without generating or changing them."""
    if type(training_config) is not TrainingConfig:
        raise TypeError("training_config must be a TrainingConfig.")
    _validate_profile(model_family, profile, model_config)
    make_experiment_id(model_family, scope, profile, training_config.seed, run_id)
    scope_value = ExperimentScope(scope).value
    device = _execution_device(resolved_device)
    if training_config.device not in ("auto", device):
        raise ValueError("Requested and resolved devices are inconsistent.")
    if not isinstance(artifact_paths, Mapping):
        raise TypeError("artifact_paths must map roles to relative paths.")
    if any(type(role) is not str or not _ROLE.fullmatch(role) for role in artifact_paths):
        raise ValueError("Invalid artifact role.")
    if not _REQUIRED_ARTIFACTS.issubset(artifact_paths):
        raise ValueError("Missing required artifact roles.")
    artifacts = tuple((role, fingerprint_file(artifact_root, path))
                      for role, path in sorted(artifact_paths.items()))
    _validate_artifacts(artifacts)
    preprocessing_path = dict(artifacts)["preprocessing_config"].path
    config = _parse_json(_artifact_path(artifact_root, preprocessing_path, must_exist=True).read_text(encoding="utf-8"))
    config = _validate_preprocessing(config, scope_value, model_config)
    _verify_preprocessing_artifacts(artifact_root, artifacts, config, model_config)
    return ExperimentMetadata(
        model_family=model_family, scope=scope_value, profile=profile, run_id=run_id,
        created_utc=datetime.now(timezone.utc).isoformat(),
        git=collect_git_provenance(artifact_root if git_root is None else git_root),
        runtime=_collect_runtime(device), model_config=model_config, training_config=training_config,
        preprocessing_json=_json_text(config, canonical=True), artifacts=artifacts,
    )
