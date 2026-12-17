"""Immutable, validated configurations for the training protocol and AdamW."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self


def _validate_integer(
    value: int, *, name: str, minimum: int, maximum: int | None = None
) -> None:
    """Validate a Python integer without accepting booleans."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not a boolean or other type.")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ValueError(f"{name} must be at least {minimum}.")
        raise ValueError(f"{name} must be in [{minimum}, {maximum}].")


def _canonical_real(value: float, *, name: str) -> float:
    """Return a finite Python float, rejecting booleans and implicit conversions."""
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a real number, not a boolean or other type.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return 0.0 if result == 0 else result


def _validate_choice(value: str, *, name: str, choices: tuple[str, ...]) -> None:
    """Validate a supported, case-sensitive configuration value."""
    if type(value) is not str:
        raise TypeError(f"{name} must be a string.")
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices!r}.")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate fields, including in nested configuration objects."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key!r}.")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}.")


def _read_fields(
    payload: object, *, schema_version: int, required: set[str]
) -> dict[str, object]:
    """Validate a versioned object and return its fields without mutating it."""
    if not isinstance(payload, dict):
        raise ValueError("Configuration must be an object.")
    if "schema_version" not in payload:
        raise ValueError("Missing schema_version in configuration.")
    version = payload["schema_version"]
    if type(version) is not int or version != schema_version:
        raise ValueError("Unsupported or invalid schema_version.")
    fields = {key: value for key, value in payload.items() if key != "schema_version"}
    if set(fields) != required:
        raise ValueError(
            f"Invalid configuration fields: missing={sorted(required - set(fields))}, "
            f"unknown={sorted(set(fields) - required, key=str)}."
        )
    return fields


class _JsonConfig:
    """Shared UTF-8 JSON persistence for versioned configuration classes."""

    __slots__ = ()

    def to_dict(self) -> dict[str, object]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, payload: object) -> Self:
        raise NotImplementedError

    def to_json(self) -> str:
        """Return deterministic JSON with a trailing LF."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Restore a strictly validated configuration from JSON text."""
        if not isinstance(text, str):
            raise TypeError("text must be a JSON string.")
        payload = json.loads(
            text, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant
        )
        return cls.from_dict(payload)

    def save(self, path: Path | str) -> None:
        """Save the configuration as UTF-8 JSON with LF line endings."""
        Path(path).write_text(self.to_json(), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path | str) -> Self:
        """Load and validate a UTF-8 configuration file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True, slots=True)
class OptimizerConfig(_JsonConfig):
    """Validated AdamW hyperparameters, independent of optimizer construction."""

    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8

    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        for name in ("learning_rate", "weight_decay", "beta1", "beta2", "epsilon"):
            object.__setattr__(self, name, _canonical_real(getattr(self, name), name=name))
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        for name in ("beta1", "beta2"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0, 1).")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive.")

    def to_dict(self) -> dict[str, object]:
        """Return the versioned, JSON-compatible AdamW configuration."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
        }

    @classmethod
    def from_dict(cls, payload: object) -> Self:
        """Validate and restore an AdamW configuration object."""
        fields = _read_fields(
            payload, schema_version=cls.SCHEMA_VERSION,
            required={"learning_rate", "weight_decay", "beta1", "beta2", "epsilon"},
        )
        return cls(**fields)


@dataclass(frozen=True, slots=True)
class TrainingConfig(_JsonConfig):
    """Training protocol settings, independent of data and model architecture."""

    batch_size: int = 32
    max_epochs: int = 20
    early_stopping_patience: int = 3
    min_delta: float = 0.0
    selection_metric: str = "validation_macro_f1"
    seed: int = 42
    device: str = "auto"
    precision: str = "fp32"
    num_workers: int = 0
    pin_memory: bool = False
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    SCHEMA_VERSION: ClassVar[int] = 1
    # NumPy's legacy seed interface accepts unsigned 32-bit integers.
    MAX_SEED: ClassVar[int] = (1 << 32) - 1

    def __post_init__(self) -> None:
        for name in ("batch_size", "max_epochs", "early_stopping_patience"):
            _validate_integer(getattr(self, name), name=name, minimum=1)
        _validate_integer(self.seed, name="seed", minimum=0, maximum=self.MAX_SEED)
        _validate_integer(self.num_workers, name="num_workers", minimum=0)
        delta = _canonical_real(self.min_delta, name="min_delta")
        if delta < 0:
            raise ValueError("min_delta must be non-negative.")
        object.__setattr__(self, "min_delta", delta)
        _validate_choice(self.selection_metric, name="selection_metric", choices=("validation_macro_f1",))
        _validate_choice(self.device, name="device", choices=("auto", "cpu", "cuda"))
        _validate_choice(self.precision, name="precision", choices=("fp32",))
        if type(self.pin_memory) is not bool:
            raise TypeError("pin_memory must be a boolean.")
        if type(self.optimizer) is not OptimizerConfig:
            raise TypeError("optimizer must be an OptimizerConfig.")

    def to_dict(self) -> dict[str, object]:
        """Return the versioned, JSON-compatible training configuration."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "min_delta": self.min_delta,
            "selection_metric": self.selection_metric,
            "seed": self.seed,
            "device": self.device,
            "precision": self.precision,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "optimizer": self.optimizer.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: object) -> Self:
        """Validate and restore the training configuration and nested optimizer."""
        fields = _read_fields(
            payload, schema_version=cls.SCHEMA_VERSION,
            required={
                "batch_size", "max_epochs", "early_stopping_patience", "min_delta",
                "selection_metric", "seed", "device", "precision", "num_workers",
                "pin_memory", "optimizer",
            },
        )
        fields["optimizer"] = OptimizerConfig.from_dict(fields["optimizer"])
        return cls(**fields)
