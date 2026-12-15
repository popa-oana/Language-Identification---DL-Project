"""Validated, serializable configuration for the character-level Transformer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


def _validate_integer(value: int, *, name: str, minimum: int) -> None:
    """Require a Python integer within the specified lower bound."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not a boolean or other type.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


def _canonical_real(value: float, *, name: str) -> float:
    """Accept Python ints and floats and return a finite canonical float."""
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a real number, not a boolean or other type.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return 0.0 if result == 0 else result


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key!r}.")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}.")


@dataclass(frozen=True, slots=True)
class TransformerConfig:
    """Immutable architecture settings, independent of data and training code."""

    vocab_size: int
    num_classes: int
    pad_id: int
    max_length: int
    d_model: int
    num_heads: int
    num_layers: int
    ff_dim: int
    dropout: float
    layer_norm_eps: float = 1e-5

    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        _validate_integer(self.vocab_size, name="vocab_size", minimum=3)
        _validate_integer(self.pad_id, name="pad_id", minimum=0)
        if self.pad_id >= self.vocab_size:
            raise ValueError("pad_id must be less than vocab_size.")
        for name in ("num_classes", "max_length", "d_model", "num_heads", "num_layers", "ff_dim"):
            _validate_integer(getattr(self, name), name=name, minimum=1)
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        dropout = _canonical_real(self.dropout, name="dropout")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        eps = _canonical_real(self.layer_norm_eps, name="layer_norm_eps")
        if eps <= 0:
            raise ValueError("layer_norm_eps must be positive.")
        object.__setattr__(self, "dropout", dropout)
        object.__setattr__(self, "layer_norm_eps", eps)

    @property
    def head_dim(self) -> int:
        """Return the number of model dimensions per attention head."""
        return self.d_model // self.num_heads

    @classmethod
    def tiny(
        cls, vocab_size: int, num_classes: int, *, pad_id: int = 0, max_length: int = 512
    ) -> TransformerConfig:
        """Build the Tiny candidate architecture."""
        return cls(vocab_size, num_classes, pad_id, max_length, 64, 2, 1, 128, 0.1)

    @classmethod
    def small(
        cls, vocab_size: int, num_classes: int, *, pad_id: int = 0, max_length: int = 512
    ) -> TransformerConfig:
        """Build the initial Small candidate architecture."""
        return cls(vocab_size, num_classes, pad_id, max_length, 128, 4, 2, 256, 0.1)

    @classmethod
    def medium(
        cls, vocab_size: int, num_classes: int, *, pad_id: int = 0, max_length: int = 512
    ) -> TransformerConfig:
        """Build the Medium candidate architecture."""
        return cls(vocab_size, num_classes, pad_id, max_length, 256, 8, 4, 512, 0.1)

    def to_json(self) -> str:
        """Return versioned, deterministic JSON with a trailing LF."""
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "vocab_size": self.vocab_size,
            "num_classes": self.num_classes,
            "pad_id": self.pad_id,
            "max_length": self.max_length,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout,
            "layer_norm_eps": self.layer_norm_eps,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> TransformerConfig:
        """Restore a strictly validated configuration from versioned JSON."""
        if not isinstance(text, str):
            raise TypeError("text must be a JSON string.")
        payload = json.loads(
            text, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant
        )
        if not isinstance(payload, dict):
            raise ValueError("Configuration JSON must be an object.")
        if "schema_version" not in payload:
            raise ValueError("Missing schema_version in configuration JSON.")
        version = payload.pop("schema_version")
        if type(version) is not int or version != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported or invalid schema_version.")
        required = {
            "vocab_size", "num_classes", "pad_id", "max_length", "d_model",
            "num_heads", "num_layers", "ff_dim", "dropout", "layer_norm_eps",
        }
        if set(payload) != required:
            raise ValueError(
                f"Invalid configuration fields: missing={sorted(required - set(payload))}, "
                f"unknown={sorted(set(payload) - required)}."
            )
        return cls(**payload)

    def save(self, path: Path | str) -> None:
        """Save the configuration as UTF-8 JSON with LF line endings."""
        Path(path).write_text(self.to_json(), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path | str) -> TransformerConfig:
        """Load and validate a UTF-8 configuration file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
