"""Deterministic language-label encoding and JSON persistence."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from language_identification.language_codes import validate_language_code


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key!r}.")
        result[key] = value
    return result


def _read_json_object(path: Path | str) -> dict[str, object]:
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            value = json.load(stream, object_pairs_hook=_unique_json_object)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Could not read valid label mapping JSON from {path!s}.") from exc
    if not isinstance(value, dict):
        raise ValueError("Invalid label mapping JSON: expected a top-level object.")
    return value


def _validate_label_value(label: object, *, context: str) -> str:
    if not isinstance(label, str):
        raise TypeError(f"{context} must be str, got {type(label).__name__}.")
    validate_language_code(label, context=context)
    return label


@dataclass(frozen=True, slots=True)
class LanguageLabelEncoder:
    """Immutable lexicographic mapping between WiLI labels and class IDs."""

    id_to_label: tuple[str, ...]
    _label_to_id: Mapping[str, int] = field(init=False, repr=False, compare=False)

    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if not isinstance(self.id_to_label, tuple):
            raise TypeError("id_to_label must be a tuple of strings.")
        if not self.id_to_label:
            raise ValueError("At least one language label is required.")
        labels = tuple(
            _validate_label_value(label, context="language label")
            for label in self.id_to_label
        )
        if len(set(labels)) != len(labels):
            raise ValueError("Language labels must be unique.")
        if labels != tuple(sorted(labels)):
            raise ValueError("Language labels must be sorted lexicographically.")
        object.__setattr__(self, "_label_to_id", MappingProxyType(
            {label: index for index, label in enumerate(labels)}
        ))

    @classmethod
    def from_labels(
        cls,
        labels: Iterable[str],
        *,
        expected_labels: Iterable[str] | None = None,
    ) -> LanguageLabelEncoder:
        """Build a deterministic encoder from observed training labels only.

        ``expected_labels`` validates the observed scope; it never adds labels
        that are absent from the provided training iterable.
        """
        if isinstance(labels, str):
            raise TypeError("labels must be an iterable of strings, not a single str.")
        try:
            iterator = iter(labels)
        except TypeError as exc:
            raise TypeError("labels must be an iterable of strings.") from exc

        observed: set[str] = set()
        for label in iterator:
            observed.add(_validate_label_value(label, context="training label"))
        if not observed:
            raise ValueError("labels must contain at least one training label.")

        if expected_labels is not None:
            if isinstance(expected_labels, str):
                raise TypeError(
                    "expected_labels must be an iterable of strings, not a single str."
                )
            try:
                expected_iterator = iter(expected_labels)
            except TypeError as exc:
                raise TypeError("expected_labels must be an iterable of strings.") from exc
            expected = {
                _validate_label_value(label, context="expected label")
                for label in expected_iterator
            }
            if not expected:
                raise ValueError("expected_labels must not be empty.")
            if observed != expected:
                missing = sorted(expected - observed)
                unexpected = sorted(observed - expected)
                raise ValueError(
                    "Observed training labels do not match expected_labels; "
                    f"missing={missing!r}, unexpected={unexpected!r}."
                )

        return cls(tuple(sorted(observed)))

    @property
    def label_to_id(self) -> Mapping[str, int]:
        """Read-only language-label-to-ID mapping."""
        return self._label_to_id

    @property
    def num_classes(self) -> int:
        """Return the number of observed language classes."""
        return len(self.id_to_label)

    def __len__(self) -> int:
        """Return the number of observed language classes."""
        return self.num_classes

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Reconstruct the read-only lookup map from validated serializable state."""
        return type(self), (self.id_to_label,)

    def get_id(self, label: str) -> int:
        """Return a known label's ID, raising KeyError for unseen labels."""
        _validate_label_value(label, context="label")
        try:
            return self._label_to_id[label]
        except KeyError as exc:
            raise KeyError(f"Unknown language label: {label!r}.") from exc

    def get_label(self, class_id: int) -> str:
        """Return the label for a valid non-negative class ID."""
        if type(class_id) is not int:
            raise TypeError("class_id must be an integer, not a boolean or other type.")
        if not 0 <= class_id < self.num_classes:
            raise IndexError(f"class_id {class_id} is outside the label mapping.")
        return self.id_to_label[class_id]

    def save(self, path: Path | str) -> None:
        """Save this mapping as deterministic, readable UTF-8 JSON."""
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "id_to_label": list(self.id_to_label),
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, path: Path | str) -> LanguageLabelEncoder:
        """Load and validate a serialized language-label mapping."""
        payload = _read_json_object(path)
        if set(payload) != {"schema_version", "id_to_label"}:
            raise ValueError("Invalid label mapping JSON fields.")
        if type(payload["schema_version"]) is not int:
            raise ValueError("Label mapping schema_version must be an integer.")
        if payload["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported label mapping schema_version.")
        labels = payload["id_to_label"]
        if not isinstance(labels, list) or any(not isinstance(item, str) for item in labels):
            raise ValueError("Label mapping id_to_label must be a list of strings.")
        try:
            return cls(tuple(labels))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid label mapping contents: {exc}") from exc
