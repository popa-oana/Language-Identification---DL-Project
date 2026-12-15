"""Deterministic Unicode character vocabulary construction and persistence."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from language_identification.preprocessing.normalization import normalize_text


PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key!r}.")
        result[key] = value
    return result


def _validate_min_frequency(min_frequency: int) -> None:
    if type(min_frequency) is not int or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer.")


def _validate_vocabulary_character(character: str) -> None:
    if len(character) != 1:
        raise ValueError("Every ordinary vocabulary token must be one code point.")
    try:
        character.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "Vocabulary characters must be valid Unicode scalar values encodable as UTF-8."
        ) from exc
    if character.isspace() and character != " ":
        raise ValueError("The only whitespace character allowed in a vocabulary is ASCII space.")
    if unicodedata.normalize("NFC", character) != character:
        raise ValueError("Every ordinary vocabulary token must already be NFC-normalized.")


def _reject_surrogates(text: str, *, context: str) -> None:
    if any(0xD800 <= ord(character) <= 0xDFFF for character in text):
        raise ValueError(f"{context} contains an isolated surrogate code point.")


def _read_json_object(path: Path | str, *, kind: str) -> dict[str, object]:
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            value = json.load(stream, object_pairs_hook=_unique_json_object)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Could not read valid {kind} JSON from {path!s}.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Invalid {kind} JSON: the top-level value must be an object.")
    return value


@dataclass(frozen=True, slots=True)
class CharacterVocabulary:
    """Immutable character-to-ID mapping with reserved PAD and UNK tokens."""

    id_to_token: tuple[str, ...]
    min_frequency: int = 1
    _token_to_id: Mapping[str, int] = field(init=False, repr=False, compare=False)

    PAD_ID: ClassVar[int] = 0
    UNK_ID: ClassVar[int] = 1
    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        _validate_min_frequency(self.min_frequency)
        if not isinstance(self.id_to_token, tuple):
            raise TypeError("id_to_token must be a tuple of strings.")
        if len(self.id_to_token) < 3:
            raise ValueError("A vocabulary must contain PAD, UNK, and a character.")
        if any(not isinstance(token, str) for token in self.id_to_token):
            raise TypeError("Every vocabulary token must be a string.")
        if self.id_to_token[:2] != (PAD_TOKEN, UNK_TOKEN):
            raise ValueError("Vocabulary IDs 0 and 1 must be [PAD] and [UNK].")

        characters = self.id_to_token[2:]
        for character in characters:
            _validate_vocabulary_character(character)
        if len(set(characters)) != len(characters):
            raise ValueError("Vocabulary characters must be unique.")
        if characters != tuple(sorted(characters)):
            raise ValueError("Vocabulary characters must be ordered by code point.")

        mapping = {token: index for index, token in enumerate(self.id_to_token)}
        object.__setattr__(self, "_token_to_id", MappingProxyType(mapping))

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        min_frequency: int = 1,
    ) -> CharacterVocabulary:
        """Build a vocabulary from normalized texts in one pass.

        Args:
            texts: A non-empty, one-pass iterable of original training texts.
            min_frequency: Minimum total character occurrence count to retain.

        Returns:
            A deterministic vocabulary with PAD at ID 0, UNK at ID 1, and
            retained characters in ascending Unicode code point order.

        Raises:
            TypeError: If the input collection or an item is not a string
                iterable as required.
            ValueError: If the collection is empty, a normalized sample is
                empty, the threshold is invalid, or all characters are filtered.
        """
        _validate_min_frequency(min_frequency)
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of strings, not a single str.")
        try:
            iterator = iter(texts)
        except TypeError as exc:
            raise TypeError("texts must be an iterable of strings.") from exc

        frequencies: Counter[str] = Counter()
        sample_count = 0
        for sample_count, text in enumerate(iterator, start=1):
            if not isinstance(text, str):
                raise TypeError(
                    f"Every training text must be str, got {type(text).__name__}."
                )
            _reject_surrogates(text, context=f"Training text at position {sample_count}")
            normalized = normalize_text(text)
            if not normalized:
                raise ValueError(
                    f"Training text at position {sample_count} is empty after normalization."
                )
            frequencies.update(normalized)

        if sample_count == 0:
            raise ValueError("texts must contain at least one training text.")

        characters = tuple(
            sorted(
                character
                for character, frequency in frequencies.items()
                if frequency >= min_frequency
            )
        )
        if not characters:
            raise ValueError(
                "min_frequency filtered out every ordinary character from training."
            )
        return cls((PAD_TOKEN, UNK_TOKEN, *characters), min_frequency)

    @property
    def token_to_id(self) -> Mapping[str, int]:
        """Read-only token-to-ID mapping, including both reserved tokens."""
        return self._token_to_id

    @property
    def size(self) -> int:
        """Return the number of entries, including PAD and UNK."""
        return len(self.id_to_token)

    def __len__(self) -> int:
        """Return the number of vocabulary entries."""
        return self.size

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Reconstruct the read-only lookup map from validated serializable state."""
        return type(self), (self.id_to_token, self.min_frequency)

    def get_id(self, character: str) -> int:
        """Return a character's ID, or UNK for a valid unseen code point."""
        if not isinstance(character, str):
            raise TypeError("character must be str.")
        if len(character) != 1:
            raise ValueError("character must contain exactly one Unicode code point.")
        _validate_vocabulary_character(character)
        return self._token_to_id.get(character, self.UNK_ID)

    def get_token(self, token_id: int) -> str:
        """Return the token for a valid non-negative vocabulary ID."""
        if type(token_id) is not int:
            raise TypeError("token_id must be an integer, not a boolean or other type.")
        if not 0 <= token_id < self.size:
            raise IndexError(f"token_id {token_id} is outside the vocabulary.")
        return self.id_to_token[token_id]

    def save(self, path: Path | str) -> None:
        """Save this vocabulary as deterministic, readable UTF-8 JSON."""
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "min_frequency": self.min_frequency,
            "id_to_token": list(self.id_to_token),
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, path: Path | str) -> CharacterVocabulary:
        """Load and validate a serialized vocabulary artifact."""
        payload = _read_json_object(path, kind="vocabulary")
        if set(payload) != {"schema_version", "min_frequency", "id_to_token"}:
            raise ValueError("Invalid vocabulary JSON fields.")
        if type(payload["schema_version"]) is not int:
            raise ValueError("Vocabulary schema_version must be an integer.")
        if payload["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported vocabulary schema_version.")
        min_frequency = payload["min_frequency"]
        if type(min_frequency) is not int or min_frequency < 1:
            raise ValueError("Vocabulary min_frequency must be a positive integer.")
        tokens = payload["id_to_token"]
        if not isinstance(tokens, list) or any(not isinstance(item, str) for item in tokens):
            raise ValueError("Vocabulary id_to_token must be a list of strings.")
        try:
            return cls(tuple(tokens), min_frequency)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid vocabulary contents: {exc}") from exc
