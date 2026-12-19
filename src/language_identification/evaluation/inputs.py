"""Shared character-budget preparation and FastText transport escaping."""

from __future__ import annotations

from dataclasses import dataclass

from language_identification.preprocessing.normalization import normalize_text


MAX_CODE_POINTS = 512
LABEL_PREFIX = "__label__"
ESCAPING_POLICY = "backslash-reserved-tokens-v1"


@dataclass(frozen=True, slots=True)
class PreparedInput:
    """A normalized prefix and its pre-truncation code-point length."""

    prefix: str
    normalized_length: int

    @property
    def effective_length(self) -> int:
        return len(self.prefix)


def prepare_input(text: str) -> PreparedInput:
    """Normalize once, validate UTF-8, and retain exactly the first 512 points."""
    normalized = normalize_text(text)
    normalized.encode("utf-8", errors="strict")
    if not normalized:
        raise ValueError("An empty normalized input is not permitted.")
    return PreparedInput(normalized[:MAX_CODE_POINTS], len(normalized))


def escape_fasttext_prefix(prefix: str) -> str:
    """Escape reserved tokens reversibly, preserving boundary spaces.

    NUL is a native FastText separator, unlike Python whitespace. Stop rather
    than silently change the approved transport policy if it is encountered.
    """
    if not isinstance(prefix, str):
        raise TypeError("prefix must be a string.")
    prefix.encode("utf-8", errors="strict")
    if not prefix or len(prefix) > MAX_CODE_POINTS:
        raise ValueError("Expected a nonempty prefix of at most 512 code points.")
    if "\x00" in prefix or any(c.isspace() and c != " " for c in prefix):
        raise ValueError("Unsupported separator in FastText prefix; review transport policy.")
    return " ".join(
        "\\" + token if token.startswith(("\\", LABEL_PREFIX)) or token == "</s>" else token
        for token in prefix.split(" ")
    )
