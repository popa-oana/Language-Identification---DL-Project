"""Unicode text normalization and normalized text fingerprinting."""

from __future__ import annotations

import hashlib
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize text to NFC and standardize all Python-recognized whitespace.

    The operation preserves case, punctuation, digits, symbols, and all other
    non-whitespace characters, apart from canonical composition performed by
    Unicode NFC normalization. Empty and whitespace-only inputs return an
    empty string.

    Args:
        text: A Python string to normalize.

    Returns:
        The NFC-normalized text with whitespace runs replaced by one ASCII
        space and leading and trailing whitespace removed.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}.")

    normalized = unicodedata.normalize("NFC", text)
    return " ".join(normalized.split())


def compute_normalized_hash(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of normalized UTF-8 text.

    Args:
        text: The original Python string to normalize and hash.

    Returns:
        A 64-character lowercase hexadecimal SHA-256 digest.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
