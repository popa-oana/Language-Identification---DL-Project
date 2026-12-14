"""Shared syntax validation for WiLI-2018 language codes."""

from __future__ import annotations

import re


_LANGUAGE_CODE_PATTERN = re.compile(
    r"(?:[a-z]{3}|[a-z]{2}-[a-z0-9]{2,8})(?:-[a-z0-9]{2,8})*\Z"
)


def validate_language_code(label: str, *, context: str = "language code") -> None:
    """Validate the existing WiLI language-code syntax without modifying it.

    Args:
        label: The exact language code to validate.
        context: Description included in validation error messages.

    Raises:
        TypeError: If ``label`` is not a string.
        ValueError: If the label is blank, whitespace-padded, or does not
            match the project's established WiLI language-code convention.
    """
    if not isinstance(label, str):
        raise TypeError(f"Language label at {context} must be str.")
    if not label or label.isspace() or label != label.strip():
        raise ValueError(f"Blank or whitespace-padded language label at {context}.")
    if _LANGUAGE_CODE_PATTERN.fullmatch(label) is None:
        raise ValueError(f"Invalid language label {label!r} at {context}.")
