"""Tests for the shared WiLI language-code validator."""

from __future__ import annotations

import pytest

from language_identification.data.manifests import ManifestError, _validate_label
from language_identification.language_codes import validate_language_code


@pytest.mark.parametrize(
    "label",
    ["nan", "be-tarask", "nds-nl", "roa-tara", "zh-yue", "eng", "zh-hans-cn"],
)
def test_validate_language_code_accepts_existing_wili_codes(label: str) -> None:
    assert validate_language_code(label) is None


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ("", "Blank or whitespace-padded"),
        (" \t", "Blank or whitespace-padded"),
        (" eng", "Blank or whitespace-padded"),
        ("eng ", "Blank or whitespace-padded"),
        ("ENG", "Invalid language label"),
        ("en", "Invalid language label"),
        ("english", "Invalid language label"),
        ("zh-", "Invalid language label"),
        ("zh-yue!", "Invalid language label"),
    ],
)
def test_validate_language_code_rejects_invalid_syntax(
    label: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_language_code(label, context="test scope")


@pytest.mark.parametrize("label", [None, 42, b"eng"])
def test_validate_language_code_rejects_non_string_values(label: object) -> None:
    with pytest.raises(TypeError, match="must be str"):
        validate_language_code(label)  # type: ignore[arg-type]


def test_validate_language_code_does_not_modify_input() -> None:
    label = "be-tarask"
    original = label
    validate_language_code(label)
    assert label == original


def test_manifest_label_adapter_preserves_manifest_error_contract() -> None:
    with pytest.raises(
        ManifestError,
        match="Invalid language label 'ENG' at test manifest row",
    ):
        _validate_label("ENG", context="test manifest row")
