"""Tests for Unicode text normalization and normalized text hashes."""

from __future__ import annotations

import hashlib
import unicodedata

import pytest

from language_identification.preprocessing import (
    compute_normalized_hash,
    normalize_text,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Plain ASCII text.", "Plain ASCII text."),
        ("  leading and trailing  ", "leading and trailing"),
        ("several    spaces", "several spaces"),
        ("tabs\tbetween\twords", "tabs between words"),
        ("line\nbreak", "line break"),
        ("carriage\rreturn", "carriage return"),
        ("windows\r\nline break", "windows line break"),
        ("mix\t \r\n\v\f  separators", "mix separators"),
        ("", ""),
        (" \t\r\n\v\f ", ""),
    ],
)
def test_normalize_text_standardizes_basic_whitespace(
    text: str, expected: str
) -> None:
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("left\u00a0right", "left right"),  # No-break space
        ("left\u2003right", "left right"),  # Em space
        ("left\u3000right", "left right"),  # Ideographic space
        ("left\u2028right", "left right"),  # Unicode line separator
        ("left\u2029right", "left right"),  # Unicode paragraph separator
        ("left\u0085right", "left right"),  # Next line
        ("left\u200bright", "left\u200bright"),  # Zero-width space
        ("left\u200cright", "left\u200cright"),  # Zero-width non-joiner
        ("left\u200dright", "left\u200dright"),  # Zero-width joiner
        ("\u00a0\u2003word\u3000", "word"),
    ],
)
def test_normalize_text_uses_python_whitespace_semantics(
    text: str, expected: str
) -> None:
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Cafe\u0301", "Café"),
        ("s\u0326 t\u0326 a\u0306 a\u0302 i\u0302", "ș ț ă â î"),
        ("e\u0301", "é"),
        ("A\u030A", "Å"),
        ("x\u0338", "x\u0338"),  # A non-composable combining mark remains.
    ],
)
def test_normalize_text_applies_canonical_nfc_composition(
    text: str, expected: str
) -> None:
    assert normalize_text(text) == expected
    assert unicodedata.is_normalized("NFC", normalize_text(text))


def test_canonically_equivalent_texts_normalize_identically() -> None:
    assert normalize_text("é") == normalize_text("e\u0301")
    assert normalize_text("ș") == normalize_text("s\u0326")


@pytest.mark.parametrize(
    "text",
    [
        "Latin: Français, español, Türkçe",
        "Cyrillic: Русский язык",
        "Greek: Ελληνικά",
        "Arabic: اللغة العربية",
        "Hebrew: עברית",
        "Devanagari: हिन्दी",
        "Chinese: 中文",
        "Japanese: 日本語",
        "Korean: 한국어",
        "Emoji and supplementary plane: 😀 𐐷",
    ],
)
def test_normalize_text_preserves_multilingual_scripts(text: str) -> None:
    assert normalize_text(text) == text


def test_normalize_text_preserves_case_punctuation_digits_and_symbols() -> None:
    text = "MiXeD Case! ¿Qué? 0123456789 + − × ÷ € ©"
    assert normalize_text(text) == text


def test_normalize_text_does_not_apply_compatibility_normalization() -> None:
    text = "Ａ ① ﬁ"
    assert normalize_text(text) == text
    assert unicodedata.normalize("NFKC", text) != text


def test_normalize_text_is_idempotent_and_deterministic() -> None:
    text = "  Cafe\u0301\t\u3000العربية 😀  "
    normalized = normalize_text(text)
    assert normalize_text(normalized) == normalized
    assert normalize_text(text) == normalized


def test_normalize_text_does_not_mutate_input() -> None:
    text = "  Cafe\u0301\t"
    original = text
    normalize_text(text)
    assert text == original


@pytest.mark.parametrize("text", [None, 42, 3.14, b"text", ["text"]])
def test_normalize_text_rejects_non_string_inputs(text: object) -> None:
    with pytest.raises(TypeError, match=rf"text must be str, got {type(text).__name__}"):
        normalize_text(text)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        ("hello", "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"),
        (
            "café",
            "850f7dc43910ff890f8879c0ed26fe697c93a067ad93a7d50f466a7028a9bf4e",
        ),
        (
            "a b",
            "c8687a08aa5d6ed2044328fa6a697ab8e96dc34291e8c2034ae8c38e6fcc6d65",
        ),
    ],
)
def test_compute_normalized_hash_returns_sha256_hex(
    text: str, expected: str
) -> None:
    assert compute_normalized_hash(text) == expected


def test_compute_normalized_hash_matches_independent_sha256_reference() -> None:
    normalized_utf8 = "Café language".encode("utf-8")
    expected = hashlib.sha256(normalized_utf8).hexdigest()
    assert compute_normalized_hash("  Cafe\u0301\tlanguage  ") == expected


def test_compute_normalized_hash_matches_eda_normalization_examples() -> None:
    # These explicit outputs mirror the EDA's NFC + split/join implementation.
    examples = [
        ("  Cafe\u0301\t  au lait\r\n", "Café au lait"),
        ("Русский\u00a0язык", "Русский язык"),
        ("中文\u3000日本語", "中文 日本語"),
    ]
    for source, expected_normalized in examples:
        expected_hash = hashlib.sha256(
            expected_normalized.encode("utf-8")
        ).hexdigest()
        assert compute_normalized_hash(source) == expected_hash


def test_compute_normalized_hash_is_equal_for_canonical_equivalents() -> None:
    assert compute_normalized_hash("é") == compute_normalized_hash("e\u0301")


def test_compute_normalized_hash_is_equal_after_whitespace_standardization() -> None:
    assert compute_normalized_hash("a  b\n") == compute_normalized_hash("a b")


@pytest.mark.parametrize(
    ("left", "right"),
    [("Text", "text"), ("café", "cafe"), ("a,b", "a b"), ("x1", "x")],
)
def test_compute_normalized_hash_distinguishes_preserved_differences(
    left: str, right: str
) -> None:
    assert compute_normalized_hash(left) != compute_normalized_hash(right)


@pytest.mark.parametrize("text", [None, 42, b"text"])
def test_compute_normalized_hash_rejects_non_string_inputs(text: object) -> None:
    with pytest.raises(TypeError, match=rf"text must be str, got {type(text).__name__}"):
        compute_normalized_hash(text)  # type: ignore[arg-type]
