"""Tests for fixed-vocabulary character-level tokenization."""

from __future__ import annotations

from pathlib import Path

import pytest

from language_identification.preprocessing import (
    CharacterLevelTokenizer,
    CharacterVocabulary,
    normalize_text,
)


def test_encode_returns_expected_character_ids_in_text_order() -> None:
    vocabulary = CharacterVocabulary.from_texts(["ab A"])
    tokenizer = CharacterLevelTokenizer(vocabulary)

    assert vocabulary.id_to_token == ("[PAD]", "[UNK]", " ", "A", "a", "b")
    assert tokenizer.encode("ab A") == [4, 5, 2, 3]


def test_encode_emits_no_padding_or_boundary_tokens() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a b"]))
    encoded = tokenizer.encode("a b")
    assert len(encoded) == 3
    assert tokenizer.vocabulary.PAD_ID not in encoded
    assert encoded == [tokenizer.vocabulary.get_id("a"), 2, tokenizer.vocabulary.get_id("b")]


def test_encode_preserves_case_diacritics_punctuation_digits_and_symbols() -> None:
    text = "MiXeD, café! 012 + €"
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts([text]))
    assert tokenizer.decode(tokenizer.encode(text)) == normalize_text(text)


def test_encode_normalizes_whitespace_and_unicode_canonically() -> None:
    vocabulary = CharacterVocabulary.from_texts(["Café au lait"])
    tokenizer = CharacterLevelTokenizer(vocabulary)
    assert tokenizer.encode("  Cafe\u0301\t\u00a0au\r\nlait  ") == (
        tokenizer.encode("Café au lait")
    )


@pytest.mark.parametrize(
    "text",
    [
        "Latin: Français",
        "Cyrillic: Русский",
        "Greek: Ελληνικά",
        "Arabic: العربية",
        "Hebrew: עברית",
        "Devanagari: हिन्दी",
        "Chinese: 中文",
        "Japanese: 日本語",
        "Korean: 한국어",
        "Combining: x\u0338",
        "Zero width: \u200b\u200c\u200d",
        "Emoji: 😀 𐐷",
    ],
)
def test_encode_uses_unicode_code_points_across_scripts(text: str) -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts([text]))
    encoded = tokenizer.encode(text)
    assert len(encoded) == len(normalize_text(text))
    assert tokenizer.decode(encoded) == normalize_text(text)


def test_encode_maps_unknown_characters_without_changing_vocabulary() -> None:
    vocabulary = CharacterVocabulary.from_texts(["aab"], min_frequency=2)
    tokenizer = CharacterLevelTokenizer(vocabulary)
    original_tokens = vocabulary.id_to_token

    assert tokenizer.encode("baZ") == [1, vocabulary.get_id("a"), 1]
    assert vocabulary.id_to_token == original_tokens
    assert "Z" not in vocabulary.token_to_id


def test_encode_allows_nonempty_text_that_maps_only_to_unknown_ids() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a"]))
    assert tokenizer.encode("xyz") == [1, 1, 1]


def test_encode_treats_literal_special_spellings_as_ordinary_characters() -> None:
    text = "[PAD][UNK]"
    vocabulary = CharacterVocabulary.from_texts([text])
    tokenizer = CharacterLevelTokenizer(vocabulary)
    encoded = tokenizer.encode(text)
    assert encoded == [vocabulary.get_id(character) for character in text]
    assert vocabulary.PAD_ID not in encoded


def test_encode_is_deterministic_and_does_not_depend_on_call_order() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["abc xyz"]))
    expected = [tokenizer.vocabulary.get_id(character) for character in "abc"]
    assert tokenizer.encode("xyz")
    assert tokenizer.encode("abc") == expected
    assert tokenizer.encode("abc") == expected


def test_tokenizer_reuses_the_given_vocabulary_and_exposes_it_read_only() -> None:
    vocabulary = CharacterVocabulary.from_texts(["abc"])
    tokenizer = CharacterLevelTokenizer(vocabulary)
    assert tokenizer.vocabulary is vocabulary
    with pytest.raises((AttributeError, TypeError)):
        tokenizer.vocabulary = CharacterVocabulary.from_texts(["xyz"])  # type: ignore[misc]


@pytest.mark.parametrize("value", [None, b"text", 12, 1.5, ["text"]])
def test_encode_rejects_non_string_inputs(value: object) -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["text"]))
    with pytest.raises(TypeError, match="text must be str"):
        tokenizer.encode(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["", " \t\r\n", "\u00a0\u3000"])
def test_encode_rejects_text_empty_after_normalization(text: str) -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["text"]))
    with pytest.raises(ValueError, match="empty after normalization"):
        tokenizer.encode(text)


@pytest.mark.parametrize("text", ["a\ud800b", "\udfff"])
def test_encode_rejects_isolated_surrogate_code_points(text: str) -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["abc"]))
    with pytest.raises(ValueError, match="isolated surrogate"):
        tokenizer.encode(text)


@pytest.mark.parametrize("value", [None, object(), "not a vocabulary"])
def test_tokenizer_rejects_incompatible_vocabulary(value: object) -> None:
    with pytest.raises(TypeError, match="CharacterVocabulary"):
        CharacterLevelTokenizer(value)  # type: ignore[arg-type]


def test_decode_reconstructs_known_characters_exactly() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["aé😀"]))
    assert tokenizer.decode([tokenizer.vocabulary.get_id("a"),
                              tokenizer.vocabulary.get_id("é"),
                              tokenizer.vocabulary.get_id("😀")]) == "aé😀"


def test_decode_renders_unknown_ids_as_literal_unk_marker() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["ab"]))
    assert tokenizer.decode([tokenizer.vocabulary.get_id("a"), 1, 1]) == "a[UNK][UNK]"


def test_decode_accepts_one_pass_generators_and_preserves_order() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["cab"]))
    token_ids = (tokenizer.vocabulary.get_id(character) for character in "cab")
    assert tokenizer.decode(token_ids) == "cab"


def test_decode_empty_iterable_returns_empty_string() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a"]))
    assert tokenizer.decode([]) == ""
    assert tokenizer.decode(iter(())) == ""


def test_decode_rejects_padding() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a"]))
    with pytest.raises(ValueError, match="PAD_ID is not valid"):
        tokenizer.decode([0])


@pytest.mark.parametrize("token_id", [-1, 3])
def test_decode_rejects_negative_and_out_of_range_ids(token_id: int) -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a"]))
    with pytest.raises(IndexError, match="outside the vocabulary"):
        tokenizer.decode([token_id])


@pytest.mark.parametrize("token_id", [True, 1.5, "1", None])
def test_decode_rejects_non_integer_ids(token_id: object) -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a"]))
    with pytest.raises(TypeError, match="token_id must be an integer"):
        tokenizer.decode([token_id])  # type: ignore[list-item]


@pytest.mark.parametrize("token_ids", ["123", b"\x01", bytearray(b"\x01"), None])
def test_decode_rejects_strings_bytes_and_non_iterables(token_ids: object) -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a"]))
    with pytest.raises(TypeError, match="iterable of integer IDs"):
        tokenizer.decode(token_ids)  # type: ignore[arg-type]


def test_encode_decode_round_trip_matches_normalization_for_known_characters() -> None:
    text = "  Cafe\u0301\tРусский 😀  "
    normalized = normalize_text(text)
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts([normalized]))
    assert tokenizer.decode(tokenizer.encode(text)) == normalized


def test_unknown_decoding_is_diagnostic_and_not_lossless() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a"]))
    assert tokenizer.decode(tokenizer.encode("z")) == "[UNK]"


def test_encode_does_not_truncate_long_text_or_pad_short_text() -> None:
    tokenizer = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["a" * 700]))
    assert len(tokenizer.encode("a" * 700)) == 700
    assert tokenizer.encode("a") == [tokenizer.vocabulary.get_id("a")]


def test_vocabularies_and_tokenizers_are_independent() -> None:
    first = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["ab"]))
    second = CharacterLevelTokenizer(CharacterVocabulary.from_texts(["xy"]))
    assert first.encode("x") == [first.vocabulary.UNK_ID]
    assert second.encode("x") != [second.vocabulary.UNK_ID]
    assert first.vocabulary.id_to_token != second.vocabulary.id_to_token


def test_reloaded_vocabulary_produces_identical_encoding_and_decoding(
    tmp_path: Path,
) -> None:
    vocabulary = CharacterVocabulary.from_texts(["é café 😀"])
    path = tmp_path / "vocabulary.json"
    vocabulary.save(path)
    restored = CharacterVocabulary.load(path)
    first = CharacterLevelTokenizer(vocabulary)
    second = CharacterLevelTokenizer(restored)
    text = "Cafe\u0301 😀"

    assert second.encode(text) == first.encode(text)
    assert second.decode(second.encode(text)) == first.decode(first.encode(text))
