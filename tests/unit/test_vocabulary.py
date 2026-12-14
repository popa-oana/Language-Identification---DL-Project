"""Tests for deterministic Unicode character vocabularies."""

from __future__ import annotations

import json
import unicodedata

import pytest

from language_identification.preprocessing import CharacterVocabulary, normalize_text


def test_vocabulary_builds_expected_mapping_from_normalized_texts() -> None:
    vocabulary = CharacterVocabulary.from_texts(["b a", "a"])

    assert vocabulary.id_to_token == ("[PAD]", "[UNK]", " ", "a", "b")
    assert vocabulary.token_to_id == {
        "[PAD]": 0,
        "[UNK]": 1,
        " ": 2,
        "a": 3,
        "b": 4,
    }
    assert vocabulary.size == len(vocabulary) == 5


def test_vocabulary_reserves_pad_and_unk_ids() -> None:
    vocabulary = CharacterVocabulary.from_texts(["ab"])
    assert vocabulary.get_id("a") >= 2
    assert vocabulary.get_id("z") == vocabulary.UNK_ID
    assert vocabulary.get_token(0) == "[PAD]"
    assert vocabulary.get_token(1) == "[UNK]"


@pytest.mark.parametrize(
    ("threshold", "expected_characters"),
    [
        (1, ("a", "b", "c", "d", "e")),
        (2, ("a", "b", "c")),
        (5, ("a",)),
    ],
)
def test_vocabulary_filters_by_total_character_frequency(
    threshold: int, expected_characters: tuple[str, ...]
) -> None:
    vocabulary = CharacterVocabulary.from_texts(
        ["aaaaab", "ab", "bc", "cde"], min_frequency=threshold
    )
    assert vocabulary.id_to_token[2:] == expected_characters
    assert vocabulary.min_frequency == threshold


def test_vocabulary_retains_characters_at_exact_frequency_threshold() -> None:
    vocabulary = CharacterVocabulary.from_texts(["aab"], min_frequency=2)
    assert vocabulary.id_to_token[2:] == ("a",)
    assert vocabulary.get_id("b") == vocabulary.UNK_ID


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True, False])
def test_vocabulary_rejects_invalid_min_frequency(value: object) -> None:
    with pytest.raises(ValueError, match="min_frequency must be a positive integer"):
        CharacterVocabulary.from_texts(["text"], min_frequency=value)  # type: ignore[arg-type]


def test_vocabulary_order_is_code_point_order_and_independent_of_input_order() -> None:
    first = CharacterVocabulary.from_texts(["zé", "a😀"])
    second = CharacterVocabulary.from_texts(["a😀", "zé"])
    expected = tuple(sorted({"z", "é", "a", "😀"}))
    assert first.id_to_token[2:] == expected
    assert second.id_to_token == first.id_to_token


def test_vocabulary_accepts_one_pass_generators() -> None:
    consumed: list[str] = []

    def texts():
        for item in ("ab", "bc"):
            consumed.append(item)
            yield item

    vocabulary = CharacterVocabulary.from_texts(texts())
    assert vocabulary.id_to_token == ("[PAD]", "[UNK]", "a", "b", "c")
    assert consumed == ["ab", "bc"]


def test_vocabulary_reuses_unicode_normalization() -> None:
    vocabulary = CharacterVocabulary.from_texts(["e\u0301", "é"])
    assert vocabulary.id_to_token == ("[PAD]", "[UNK]", "é")
    assert normalize_text("e\u0301") == "é"


def test_vocabulary_normalizes_whitespace_and_nfc_before_counting() -> None:
    vocabulary = CharacterVocabulary.from_texts(["a\u00a0b", "A\u212b"])
    assert " " in vocabulary.token_to_id
    assert "\u00a0" not in vocabulary.token_to_id
    assert "\u212b" not in vocabulary.token_to_id
    assert "Å" in vocabulary.token_to_id


def test_vocabulary_accepts_valid_unicode_format_and_compatibility_characters() -> None:
    text = " \u200b\u200c\u200d\u0338\u0301ﬁ😀𐐷"
    vocabulary = CharacterVocabulary.from_texts([text])
    for character in normalize_text(text):
        assert vocabulary.get_id(character) >= 2
    assert unicodedata.normalize("NFC", "ﬁ") == "ﬁ"


@pytest.mark.parametrize(
    "text",
    [
        "Aaá",
        " !?.,;:()[]{}",
        "Русский Ελληνικά العربية עברית हिन्दी 中文 日本語 한국어",
        "😀𐐷",
    ],
)
def test_vocabulary_preserves_code_points_and_text_features(text: str) -> None:
    vocabulary = CharacterVocabulary.from_texts([text])
    assert set(vocabulary.id_to_token[2:]) == set(normalize_text(text))


def test_vocabulary_treats_literal_special_token_spellings_as_characters() -> None:
    vocabulary = CharacterVocabulary.from_texts(["[PAD] [UNK]"])
    for character in "[PAD] [UNK]":
        assert vocabulary.get_id(character) >= 2
    assert vocabulary.get_token(vocabulary.PAD_ID) == "[PAD]"
    assert vocabulary.get_token(vocabulary.UNK_ID) == "[UNK]"


def test_unknown_lookup_does_not_extend_vocabulary() -> None:
    vocabulary = CharacterVocabulary.from_texts(["abc"])
    original_tokens = vocabulary.id_to_token
    assert vocabulary.get_id("z") == vocabulary.UNK_ID
    assert vocabulary.id_to_token == original_tokens
    assert "z" not in vocabulary.token_to_id


@pytest.mark.parametrize("value", [None, 42, b"a"])
def test_vocabulary_get_id_rejects_non_string(value: object) -> None:
    vocabulary = CharacterVocabulary.from_texts(["a"])
    with pytest.raises(TypeError, match="character must be str"):
        vocabulary.get_id(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["", "ab", "😀😀", "[PAD]"])
def test_vocabulary_get_id_requires_one_code_point(value: str) -> None:
    vocabulary = CharacterVocabulary.from_texts(["a"])
    with pytest.raises(ValueError, match="exactly one Unicode code point"):
        vocabulary.get_id(value)


@pytest.mark.parametrize("value", [-1, 3])
def test_vocabulary_get_token_rejects_negative_and_unknown_ids(value: int) -> None:
    vocabulary = CharacterVocabulary.from_texts(["a"])
    with pytest.raises(IndexError, match="outside the vocabulary"):
        vocabulary.get_token(value)


@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_vocabulary_get_token_rejects_invalid_id_types(value: object) -> None:
    vocabulary = CharacterVocabulary.from_texts(["a"])
    with pytest.raises(TypeError, match="token_id must be an integer"):
        vocabulary.get_token(value)  # type: ignore[arg-type]


def test_vocabulary_exposes_immutable_mappings_and_tokens() -> None:
    vocabulary = CharacterVocabulary.from_texts(["ab"])
    with pytest.raises(TypeError):
        vocabulary.token_to_id["a"] = 100  # type: ignore[index]
    with pytest.raises(TypeError):
        vocabulary.id_to_token[0] = "changed"  # type: ignore[index]


@pytest.mark.parametrize("character", ["\t", "\u00a0", "\u2028", "\u212b", "\ud800"])
def test_vocabulary_constructor_rejects_invalid_code_points(character: str) -> None:
    with pytest.raises(ValueError):
        CharacterVocabulary(("[PAD]", "[UNK]", character))


@pytest.mark.parametrize("character", ["\t", "\u00a0", "\u212b", "\ud800"])
def test_vocabulary_lookup_rejects_characters_outside_its_invariants(
    character: str,
) -> None:
    vocabulary = CharacterVocabulary.from_texts(["abc"])
    with pytest.raises(ValueError):
        vocabulary.get_id(character)


@pytest.mark.parametrize("text", ["a\ud800b", "\udfff"])
def test_vocabulary_builder_rejects_isolated_surrogates(text: str) -> None:
    with pytest.raises(ValueError, match="isolated surrogate"):
        CharacterVocabulary.from_texts([text])


@pytest.mark.parametrize(
    ("texts", "kwargs", "error", "message"),
    [
        (None, {}, TypeError, "iterable of strings"),
        ("abc", {}, TypeError, "not a single str"),
        (42, {}, TypeError, "iterable of strings"),
        ([], {}, ValueError, "at least one training text"),
        (["", " \t"], {}, ValueError, "empty after normalization"),
        (["ok", None], {}, TypeError, "must be str"),
        (["x"], {"min_frequency": 2}, ValueError, "filtered out every ordinary character"),
    ],
)
def test_vocabulary_rejects_invalid_training_inputs(
    texts: object,
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        CharacterVocabulary.from_texts(texts, **kwargs)  # type: ignore[arg-type]


def test_vocabulary_json_round_trip_and_schema(tmp_path) -> None:
    vocabulary = CharacterVocabulary.from_texts(["éa", "a"], min_frequency=2)
    path = tmp_path / "vocabulary.json"
    vocabulary.save(path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {
        "schema_version": 1,
        "min_frequency": 2,
        "id_to_token": ["[PAD]", "[UNK]", "a"],
    }
    restored = CharacterVocabulary.load(path)
    assert restored == vocabulary
    assert dict(restored.token_to_id) == dict(vocabulary.token_to_id)


def test_vocabulary_json_round_trip_preserves_unicode_code_points(tmp_path) -> None:
    vocabulary = CharacterVocabulary.from_texts(["é 😀 ﬁ 𐐷"])
    path = tmp_path / "unicode-vocabulary.json"
    vocabulary.save(path)
    restored = CharacterVocabulary.load(path)
    assert restored.id_to_token == vocabulary.id_to_token
    assert {"é", "😀", "ﬁ", "𐐷"}.issubset(restored.token_to_id)


def test_vocabulary_json_serialization_is_deterministic(tmp_path) -> None:
    vocabulary = CharacterVocabulary.from_texts(["😀éa"])
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    vocabulary.save(first)
    vocabulary.save(second)
    assert first.read_bytes() == second.read_bytes()
    assert "😀" in first.read_text(encoding="utf-8")
    content = first.read_bytes()
    assert b"\r" not in content
    assert content.endswith(b"\n")
    content.decode("utf-8")


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        '{"schema_version": 2, "min_frequency": 1, "id_to_token": ["[PAD]", "[UNK]", "a"]}',
        '{"schema_version": true, "min_frequency": 1, "id_to_token": ["[PAD]", "[UNK]", "a"]}',
        '{"schema_version": 1, "min_frequency": 0, "id_to_token": ["[PAD]", "[UNK]", "a"]}',
        '{"schema_version": 1, "min_frequency": 1, "id_to_token": ["[UNK]", "[PAD]", "a"]}',
        '{"schema_version": 1, "min_frequency": 1, "id_to_token": ["[PAD]", "[UNK]", "b", "a"]}',
        '{"schema_version": 1, "min_frequency": 1, "id_to_token": ["[PAD]", "[UNK]"]}',
        '{"schema_version": 1, "min_frequency": 1, "id_to_token": ["[PAD]", "[UNK]", "ab"]}',
        '{"schema_version": 1, "min_frequency": 1, "id_to_token": ["[PAD]", "[UNK]", "a", "a"]}',
        '{"schema_version": 1, "min_frequency": 1, "id_to_token": ["[PAD]", "[UNK]", 3]}',
        (
            '{"schema_version": 1, "min_frequency": 1, '
            '"id_to_token": ["[PAD]", "[UNK]", "a"], "extra": 1}'
        ),
        (
            '{"schema_version": 1, "schema_version": 1, "min_frequency": 1, '
            '"id_to_token": ["[PAD]", "[UNK]", "a"]}'
        ),
        json.dumps(
            {
                "schema_version": 1,
                "min_frequency": 1,
                "id_to_token": ["[PAD]", "[UNK]", "\ud800"],
            }
        ),
    ],
)
def test_vocabulary_rejects_invalid_json_artifacts(tmp_path, payload: str) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        CharacterVocabulary.load(path)


@pytest.mark.parametrize("character", ["\t", "\u00a0", "\u212b", "\ud800"])
def test_vocabulary_load_rejects_non_normalized_or_invalid_characters(
    tmp_path, character: str
) -> None:
    path = tmp_path / "invalid-character.json"
    payload = {
        "schema_version": 1,
        "min_frequency": 1,
        "id_to_token": ["[PAD]", "[UNK]", character],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        CharacterVocabulary.load(path)


def test_vocabulary_rejects_invalid_utf8_json(tmp_path) -> None:
    path = tmp_path / "invalid-encoding.json"
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="Could not read valid vocabulary JSON"):
        CharacterVocabulary.load(path)
