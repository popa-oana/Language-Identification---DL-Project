"""Tests for deterministic WiLI language-label encoding."""

from __future__ import annotations

import json

import pytest

from language_identification.preprocessing import CharacterVocabulary, LanguageLabelEncoder


def test_label_encoder_builds_lexicographic_mapping() -> None:
    encoder = LanguageLabelEncoder.from_labels(["zh-yue", "nan", "be-tarask", "nan"])
    assert encoder.id_to_label == ("be-tarask", "nan", "zh-yue")
    assert encoder.label_to_id == {"be-tarask": 0, "nan": 1, "zh-yue": 2}
    assert encoder.num_classes == len(encoder) == 3


def test_label_encoder_is_independent_of_input_order_and_frequency() -> None:
    first = LanguageLabelEncoder.from_labels(["roa-tara", "nds-nl", "nan", "nan"])
    second = LanguageLabelEncoder.from_labels(["nan", "nan", "nds-nl", "roa-tara"])
    assert first.id_to_label == second.id_to_label


def test_label_encoder_preserves_wili_special_labels() -> None:
    labels = ["nan", "be-tarask", "nds-nl", "roa-tara", "zh-yue"]
    encoder = LanguageLabelEncoder.from_labels(labels, expected_labels=set(labels))
    assert set(encoder.id_to_label) == set(labels)
    assert encoder.get_label(encoder.get_id("nan")) == "nan"


def test_expected_scope_validates_without_adding_unobserved_labels() -> None:
    encoder = LanguageLabelEncoder.from_labels(["eng", "fra"], expected_labels={"eng", "fra"})
    assert encoder.id_to_label == ("eng", "fra")


@pytest.mark.parametrize(
    ("labels", "expected", "message"),
    [
        (["eng"], {"eng", "fra"}, r"missing=\['fra'\]"),
        (["eng", "fra"], {"eng"}, r"unexpected=\['fra'\]"),
    ],
)
def test_expected_scope_requires_exact_observed_coverage(
    labels: list[str], expected: set[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        LanguageLabelEncoder.from_labels(labels, expected_labels=expected)


def test_label_encoder_accepts_one_pass_generators() -> None:
    consumed: list[str] = []

    def labels():
        for label in ("nan", "eng"):
            consumed.append(label)
            yield label

    encoder = LanguageLabelEncoder.from_labels(labels())
    assert encoder.id_to_label == ("eng", "nan")
    assert consumed == ["nan", "eng"]


@pytest.mark.parametrize(
    ("labels", "expected_labels", "error", "message"),
    [
        ("eng", None, TypeError, "not a single str"),
        (None, None, TypeError, "iterable of strings"),
        ([], None, ValueError, "at least one training label"),
        (["eng"], "eng", TypeError, "not a single str"),
        (["eng"], [], ValueError, "must not be empty"),
    ],
)
def test_label_encoder_rejects_invalid_collections(
    labels: object,
    expected_labels: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        LanguageLabelEncoder.from_labels(  # type: ignore[arg-type]
            labels, expected_labels=expected_labels  # type: ignore[arg-type]
        )


def test_unknown_label_does_not_extend_mapping() -> None:
    encoder = LanguageLabelEncoder.from_labels(["eng", "fra"])
    original_labels = encoder.id_to_label
    with pytest.raises(KeyError, match="Unknown language label"):
        encoder.get_id("deu")
    assert encoder.id_to_label == original_labels


@pytest.mark.parametrize("value", [None, 42, b"eng", "ENG", " eng", "eng ", "x"])
def test_label_encoder_rejects_invalid_labels(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        LanguageLabelEncoder.from_labels([value])  # type: ignore[list-item]


@pytest.mark.parametrize("value", [None, 1.0, True])
def test_get_id_rejects_invalid_label_types(value: object) -> None:
    encoder = LanguageLabelEncoder.from_labels(["eng"])
    with pytest.raises(TypeError, match="must be str"):
        encoder.get_id(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-1, 1])
def test_get_label_rejects_negative_and_unknown_ids(value: int) -> None:
    encoder = LanguageLabelEncoder.from_labels(["eng"])
    with pytest.raises(IndexError, match="outside the label mapping"):
        encoder.get_label(value)


@pytest.mark.parametrize("value", [True, 0.0, "0", None])
def test_get_label_rejects_invalid_id_types(value: object) -> None:
    encoder = LanguageLabelEncoder.from_labels(["eng"])
    with pytest.raises(TypeError, match="class_id must be an integer"):
        encoder.get_label(value)  # type: ignore[arg-type]


def test_label_encoder_exposes_immutable_mapping() -> None:
    encoder = LanguageLabelEncoder.from_labels(["eng", "fra"])
    with pytest.raises(TypeError):
        encoder.label_to_id["eng"] = 100  # type: ignore[index]
    with pytest.raises(TypeError):
        encoder.id_to_label[0] = "deu"  # type: ignore[index]


def test_label_encoder_json_round_trip_and_schema(tmp_path) -> None:
    encoder = LanguageLabelEncoder.from_labels(["nan", "be-tarask", "zh-yue"])
    path = tmp_path / "labels.json"
    encoder.save(path)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "id_to_label": ["be-tarask", "nan", "zh-yue"],
    }
    restored = LanguageLabelEncoder.load(path)
    assert restored == encoder
    assert dict(restored.label_to_id) == dict(encoder.label_to_id)


def test_label_encoder_json_serialization_is_deterministic(tmp_path) -> None:
    encoder = LanguageLabelEncoder.from_labels(["nan", "eng"])
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    encoder.save(first)
    encoder.save(second)
    assert first.read_bytes() == second.read_bytes()
    content = first.read_bytes()
    assert b"\r" not in content
    assert content.endswith(b"\n")
    content.decode("utf-8")


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        '{"schema_version": 2, "id_to_label": ["eng"]}',
        '{"schema_version": true, "id_to_label": ["eng"]}',
        '{"schema_version": 1, "id_to_label": []}',
        '{"schema_version": 1, "id_to_label": ["fra", "eng"]}',
        '{"schema_version": 1, "id_to_label": ["eng", "eng"]}',
        '{"schema_version": 1, "id_to_label": ["ENG"]}',
        '{"schema_version": 1, "id_to_label": [3]}',
        '{"schema_version": 1, "id_to_label": ["eng"], "extra": 1}',
        '{"schema_version": 1, "schema_version": 1, "id_to_label": ["eng"]}',
    ],
)
def test_label_encoder_rejects_invalid_json_artifacts(tmp_path, payload: str) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        LanguageLabelEncoder.load(path)


def test_label_encoder_rejects_invalid_utf8_json(tmp_path) -> None:
    path = tmp_path / "invalid-encoding.json"
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="Could not read valid label mapping JSON"):
        LanguageLabelEncoder.load(path)


def test_distinct_scopes_build_independent_vocabularies_and_label_maps() -> None:
    pilot_vocabulary = CharacterVocabulary.from_texts(["abc"])
    full_vocabulary = CharacterVocabulary.from_texts(["abcd"])
    pilot_labels = LanguageLabelEncoder.from_labels(["eng", "fra"])
    full_labels = LanguageLabelEncoder.from_labels(["deu", "eng", "fra"])

    assert pilot_vocabulary.get_id("d") == pilot_vocabulary.UNK_ID
    assert full_vocabulary.get_id("d") != full_vocabulary.UNK_ID
    assert pilot_labels.id_to_label == ("eng", "fra")
    assert full_labels.id_to_label == ("deu", "eng", "fra")
