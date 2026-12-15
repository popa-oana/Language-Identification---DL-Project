"""Tests for on-demand PyTorch language-identification datasets."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from language_identification.data.dataset import (
    DatasetSampleError,
    EncodedSample,
    LanguageIdentificationDataset,
)
from language_identification.data.wili import WiliSample
from language_identification.preprocessing import (
    CharacterLevelTokenizer,
    CharacterVocabulary,
    LanguageLabelEncoder,
)


def _components() -> tuple[CharacterLevelTokenizer, LanguageLabelEncoder]:
    vocabulary = CharacterVocabulary.from_texts(["ab café 😀"])
    tokenizer = CharacterLevelTokenizer(vocabulary)
    label_encoder = LanguageLabelEncoder.from_labels(["eng", "fra"])
    return tokenizer, label_encoder


def _samples() -> list[WiliSample]:
    return [
        WiliSample("train:000001", "ab café", "eng"),
        WiliSample("train:000002", "😀 café", "fra"),
    ]


@pytest.mark.parametrize(
    ("sample", "error", "message"),
    [
        (object(), TypeError, "WiliSample"),
        (WiliSample("", "text", "eng"), ValueError, "invalid sample_id"),
        (WiliSample("train:000001", None, "eng"), TypeError, "Text for sample"),
        (WiliSample("train:000001", "text", None), TypeError, "Label for sample"),
    ],
)
def test_dataset_rejects_malformed_source_records(sample, error, message) -> None:
    tokenizer, label_encoder = _components()
    with pytest.raises(error, match=message):
        LanguageIdentificationDataset([sample], tokenizer, label_encoder)


def test_dataset_length_and_on_demand_encoding() -> None:
    tokenizer, label_encoder = _components()
    samples = _samples()
    dataset = LanguageIdentificationDataset(samples, tokenizer, label_encoder)

    first = dataset[0]
    second = dataset[1]
    assert len(dataset) == 2
    assert first == EncodedSample("train:000001", tokenizer.encode("ab café"), 0)
    assert second == EncodedSample("train:000002", tokenizer.encode("😀 café"), 1)
    assert isinstance(first.input_ids, list)
    assert all(type(value) is int for value in first.input_ids)


def test_dataset_preserves_source_order_and_sample_ids() -> None:
    tokenizer, label_encoder = _components()
    dataset = LanguageIdentificationDataset(_samples(), tokenizer, label_encoder)
    assert [dataset[index].sample_id for index in range(len(dataset))] == [
        "train:000001",
        "train:000002",
    ]


def test_dataset_does_not_pad_truncate_or_cache_encoded_samples() -> None:
    long_text = "a" * 700
    vocabulary = CharacterVocabulary.from_texts([long_text])
    tokenizer = CharacterLevelTokenizer(vocabulary)
    label_encoder = LanguageLabelEncoder.from_labels(["eng"])
    dataset = LanguageIdentificationDataset(
        [WiliSample("train:000001", long_text, "eng")],
        tokenizer,
        label_encoder,
    )

    first = dataset[0]
    first.input_ids[0] = 999
    second = dataset[0]
    assert len(second.input_ids) == 700
    assert second.input_ids[0] != 999
    assert 0 not in second.input_ids


def test_dataset_maps_unseen_characters_to_unk_without_extending_vocabulary() -> None:
    vocabulary = CharacterVocabulary.from_texts(["aa"], min_frequency=2)
    tokenizer = CharacterLevelTokenizer(vocabulary)
    label_encoder = LanguageLabelEncoder.from_labels(["eng"])
    dataset = LanguageIdentificationDataset(
        [WiliSample("validation:000001", "az", "eng")],
        tokenizer,
        label_encoder,
    )
    original_tokens = vocabulary.id_to_token

    assert dataset[0].input_ids == [vocabulary.get_id("a"), vocabulary.UNK_ID]
    assert vocabulary.id_to_token == original_tokens
    assert "z" not in vocabulary.token_to_id


@pytest.mark.parametrize("index", [-1, 2])
def test_dataset_rejects_negative_and_out_of_range_indices(index: int) -> None:
    tokenizer, label_encoder = _components()
    dataset = LanguageIdentificationDataset(_samples(), tokenizer, label_encoder)
    with pytest.raises(IndexError, match="outside"):
        dataset[index]


@pytest.mark.parametrize("index", [True, 1.0, "0", None])
def test_dataset_rejects_invalid_index_types(index: object) -> None:
    tokenizer, label_encoder = _components()
    dataset = LanguageIdentificationDataset(_samples(), tokenizer, label_encoder)
    with pytest.raises(TypeError, match="index must be an integer"):
        dataset[index]  # type: ignore[index]


@pytest.mark.parametrize("samples", [[], (), "samples", b"samples", None])
def test_dataset_rejects_empty_or_invalid_sample_collections(samples: object) -> None:
    tokenizer, label_encoder = _components()
    error = TypeError if isinstance(samples, (str, bytes)) or samples is None else ValueError
    with pytest.raises(error):
        LanguageIdentificationDataset(samples, tokenizer, label_encoder)  # type: ignore[arg-type]


@pytest.mark.parametrize("tokenizer", [None, object()])
def test_dataset_rejects_incompatible_tokenizers(tokenizer: object) -> None:
    _, label_encoder = _components()
    with pytest.raises(TypeError, match="CharacterLevelTokenizer"):
        LanguageIdentificationDataset(_samples(), tokenizer, label_encoder)  # type: ignore[arg-type]


@pytest.mark.parametrize("label_encoder", [None, object()])
def test_dataset_rejects_incompatible_label_encoders(label_encoder: object) -> None:
    tokenizer, _ = _components()
    with pytest.raises(TypeError, match="LanguageLabelEncoder"):
        LanguageIdentificationDataset(_samples(), tokenizer, label_encoder)  # type: ignore[arg-type]


def test_dataset_reports_unknown_labels_with_sample_id() -> None:
    tokenizer, label_encoder = _components()
    dataset = LanguageIdentificationDataset(
        [WiliSample("validation:000042", "ab", "deu")],
        tokenizer,
        label_encoder,
    )
    with pytest.raises(DatasetSampleError, match="validation:000042"):
        dataset[0]


@pytest.mark.parametrize("text", ["", " \t ", "bad\ud800text"])
def test_dataset_reports_invalid_text_with_sample_id(text: str) -> None:
    tokenizer, label_encoder = _components()
    dataset = LanguageIdentificationDataset(
        [WiliSample("validation:000007", text, "eng")],
        tokenizer,
        label_encoder,
    )
    with pytest.raises(DatasetSampleError, match="validation:000007"):
        dataset[0]


def test_dataset_keeps_original_samples_unchanged() -> None:
    tokenizer, label_encoder = _components()
    samples = _samples()
    original = tuple(samples)
    dataset = LanguageIdentificationDataset(samples, tokenizer, label_encoder)
    dataset[0]
    assert tuple(samples) == original
    assert dataset.samples == original


@pytest.mark.parametrize(
    "value",
    [
        CharacterVocabulary.from_texts(["aabb"], min_frequency=2),
        LanguageLabelEncoder.from_labels(["nan", "eng"]),
    ],
)
def test_mapping_objects_pickle_round_trip_and_remain_immutable(value: object) -> None:
    restored = pickle.loads(pickle.dumps(value))
    assert restored == value
    mapping = restored.token_to_id if isinstance(restored, CharacterVocabulary) else restored.label_to_id
    with pytest.raises(TypeError):
        mapping["injected"] = 10


def test_tokenizer_and_dataset_pickle_round_trip() -> None:
    tokenizer, label_encoder = _components()
    dataset = LanguageIdentificationDataset(_samples(), tokenizer, label_encoder)
    restored_tokenizer = pickle.loads(pickle.dumps(tokenizer))
    restored_dataset = pickle.loads(pickle.dumps(dataset))

    assert restored_tokenizer.vocabulary == tokenizer.vocabulary
    assert restored_dataset[0] == dataset[0]
    with pytest.raises(TypeError):
        restored_tokenizer.vocabulary.token_to_id["injected"] = 10
    with pytest.raises(TypeError):
        restored_dataset.label_encoder.label_to_id["injected"] = 10


@pytest.mark.parametrize("mapping_kind", ["vocabulary", "labels"])
def test_mapping_json_bytes_survive_pickle_round_trip(
    tmp_path: Path, mapping_kind: str
) -> None:
    if mapping_kind == "vocabulary":
        original = CharacterVocabulary.from_texts(["aé🙂a"])
        restored = pickle.loads(pickle.dumps(original))
        original_path = tmp_path / "vocabulary-original.json"
        restored_path = tmp_path / "vocabulary-restored.json"
    else:
        original = LanguageLabelEncoder.from_labels(["eng", "nan"])
        restored = pickle.loads(pickle.dumps(original))
        original_path = tmp_path / "labels-original.json"
        restored_path = tmp_path / "labels-restored.json"

    original.save(original_path)
    restored.save(restored_path)
    assert original_path.read_bytes() == restored_path.read_bytes()
