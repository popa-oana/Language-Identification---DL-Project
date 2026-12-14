"""Tests for truncation, dynamic padding, and attention-mask collation."""

from __future__ import annotations

import pytest

from language_identification.data import PaddedBatch, collate_token_sequences
from language_identification.preprocessing import (
    CharacterLevelTokenizer,
    CharacterVocabulary,
)


def test_collate_applies_prefix_truncation_dynamic_padding_and_masks() -> None:
    result = collate_token_sequences(
        [[4, 7, 9, 3, 8], [6, 2, 5], [8, 4, 3, 7]],
        vocab_size=10,
        max_length=4,
    )

    assert isinstance(result, PaddedBatch)
    assert result.input_ids == [
        [4, 7, 9, 3],
        [6, 2, 5, 0],
        [8, 4, 3, 7],
    ]
    assert result.attention_mask == [
        [True, True, True, True],
        [True, True, True, False],
        [True, True, True, True],
    ]
    assert result.original_lengths == [5, 3, 4]
    assert result.lengths == [4, 3, 4]


def test_collate_uses_dynamic_length_instead_of_padding_to_max_length() -> None:
    result = collate_token_sequences([[2, 3], [4]], vocab_size=8, max_length=512)
    assert len(result.input_ids[0]) == len(result.input_ids[1]) == 2
    assert result.input_ids == [[2, 3], [4, 0]]


def test_collate_preserves_order_for_a_single_sequence() -> None:
    result = collate_token_sequences([[7, 4, 6]], vocab_size=8)
    assert result.input_ids == [[7, 4, 6]]
    assert result.attention_mask == [[True, True, True]]
    assert result.original_lengths == [3]
    assert result.lengths == [3]


def test_collate_equal_length_sequences_need_no_padding() -> None:
    result = collate_token_sequences([[2, 3], [4, 5]], vocab_size=8)
    assert result.input_ids == [[2, 3], [4, 5]]
    assert result.attention_mask == [[True, True], [True, True]]


@pytest.mark.parametrize("max_length", [1, 128, 256, 512, 1024])
def test_collate_respects_configured_max_length(max_length: int) -> None:
    result = collate_token_sequences(
        [[2] * (max_length + 7), [3] * 2],
        vocab_size=5,
        max_length=max_length,
    )
    assert result.lengths == [max_length, min(max_length, 2)]
    assert all(len(row) == max_length for row in result.input_ids)


@pytest.mark.parametrize(
    ("max_length", "expected"),
    [
        (1, [[2], [3]]),
        (3, [[2, 3, 4], [3, 0, 0]]),
        (5, [[2, 3, 4, 5, 6], [3, 0, 0, 0, 0]]),
    ],
)
def test_collate_keeps_prefix_and_right_pads(
    max_length: int, expected: list[list[int]]
) -> None:
    result = collate_token_sequences([[2, 3, 4, 5, 6], [3]], vocab_size=8, max_length=max_length)
    assert result.input_ids == expected


def test_unk_positions_are_valid_true_attention_positions() -> None:
    result = collate_token_sequences([[1, 1], [2]], vocab_size=4)
    assert result.input_ids == [[1, 1], [2, 0]]
    assert result.attention_mask == [[True, True], [True, False]]
    assert all(type(value) is bool for row in result.attention_mask for value in row)


def test_collate_satisfies_batch_shape_and_length_invariants() -> None:
    result = collate_token_sequences(
        [[1, 3, 2, 4], [7, 6], [5, 5, 5]], vocab_size=8, max_length=3
    )
    assert len(result.input_ids) == len(result.attention_mask) == 3
    assert all(len(row) == 3 for row in result.input_ids)
    assert all(len(mask) == 3 for mask in result.attention_mask)
    for ids, mask, original_length, length in zip(
        result.input_ids,
        result.attention_mask,
        result.original_lengths,
        result.lengths,
        strict=True,
    ):
        assert 0 < length <= 3
        assert length <= original_length
        assert sum(mask) == length
        assert all(
            (token_id != CharacterVocabulary.PAD_ID) == is_valid
            for token_id, is_valid in zip(ids, mask, strict=True)
        )


def test_collate_validates_ids_after_the_truncation_boundary() -> None:
    with pytest.raises(ValueError, match=r"outside \[0, 5\)"):
        collate_token_sequences([[2, 3, 9]], vocab_size=5, max_length=1)


@pytest.mark.parametrize("bad_id", [-1, 5, 1.5, True, None, "2"])
def test_collate_rejects_invalid_ids(bad_id: object) -> None:
    error = TypeError if type(bad_id) is not int else ValueError
    with pytest.raises(error):
        collate_token_sequences([[2, bad_id]], vocab_size=5)  # type: ignore[list-item]


def test_collate_rejects_pad_in_unpadded_input() -> None:
    with pytest.raises(ValueError, match="already contains PAD_ID"):
        collate_token_sequences([[2, 0]], vocab_size=5, max_length=1)


@pytest.mark.parametrize("vocab_size", [0, 1, 2, -1])
def test_collate_rejects_vocab_sizes_without_required_ids(vocab_size: int) -> None:
    with pytest.raises(ValueError, match="include PAD, UNK"):
        collate_token_sequences([[1]], vocab_size=vocab_size)


@pytest.mark.parametrize("vocab_size", [True, 3.0, "3", None])
def test_collate_rejects_non_integer_vocab_sizes(vocab_size: object) -> None:
    with pytest.raises(TypeError, match="vocab_size must be an integer"):
        collate_token_sequences([[1]], vocab_size=vocab_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_length", [0, -1, 1.5, True, "4", None])
def test_collate_rejects_invalid_max_lengths(max_length: object) -> None:
    error = TypeError if type(max_length) is not int else ValueError
    with pytest.raises(error, match="max_length"):
        collate_token_sequences(
            [[1]], vocab_size=3, max_length=max_length  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("sequences", [[], (), "12", b"\x02", bytearray(b"\x02"), None])
def test_collate_rejects_invalid_or_empty_batches(sequences: object) -> None:
    error = (
        TypeError
        if isinstance(sequences, (str, bytes, bytearray)) or sequences is None
        else ValueError
    )
    with pytest.raises(error):
        collate_token_sequences(sequences, vocab_size=5)  # type: ignore[arg-type]


@pytest.mark.parametrize("sequence", [[], (), "12", b"\x02", bytearray(b"\x02"), None])
def test_collate_rejects_empty_or_invalid_sequences(sequence: object) -> None:
    error = (
        TypeError
        if isinstance(sequence, (str, bytes, bytearray)) or sequence is None
        else ValueError
    )
    with pytest.raises(error):
        collate_token_sequences([sequence], vocab_size=5)  # type: ignore[list-item]


def test_collate_accepts_one_pass_batch_and_sequence_generators() -> None:
    consumed: list[tuple[int, ...]] = []

    def batch():
        for values in ((2, 3), (4,)):
            consumed.append(values)
            yield (value for value in values)

    result = collate_token_sequences(batch(), vocab_size=6)
    assert result.input_ids == [[2, 3], [4, 0]]
    assert consumed == [(2, 3), (4,)]


def test_collate_does_not_modify_original_sequences() -> None:
    first = [2, 3, 4]
    second = [5]
    originals = (first.copy(), second.copy())
    collate_token_sequences([first, second], vocab_size=8, max_length=2)
    assert (first, second) == originals


def test_successive_batches_are_independent_and_deterministic() -> None:
    short_batch = [[2], [3, 4]]
    long_batch = [[4, 5, 6, 7]]
    expected_short = collate_token_sequences(short_batch, vocab_size=8)
    assert len(collate_token_sequences(long_batch, vocab_size=8).input_ids[0]) == 4
    assert collate_token_sequences(short_batch, vocab_size=8) == expected_short
    assert len(expected_short.input_ids[0]) == 2


def test_collation_pipeline_integrates_tokenizer_and_unicode_normalization() -> None:
    vocabulary = CharacterVocabulary.from_texts(["café 中文"])
    tokenizer = CharacterLevelTokenizer(vocabulary)
    source_texts = [" cafe\u0301\t\u00a0中文 ", "zz"]
    original_texts = source_texts.copy()
    encoded = [tokenizer.encode(text) for text in source_texts]

    result = collate_token_sequences(encoded, vocab_size=vocabulary.size, max_length=5)

    assert result.input_ids == [[4, 3, 5, 6, 2], [1, 1, 0, 0, 0]]
    assert result.attention_mask == [
        [True, True, True, True, True],
        [True, True, False, False, False],
    ]
    assert result.original_lengths == [7, 2]
    assert result.lengths == [5, 2]
    assert source_texts == original_texts
