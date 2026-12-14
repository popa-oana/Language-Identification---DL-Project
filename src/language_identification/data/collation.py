"""Validate, truncate, dynamically pad, and mask token-ID sequences."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from language_identification.preprocessing.vocabulary import CharacterVocabulary


@dataclass(frozen=True, slots=True)
class PaddedBatch:
    """Python-list batch ready for later conversion to framework tensors.

    ``attention_mask`` uses True for real token positions and False for added
    padding. This is the inverse of PyTorch Transformer's
    ``src_key_padding_mask`` convention; convert later with ``~mask``.
    This batch representation does not construct a causal attention mask.
    """

    input_ids: list[list[int]]
    attention_mask: list[list[bool]]
    original_lengths: list[int]
    lengths: list[int]


def _validate_positive_integer(value: int, *, name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not a boolean or other type.")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def collate_token_sequences(
    sequences: Iterable[Iterable[int]],
    *,
    vocab_size: int,
    max_length: int = 512,
) -> PaddedBatch:
    """Validate and collate unpadded token sequences with prefix truncation.

    Inputs are consumed once. Every ID is validated, including IDs after the
    truncation boundary. Sequences are truncated to their first ``max_length``
    IDs and right-padded to the longest effective sequence in this batch.

    Args:
        sequences: Non-empty iterable of non-empty, unpadded integer sequences.
        vocab_size: Vocabulary size; valid IDs are in ``[0, vocab_size)``.
        max_length: Positive maximum sequence length, defaulting to 512.

    Returns:
        A ``PaddedBatch`` containing IDs, a boolean attention mask, original
        lengths, and effective lengths before padding.

    Raises:
        TypeError: If a collection or value has an incompatible type.
        ValueError: If a batch or sequence is empty, the vocabulary size or
            maximum length is invalid, or an ID is PAD or outside the vocabulary.
    """
    _validate_positive_integer(max_length, name="max_length")
    if type(vocab_size) is not int:
        raise TypeError("vocab_size must be an integer, not a boolean or other type.")
    if vocab_size <= CharacterVocabulary.UNK_ID + 1:
        raise ValueError("vocab_size must include PAD, UNK, and at least one character.")

    if isinstance(sequences, (str, bytes, bytearray)):
        raise TypeError("sequences must be an iterable of token sequences.")
    try:
        batch_iterator = iter(sequences)
    except TypeError as exc:
        raise TypeError("sequences must be an iterable of token sequences.") from exc

    prefixes: list[list[int]] = []
    original_lengths: list[int] = []
    effective_lengths: list[int] = []

    for sequence_index, sequence in enumerate(batch_iterator):
        if isinstance(sequence, (str, bytes, bytearray)):
            raise TypeError(
                f"Sequence at position {sequence_index} must be an iterable of integer IDs."
            )
        try:
            sequence_iterator = iter(sequence)
        except TypeError as exc:
            raise TypeError(
                f"Sequence at position {sequence_index} must be iterable."
            ) from exc

        prefix: list[int] = []
        original_length = 0
        for token_position, token_id in enumerate(sequence_iterator):
            if type(token_id) is not int:
                raise TypeError(
                    f"Token ID at sequence {sequence_index}, position {token_position} "
                    "must be an integer, not a boolean or other type."
                )
            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    f"Token ID {token_id} at sequence {sequence_index}, "
                    f"position {token_position} is outside [0, {vocab_size})."
                )
            if token_id == CharacterVocabulary.PAD_ID:
                raise ValueError(
                    f"Input sequence {sequence_index} already contains PAD_ID."
                )
            if original_length < max_length:
                prefix.append(token_id)
            original_length += 1

        if original_length == 0:
            raise ValueError(f"Input sequence at position {sequence_index} is empty.")
        prefixes.append(prefix)
        original_lengths.append(original_length)
        effective_lengths.append(len(prefix))

    if not prefixes:
        raise ValueError("sequences must contain at least one token sequence.")

    batch_length = max(effective_lengths)
    pad_id = CharacterVocabulary.PAD_ID
    input_ids = [
        prefix + [pad_id] * (batch_length - len(prefix))
        for prefix in prefixes
    ]
    attention_mask = [
        [True] * length + [False] * (batch_length - length)
        for length in effective_lengths
    ]
    return PaddedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        original_lengths=original_lengths,
        lengths=effective_lengths,
    )
