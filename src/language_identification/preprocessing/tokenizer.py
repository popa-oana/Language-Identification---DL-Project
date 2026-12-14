"""Character-level encoding and diagnostic decoding for normalized text."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from language_identification.preprocessing.normalization import normalize_text
from language_identification.preprocessing.vocabulary import CharacterVocabulary


def _contains_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(character) <= 0xDFFF for character in text)


@dataclass(frozen=True, slots=True)
class CharacterLevelTokenizer:
    """Encode normalized Unicode code points with a fixed vocabulary.

    Decoding is diagnostic rather than lossless: unknown IDs are rendered as
    the literal ``[UNK]`` and cannot recover the original unknown character.
    """

    vocabulary: CharacterVocabulary

    def __post_init__(self) -> None:
        if not isinstance(self.vocabulary, CharacterVocabulary):
            raise TypeError("vocabulary must be a CharacterVocabulary instance.")

    def encode(self, text: str) -> list[int]:
        """Normalize text and return one vocabulary ID per Unicode code point.

        No special boundary tokens, padding, or truncation are applied.

        Args:
            text: Original input text to normalize and encode.

        Returns:
            Character IDs in normalized text order. Unknown valid characters
            are represented by the vocabulary's UNK ID.

        Raises:
            TypeError: If ``text`` is not a string.
            ValueError: If the input contains an isolated surrogate or is empty
                after normalization.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}.")
        if _contains_surrogate(text):
            raise ValueError("text contains an isolated surrogate code point.")

        normalized = normalize_text(text)
        if not normalized:
            raise ValueError("text must not be empty after normalization.")
        return [self.vocabulary.get_id(character) for character in normalized]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Render IDs as text without normalization or lossy recovery.

        Known character IDs are reconstructed exactly. UNK IDs become the
        literal ``[UNK]`` marker; this output is diagnostic and is not a
        reversible serialization of the IDs or original text.

        Args:
            token_ids: A one-pass iterable of vocabulary IDs.

        Returns:
            The concatenated character tokens, or an empty string for an empty
            iterable.

        Raises:
            TypeError: If ``token_ids`` is not an iterable of integer IDs, or
                if an item has an incompatible type.
            ValueError: If PAD appears in the unpadded sequence.
            IndexError: If an ID is negative or outside the vocabulary.
        """
        if isinstance(token_ids, (str, bytes, bytearray)):
            raise TypeError("token_ids must be an iterable of integer IDs.")
        try:
            iterator = iter(token_ids)
        except TypeError as exc:
            raise TypeError("token_ids must be an iterable of integer IDs.") from exc

        decoded: list[str] = []
        for token_id in iterator:
            token = self.vocabulary.get_token(token_id)
            if token_id == self.vocabulary.PAD_ID:
                raise ValueError("PAD_ID is not valid in an unpadded token sequence.")
            decoded.append(token)
        return "".join(decoded)
