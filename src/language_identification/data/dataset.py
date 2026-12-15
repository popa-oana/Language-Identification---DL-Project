"""Map-style PyTorch dataset for on-demand language-identification encoding."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from torch.utils.data import Dataset

from language_identification.data.wili import WiliSample
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.tokenizer import CharacterLevelTokenizer


class DatasetSampleError(ValueError):
    """Raised when one source sample cannot be encoded with its sample ID."""


@dataclass(frozen=True, slots=True)
class EncodedSample:
    """One lazily encoded sample before padding or tensor conversion."""

    sample_id: str
    input_ids: list[int]
    label_id: int


@dataclass(frozen=True, slots=True, init=False)
class LanguageIdentificationDataset(Dataset[EncodedSample]):
    """Apply a fixed tokenizer and label encoder on each sample access."""

    _samples: tuple[WiliSample, ...] = field(repr=False)
    tokenizer: CharacterLevelTokenizer
    label_encoder: LanguageLabelEncoder

    def __init__(
        self,
        samples: Iterable[WiliSample],
        tokenizer: CharacterLevelTokenizer,
        label_encoder: LanguageLabelEncoder,
    ) -> None:
        if not isinstance(tokenizer, CharacterLevelTokenizer):
            raise TypeError("tokenizer must be a CharacterLevelTokenizer instance.")
        if not isinstance(label_encoder, LanguageLabelEncoder):
            raise TypeError("label_encoder must be a LanguageLabelEncoder instance.")
        if isinstance(samples, (str, bytes, bytearray)):
            raise TypeError("samples must be an iterable of WiliSample objects.")
        try:
            iterator = iter(samples)
        except TypeError as exc:
            raise TypeError("samples must be an iterable of WiliSample objects.") from exc

        snapshot: list[WiliSample] = []
        for position, sample in enumerate(iterator):
            if not isinstance(sample, WiliSample):
                raise TypeError(
                    f"Sample at position {position} must be a WiliSample instance."
                )
            if not isinstance(sample.sample_id, str) or not sample.sample_id:
                raise ValueError(f"Sample at position {position} has an invalid sample_id.")
            if not isinstance(sample.text, str):
                raise TypeError(f"Text for sample {sample.sample_id!r} must be str.")
            if not isinstance(sample.label, str):
                raise TypeError(f"Label for sample {sample.sample_id!r} must be str.")
            snapshot.append(sample)
        if not snapshot:
            raise ValueError("samples must contain at least one WiliSample.")

        object.__setattr__(self, "_samples", tuple(snapshot))
        object.__setattr__(self, "tokenizer", tokenizer)
        object.__setattr__(self, "label_encoder", label_encoder)

    @property
    def samples(self) -> tuple[WiliSample, ...]:
        """Return the immutable ordered source-sample references."""
        return self._samples

    def __len__(self) -> int:
        """Return the number of selected source samples."""
        return len(self._samples)

    def __getitem__(self, index: int) -> EncodedSample:
        """Encode one sample on demand without padding or truncation."""
        if type(index) is not int:
            raise TypeError("index must be an integer, not a boolean or other type.")
        if not 0 <= index < len(self._samples):
            raise IndexError(f"Dataset index {index} is outside [0, {len(self._samples)}).")

        sample = self._samples[index]
        try:
            input_ids = self.tokenizer.encode(sample.text)
            label_id = self.label_encoder.get_id(sample.label)
        except (TypeError, ValueError, KeyError) as exc:
            raise DatasetSampleError(
                f"Could not encode sample {sample.sample_id!r}: {exc}"
            ) from exc
        return EncodedSample(sample.sample_id, input_ids, label_id)

    def __reduce__(
        self,
    ) -> tuple[object, tuple[object, ...]]:
        """Rebuild the dataset using its validated source references and maps."""
        return type(self), (self._samples, self.tokenizer, self.label_encoder)
