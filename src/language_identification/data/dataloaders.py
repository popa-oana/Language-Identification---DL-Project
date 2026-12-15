"""PyTorch tensor collation and deterministic experiment DataLoader setup."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from typing import TypedDict

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from language_identification.data.collation import collate_token_sequences
from language_identification.data.dataset import EncodedSample, LanguageIdentificationDataset
from language_identification.data.pipeline import ExperimentDatasets
from language_identification.preprocessing.vocabulary import CharacterVocabulary


class LanguageIdentificationBatch(TypedDict):
    """Tensor fields and source IDs returned by the PyTorch collator."""

    input_ids: Tensor
    attention_mask: Tensor
    labels: Tensor
    original_lengths: Tensor
    lengths: Tensor
    sample_ids: list[str]


@dataclass(frozen=True, slots=True)
class LanguageIdentificationCollator:
    """Convert encoded samples to CPU tensors using approved collation logic."""

    vocab_size: int
    num_classes: int
    max_length: int = 512

    def __post_init__(self) -> None:
        _validate_positive_integer(self.vocab_size, name="vocab_size")
        if self.vocab_size <= CharacterVocabulary.UNK_ID + 1:
            raise ValueError(
                "vocab_size must include PAD, UNK, and at least one character."
            )
        _validate_positive_integer(self.num_classes, name="num_classes")
        _validate_positive_integer(self.max_length, name="max_length")

    def __call__(self, samples: Iterable[EncodedSample]) -> LanguageIdentificationBatch:
        """Pad a batch and convert its fields to CPU tensors."""
        if isinstance(samples, (str, bytes, bytearray)):
            raise TypeError("samples must be an iterable of EncodedSample objects.")
        try:
            batch = tuple(samples)
        except TypeError as exc:
            raise TypeError("samples must be an iterable of EncodedSample objects.") from exc
        if not batch:
            raise ValueError("Cannot collate an empty batch.")

        sample_ids: list[str] = []
        label_ids: list[int] = []
        for position, sample in enumerate(batch):
            if not isinstance(sample, EncodedSample):
                raise TypeError(
                    f"Batch item at position {position} must be an EncodedSample."
                )
            if not isinstance(sample.sample_id, str) or not sample.sample_id:
                raise ValueError(f"Batch item at position {position} has an invalid sample_id.")
            if type(sample.label_id) is not int:
                raise TypeError(
                    f"Label ID for sample {sample.sample_id!r} must be an integer."
                )
            if not 0 <= sample.label_id < self.num_classes:
                raise ValueError(
                    f"Label ID {sample.label_id} for sample {sample.sample_id!r} "
                    f"is outside [0, {self.num_classes})."
                )
            sample_ids.append(sample.sample_id)
            label_ids.append(sample.label_id)

        padded = collate_token_sequences(
            (sample.input_ids for sample in batch),
            vocab_size=self.vocab_size,
            max_length=self.max_length,
        )
        return {
            "input_ids": torch.tensor(padded.input_ids, dtype=torch.long, device="cpu"),
            "attention_mask": torch.tensor(
                padded.attention_mask, dtype=torch.bool, device="cpu"
            ),
            "labels": torch.tensor(label_ids, dtype=torch.long, device="cpu"),
            "original_lengths": torch.tensor(
                padded.original_lengths, dtype=torch.long, device="cpu"
            ),
            "lengths": torch.tensor(padded.lengths, dtype=torch.long, device="cpu"),
            "sample_ids": sample_ids,
        }


@dataclass(frozen=True, slots=True)
class ExperimentDataLoaders:
    """Training, validation, and two evaluation DataLoaders for one scope."""

    training: DataLoader[LanguageIdentificationBatch]
    validation: DataLoader[LanguageIdentificationBatch]
    official_test: DataLoader[LanguageIdentificationBatch]
    non_overlapping_test: DataLoader[LanguageIdentificationBatch]


def _validate_positive_integer(value: int, *, name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not a boolean or other type.")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _create_loader(
    dataset: LanguageIdentificationDataset,
    *,
    collator: LanguageIdentificationCollator,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    worker_timeout: float,
    seed: int,
    multiprocessing_context: str | BaseContext | None,
) -> DataLoader[LanguageIdentificationBatch]:
    """Construct one loader with a fresh dedicated generator."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        timeout=worker_timeout if num_workers > 0 else 0,
        multiprocessing_context=multiprocessing_context,
    )


def build_data_loaders(
    datasets: ExperimentDatasets,
    *,
    batch_size: int = 32,
    max_length: int = 512,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    worker_timeout: float = 30.0,
    multiprocessing_context: str | BaseContext | None = None,
) -> ExperimentDataLoaders:
    """Create deterministic DataLoaders with training-only shuffling.

    Every loader receives its own CPU ``torch.Generator``. Defaults are initial
    configurable settings, not experimentally selected hyperparameters.
    Worker timeout is bounded when workers are enabled so failed workers do not
    leave an unbounded wait in the training process.
    Given the same PyTorch version, platform, configuration, and loader
    construction order, dedicated generators provide reproducible sample order.
    PyTorch does not guarantee bitwise-identical random sequences across
    versions or platforms.
    """
    if not isinstance(datasets, ExperimentDatasets):
        raise TypeError("datasets must be an ExperimentDatasets instance.")
    _validate_positive_integer(batch_size, name="batch_size")
    _validate_positive_integer(max_length, name="max_length")
    if type(seed) is not int:
        raise TypeError("seed must be an integer, not a boolean or other type.")
    maximum_seed = (1 << 64) - 4
    if not 0 <= seed <= maximum_seed:
        raise ValueError(
            f"seed must be between 0 and {maximum_seed} inclusive so all "
            "four DataLoader generators accept their seeds."
        )
    if type(num_workers) is not int:
        raise TypeError("num_workers must be an integer, not a boolean or other type.")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative.")
    if type(pin_memory) is not bool:
        raise TypeError("pin_memory must be a boolean.")
    if isinstance(worker_timeout, bool) or not isinstance(worker_timeout, (int, float)):
        raise TypeError("worker_timeout must be a positive finite number.")
    if not math.isfinite(worker_timeout) or worker_timeout <= 0:
        raise ValueError("worker_timeout must be a positive finite number.")
    if num_workers == 0 and multiprocessing_context is not None:
        raise ValueError("multiprocessing_context requires num_workers greater than zero.")
    if multiprocessing_context is not None and not isinstance(
        multiprocessing_context, (str, BaseContext)
    ):
        raise TypeError("multiprocessing_context must be a context name or BaseContext.")

    partitions = (
        datasets.training,
        datasets.validation,
        datasets.official_test,
        datasets.non_overlapping_test,
    )
    if datasets.tokenizer.vocabulary is not datasets.vocabulary:
        raise ValueError(
            "Experiment vocabulary must be the same object used by its tokenizer."
        )
    for partition in partitions:
        if not isinstance(partition, LanguageIdentificationDataset):
            raise TypeError("All experiment partitions must be LanguageIdentificationDataset.")
        if (
            partition.tokenizer is not datasets.tokenizer
            or partition.label_encoder is not datasets.label_encoder
        ):
            raise ValueError("All partitions must share the experiment's fixed mappings.")

    collator = LanguageIdentificationCollator(
        vocab_size=datasets.vocabulary.size,
        num_classes=datasets.label_encoder.num_classes,
        max_length=max_length,
    )

    return ExperimentDataLoaders(
        training=_create_loader(
            datasets.training,
            collator=collator,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_timeout=worker_timeout,
            seed=seed,
            multiprocessing_context=multiprocessing_context,
        ),
        validation=_create_loader(
            datasets.validation,
            collator=collator,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_timeout=worker_timeout,
            seed=seed + 1,
            multiprocessing_context=multiprocessing_context,
        ),
        official_test=_create_loader(
            datasets.official_test,
            collator=collator,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_timeout=worker_timeout,
            seed=seed + 2,
            multiprocessing_context=multiprocessing_context,
        ),
        non_overlapping_test=_create_loader(
            datasets.non_overlapping_test,
            collator=collator,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_timeout=worker_timeout,
            seed=seed + 3,
            multiprocessing_context=multiprocessing_context,
        ),
    )
