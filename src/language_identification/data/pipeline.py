"""Build isolated experiment datasets from already selected manifest splits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from language_identification.data.dataset import LanguageIdentificationDataset
from language_identification.data.manifests import (
    DatasetSubset,
    ExperimentPartition,
    ExperimentScope,
    ExperimentSplits,
    ManifestSample,
)
from language_identification.data.wili import WiliSample
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.tokenizer import CharacterLevelTokenizer
from language_identification.preprocessing.vocabulary import CharacterVocabulary


@dataclass(frozen=True, slots=True)
class ExperimentDatasets:
    """Four selected partitions sharing one training-fitted set of mappings."""

    scope: ExperimentScope
    vocabulary: CharacterVocabulary
    label_encoder: LanguageLabelEncoder
    tokenizer: CharacterLevelTokenizer
    training: LanguageIdentificationDataset
    validation: LanguageIdentificationDataset
    official_test: LanguageIdentificationDataset
    non_overlapping_test: LanguageIdentificationDataset


def _unwrap_subset(
    subset: DatasetSubset,
    *,
    expected_scope: ExperimentScope,
    expected_partition: ExperimentPartition,
) -> tuple[ManifestSample, ...]:
    if not isinstance(subset, DatasetSubset):
        raise TypeError("Every experiment partition must be a DatasetSubset.")
    if subset.scope is not expected_scope or subset.partition is not expected_partition:
        raise ValueError(
            f"Expected {expected_scope.value} {expected_partition.value} subset."
        )

    samples: list[ManifestSample] = []
    seen_ids: set[str] = set()
    for position, item in enumerate(subset.samples):
        if not isinstance(item, ManifestSample):
            raise TypeError(
                f"Manifest sample at position {position} must be a ManifestSample."
            )
        if not isinstance(item.sample, WiliSample):
            raise TypeError(
                f"Manifest sample at position {position} must contain a WiliSample."
            )
        sample_id = item.sample.sample_id
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(
                f"{expected_scope.value} {expected_partition.value} contains an "
                f"invalid sample_id at position {position}."
            )
        if sample_id in seen_ids:
            raise ValueError(
                f"{expected_scope.value} {expected_partition.value} contains "
                f"duplicate sample_id {sample_id!r}."
            )
        seen_ids.add(sample_id)
        samples.append(item)
    return tuple(samples)


def _development_hashes(items: tuple[ManifestSample, ...], *, partition: str) -> set[str]:
    """Validate and collect the normalized hashes supplied by a development manifest."""
    hashes: set[str] = set()
    for item in items:
        value = item.normalized_hash
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(
                f"{partition} sample {item.sample.sample_id!r} must have a "
                "64-character lowercase hexadecimal normalized_hash."
            )
        hashes.add(value)
    return hashes


def build_experiment_datasets(
    splits: ExperimentSplits,
    *,
    expected_labels: Iterable[str],
    min_frequency: int = 1,
) -> ExperimentDatasets:
    """Fit vocabulary and labels on effective training, then reuse them.

    The function accepts already selected ``ExperimentSplits``. It cannot
    independently prove how those splits or the supplied training samples
    originated; callers must obtain them through the validated manifest and
    data-selection workflow. Only ``splits.training`` is read to fit the
    vocabulary and label encoder. Evaluation partitions are wrapped for
    on-demand encoding with those fixed training-fitted mappings.
    """
    if not isinstance(splits, ExperimentSplits):
        raise TypeError("splits must be an ExperimentSplits instance.")
    if not isinstance(splits.scope, ExperimentScope):
        raise ValueError("Experiment splits must declare a supported scope.")

    scope = splits.scope
    training_items = _unwrap_subset(
        splits.training,
        expected_scope=scope,
        expected_partition=ExperimentPartition.TRAINING,
    )
    validation_items = _unwrap_subset(
        splits.validation,
        expected_scope=scope,
        expected_partition=ExperimentPartition.VALIDATION,
    )
    official_test_items = _unwrap_subset(
        splits.official_test,
        expected_scope=scope,
        expected_partition=ExperimentPartition.OFFICIAL_TEST,
    )
    non_overlapping_items = _unwrap_subset(
        splits.non_overlapping_test,
        expected_scope=scope,
        expected_partition=ExperimentPartition.NON_OVERLAPPING_TEST,
    )

    training_ids = {item.sample.sample_id for item in training_items}
    validation_ids = {item.sample.sample_id for item in validation_items}
    official_test_ids = {item.sample.sample_id for item in official_test_items}
    if training_ids & validation_ids:
        duplicate = min(training_ids & validation_ids)
        raise ValueError(
            f"Training and validation share sample_id {duplicate!r}."
        )
    development_ids = training_ids | validation_ids
    if development_ids & official_test_ids:
        duplicate = min(development_ids & official_test_ids)
        raise ValueError(
            f"Development and official test share sample_id {duplicate!r}."
        )

    training_hashes = _development_hashes(training_items, partition="Training")
    validation_hashes = _development_hashes(validation_items, partition="Validation")
    shared_hashes = training_hashes & validation_hashes
    if shared_hashes:
        raise ValueError(
            "Training and validation share a normalized_hash group "
            f"({min(shared_hashes)!r})."
        )

    for item in official_test_items:
        if type(item.overlaps_official_training) is not bool:
            raise ValueError(
                "Official test sample "
                f"{item.sample.sample_id!r} must have a boolean "
                "overlaps_official_training indicator."
            )

    for item in non_overlapping_items:
        if item.overlaps_official_training is not False:
            raise ValueError(
                "Non-overlapping test sample "
                f"{item.sample.sample_id!r} must have an explicit boolean "
                "False overlaps_official_training indicator."
            )

    expected_non_overlapping = tuple(
        item
        for item in official_test_items
        if item.overlaps_official_training is False
    )
    if non_overlapping_items != expected_non_overlapping:
        raise ValueError(
            "Non-overlapping test must exactly match the ordered official-test "
            "samples whose overlaps_official_training indicator is False, "
            "including their manifest metadata."
        )

    training_samples = tuple(item.sample for item in training_items)
    validation_samples = tuple(item.sample for item in validation_items)
    official_test_samples = tuple(item.sample for item in official_test_items)
    non_overlapping_samples = tuple(item.sample for item in non_overlapping_items)

    vocabulary = CharacterVocabulary.from_texts(
        (sample.text for sample in training_samples),
        min_frequency=min_frequency,
    )
    label_encoder = LanguageLabelEncoder.from_labels(
        (sample.label for sample in training_samples),
        expected_labels=expected_labels,
    )
    tokenizer = CharacterLevelTokenizer(vocabulary)

    return ExperimentDatasets(
        scope=scope,
        vocabulary=vocabulary,
        label_encoder=label_encoder,
        tokenizer=tokenizer,
        training=LanguageIdentificationDataset(
            training_samples, tokenizer, label_encoder
        ),
        validation=LanguageIdentificationDataset(
            validation_samples, tokenizer, label_encoder
        ),
        official_test=LanguageIdentificationDataset(
            official_test_samples, tokenizer, label_encoder
        ),
        non_overlapping_test=LanguageIdentificationDataset(
            non_overlapping_samples, tokenizer, label_encoder
        ),
    )
