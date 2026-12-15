"""Synthetic integration tests for training-only experiment data preparation."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from language_identification.data.dataloaders import build_data_loaders
from language_identification.data.dataset import DatasetSampleError
from language_identification.data.manifests import (
    ExperimentScope,
    ExperimentSplits,
    load_experiment_manifests,
    select_experiment_splits,
    validate_manifest_relationships,
)
from language_identification.data.pipeline import build_experiment_datasets
from language_identification.data.wili import WiliPartition, WiliSample


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _write_synthetic_manifests(root: Path) -> None:
    full_dir = root / "full"
    pilot_dir = root / "pilot"
    development_header = ["sample_id", "label", "normalized_hash", "partition"]
    test_header = ["sample_id", "overlaps_official_training"]
    pilot_test_header = [
        "sample_id",
        "label",
        "overlaps_official_training",
    ]
    full_development = [
        ["train:000001", "eng", f"{1:064x}", "train"],
        ["train:000002", "fra", f"{2:064x}", "train"],
        ["train:000003", "eng", f"{3:064x}", "validation"],
        ["train:000004", "fra", f"{4:064x}", "validation"],
        ["train:000005", "deu", f"{5:064x}", "validation"],
    ]
    full_test = [
        ["test:000001", "True"],
        ["test:000002", "True"],
        ["test:000003", "False"],
        ["test:000004", "False"],
        ["test:000005", "False"],
    ]
    pilot_development = [full_development[0], full_development[2]]
    pilot_test = [
        ["test:000001", "eng", "True"],
        ["test:000003", "eng", "False"],
    ]
    _write_csv(full_dir / "train_validation_manifest.csv", development_header, full_development)
    _write_csv(full_dir / "test_overlap_manifest.csv", test_header, full_test)
    _write_csv(pilot_dir / "pilot_train_validation_manifest.csv", development_header, pilot_development)
    _write_csv(pilot_dir / "pilot_test_manifest.csv", pilot_test_header, pilot_test)


def _source_partitions() -> tuple[WiliPartition, WiliPartition]:
    training = WiliPartition(
        name="train",
        samples=(
            WiliSample("train:000001", "aab", "eng"),
            WiliSample("train:000002", "frr", "fra"),
            WiliSample("train:000003", "aabv", "eng"),
            WiliSample("train:000004", "frrv", "fra"),
            WiliSample("train:000005", "deu-only", "deu"),
        ),
    )
    test = WiliPartition(
        name="test",
        samples=(
            WiliSample("test:000001", "aabz", "eng"),
            WiliSample("test:000002", "frrz", "fra"),
            WiliSample("test:000003", "aabq", "eng"),
            WiliSample("test:000004", "frrq", "fra"),
            WiliSample("test:000005", "deu-test", "deu"),
        ),
    )
    return training, test


def _full_splits(root: Path) -> ExperimentSplits:
    _write_synthetic_manifests(root)
    manifests = load_experiment_manifests(root / "full", ExperimentScope.FULL)
    source_training, source_test = _source_partitions()
    return select_experiment_splits(manifests, source_training, source_test)


def test_manifest_to_dataset_pipeline_fits_maps_on_effective_training_only(
    tmp_path: Path,
) -> None:
    _write_synthetic_manifests(tmp_path)
    source_training, source_test = _source_partitions()
    full_manifests = load_experiment_manifests(
        tmp_path / "full", ExperimentScope.FULL
    )
    pilot_manifests = load_experiment_manifests(
        tmp_path / "pilot", ExperimentScope.PILOT
    )
    validate_manifest_relationships(full_manifests, pilot_manifests, {"eng"})

    full_splits = select_experiment_splits(
        full_manifests,
        source_training,
        source_test,
    )
    pilot_splits = select_experiment_splits(
        pilot_manifests,
        source_training,
        source_test,
        expected_pilot_labels={"eng"},
    )
    full = build_experiment_datasets(
        full_splits,
        expected_labels={"eng", "fra"},
        min_frequency=2,
    )
    pilot = build_experiment_datasets(
        pilot_splits,
        expected_labels={"eng"},
        min_frequency=2,
    )

    assert set(full.vocabulary.token_to_id) == {"[PAD]", "[UNK]", "a", "r"}
    assert "b" not in full.vocabulary.token_to_id
    assert "f" not in full.vocabulary.token_to_id
    assert "v" not in full.vocabulary.token_to_id
    assert "z" not in full.vocabulary.token_to_id
    assert "q" not in full.vocabulary.token_to_id
    assert "deu" not in full.label_encoder.label_to_id
    assert full.label_encoder.id_to_label == ("eng", "fra")
    assert pilot.label_encoder.id_to_label == ("eng",)
    assert "r" not in pilot.vocabulary.token_to_id
    assert full.vocabulary is not pilot.vocabulary
    assert full.label_encoder is not pilot.label_encoder

    assert full.training.tokenizer is full.tokenizer
    assert full.validation.tokenizer is full.tokenizer
    assert full.official_test.label_encoder is full.label_encoder
    assert full.non_overlapping_test.label_encoder is full.label_encoder
    assert [sample.sample_id for sample in full.non_overlapping_test.samples] == [
        "test:000003",
        "test:000004",
        "test:000005",
    ]
    assert [sample.sample_id for sample in pilot.non_overlapping_test.samples] == [
        "test:000003"
    ]

    assert full.validation[0].input_ids == [2, 2, 1, 1]
    assert full.official_test[0].input_ids == [2, 2, 1, 1]
    with pytest.raises(DatasetSampleError, match="train:000005"):
        full.validation[2]
    with pytest.raises(DatasetSampleError, match="test:000005"):
        full.official_test[4]

    loaders = build_data_loaders(full, batch_size=2, max_length=3, seed=17)
    batch = next(iter(loaders.training))
    assert set(batch["sample_ids"]) == {"train:000001", "train:000002"}
    assert set(batch["labels"].tolist()) == {0, 1}
    rows_by_id = dict(zip(batch["sample_ids"], batch["input_ids"].tolist(), strict=True))
    assert rows_by_id == {
        "train:000001": [2, 2, 1],
        "train:000002": [1, 3, 3],
    }
    assert batch["attention_mask"].tolist() == [
        [True, True, True],
        [True, True, True],
    ]
    assert batch["input_ids"].device.type == "cpu"

    pilot_loaders = build_data_loaders(pilot, batch_size=2, seed=17)
    assert [
        sample_id
        for batch in pilot_loaders.validation
        for sample_id in batch["sample_ids"]
    ] == ["train:000003"]
    assert [
        sample_id
        for batch in pilot_loaders.non_overlapping_test
        for sample_id in batch["sample_ids"]
    ] == ["test:000003"]


@pytest.mark.parametrize(
    "partition_name",
    ["training", "validation", "official_test", "non_overlapping_test"],
)
def test_pipeline_rejects_duplicate_ids_within_each_partition(
    tmp_path: Path, partition_name: str
) -> None:
    splits = _full_splits(tmp_path)
    subset = getattr(splits, partition_name)
    duplicated = replace(subset, samples=(*subset.samples, subset.samples[0]))
    invalid = replace(splits, **{partition_name: duplicated})

    with pytest.raises(ValueError, match="duplicate sample_id"):
        build_experiment_datasets(invalid, expected_labels={"eng", "fra"})


def test_pipeline_rejects_ids_shared_by_training_and_validation(tmp_path: Path) -> None:
    splits = _full_splits(tmp_path)
    validation = replace(
        splits.validation,
        samples=(splits.training.samples[0], *splits.validation.samples[1:]),
    )
    with pytest.raises(ValueError, match="Training and validation share sample_id"):
        build_experiment_datasets(
            replace(splits, validation=validation),
            expected_labels={"eng", "fra"},
        )


@pytest.mark.parametrize("same_label", [True, False])
def test_pipeline_rejects_normalized_hash_shared_across_development(
    tmp_path: Path, same_label: bool
) -> None:
    splits = _full_splits(tmp_path)
    index = 0 if same_label else 1
    items = list(splits.validation.samples)
    items[index] = replace(
        items[index], normalized_hash=splits.training.samples[0].normalized_hash
    )
    invalid = replace(splits, validation=replace(splits.validation, samples=tuple(items)))
    with pytest.raises(ValueError, match="share a normalized_hash group"):
        build_experiment_datasets(invalid, expected_labels={"eng", "fra"})


@pytest.mark.parametrize("partition", ["training", "validation"])
@pytest.mark.parametrize("value", [None, "", "A" * 64, "z" * 64, "a" * 63, 0])
def test_pipeline_rejects_invalid_development_hashes(
    tmp_path: Path, partition: str, value: object
) -> None:
    splits = _full_splits(tmp_path)
    subset = getattr(splits, partition)
    first = replace(subset.samples[0], normalized_hash=value)
    invalid = replace(
        splits, **{partition: replace(subset, samples=(first, *subset.samples[1:]))}
    )
    with pytest.raises(ValueError, match="lowercase hexadecimal normalized_hash"):
        build_experiment_datasets(invalid, expected_labels={"eng", "fra"})


def test_pipeline_allows_repeated_hashes_within_partition_and_test_overlap(
    tmp_path: Path,
) -> None:
    splits = _full_splits(tmp_path)
    training = list(splits.training.samples)
    training[1] = replace(training[1], normalized_hash=training[0].normalized_hash)
    valid = replace(splits, training=replace(splits.training, samples=tuple(training)))
    datasets = build_experiment_datasets(valid, expected_labels={"eng", "fra"})
    assert len(datasets.training) == 2
    assert len(datasets.official_test) == 5


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("training", None, TypeError, "DatasetSubset"),
        ("scope", "full", ValueError, "supported scope"),
    ],
)
def test_pipeline_rejects_malformed_splits(tmp_path, field, value, error, message) -> None:
    splits = _full_splits(tmp_path)
    with pytest.raises(error, match=message):
        build_experiment_datasets(replace(splits, **{field: value}), expected_labels={"eng", "fra"})


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("scope", ExperimentScope.PILOT, ValueError, "Expected full training subset"),
        ("partition", None, ValueError, "Expected full training subset"),
        ("samples", (None,), TypeError, "ManifestSample"),
    ],
)
def test_pipeline_rejects_malformed_subset(tmp_path, field, value, error, message) -> None:
    splits = _full_splits(tmp_path)
    subset = replace(splits.training, **{field: value})
    with pytest.raises(error, match=message):
        build_experiment_datasets(replace(splits, training=subset), expected_labels={"eng", "fra"})


def test_pipeline_rejects_non_splits() -> None:
    with pytest.raises(TypeError, match="ExperimentSplits"):
        build_experiment_datasets(None, expected_labels={"eng"})


@pytest.mark.parametrize(
    ("mutation", "error", "message"),
    [
        ("sample", TypeError, "WiliSample"),
        ("id", ValueError, "invalid sample_id"),
    ],
)
def test_pipeline_rejects_invalid_manifest_sample_metadata(
    tmp_path: Path, mutation: str, error: type[Exception], message: str
) -> None:
    splits = _full_splits(tmp_path)
    first, *rest = splits.training.samples
    invalid_sample = None if mutation == "sample" else replace(first.sample, sample_id="")
    training = replace(splits.training, samples=(replace(first, sample=invalid_sample), *rest))
    with pytest.raises(error, match=message):
        build_experiment_datasets(replace(splits, training=training), expected_labels={"eng", "fra"})


def test_pipeline_rejects_ids_shared_by_development_and_official_test(
    tmp_path: Path,
) -> None:
    splits = _full_splits(tmp_path)
    official_test = replace(
        splits.official_test,
        samples=(splits.training.samples[0], *splits.official_test.samples[1:]),
    )
    with pytest.raises(ValueError, match="Development and official test share"):
        build_experiment_datasets(
            replace(splits, official_test=official_test),
            expected_labels={"eng", "fra"},
        )


def test_pipeline_rejects_invalid_official_test_overlap_indicators(
    tmp_path: Path,
) -> None:
    splits = _full_splits(tmp_path)
    first = replace(splits.official_test.samples[0], overlaps_official_training=1)
    official_test = replace(
        splits.official_test,
        samples=(first, *splits.official_test.samples[1:]),
    )
    with pytest.raises(ValueError, match="must have a boolean"):
        build_experiment_datasets(
            replace(splits, official_test=official_test),
            expected_labels={"eng", "fra"},
        )


@pytest.mark.parametrize(
    "invalid_indicator", [0, 0.0, True, None, "False", 1, []]
)
def test_pipeline_rejects_non_boolean_false_indicator_in_non_overlapping_test(
    tmp_path: Path, invalid_indicator: object
) -> None:
    splits = _full_splits(tmp_path)
    first = replace(
        splits.non_overlapping_test.samples[0],
        overlaps_official_training=invalid_indicator,
    )
    non_overlapping = replace(
        splits.non_overlapping_test,
        samples=(first, *splits.non_overlapping_test.samples[1:]),
    )

    with pytest.raises(ValueError, match="explicit boolean False"):
        build_experiment_datasets(
            replace(splits, non_overlapping_test=non_overlapping),
            expected_labels={"eng", "fra"},
        )


@pytest.mark.parametrize(
    "mutation", ["omit", "extra", "duplicate", "reorder", "metadata"]
)
def test_pipeline_requires_exact_ordered_non_overlapping_test(
    tmp_path: Path, mutation: str
) -> None:
    splits = _full_splits(tmp_path)
    eligible = splits.non_overlapping_test.samples
    if mutation == "omit":
        samples = eligible[:-1]
    elif mutation == "extra":
        extra_sample = replace(
            eligible[0].sample,
            sample_id="test:999999",
        )
        samples = (*eligible, replace(eligible[0], sample=extra_sample))
    elif mutation == "duplicate":
        samples = (*eligible, eligible[0])
    elif mutation == "reorder":
        samples = tuple(reversed(eligible))
    else:
        altered_sample = replace(eligible[0].sample, text="changed text")
        samples = (replace(eligible[0], sample=altered_sample), *eligible[1:])
    invalid_subset = replace(splits.non_overlapping_test, samples=samples)

    message = "duplicate sample_id" if mutation == "duplicate" else "exactly match"
    with pytest.raises(ValueError, match=message):
        build_experiment_datasets(
            replace(splits, non_overlapping_test=invalid_subset),
            expected_labels={"eng", "fra"},
        )
