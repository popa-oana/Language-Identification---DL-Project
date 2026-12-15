"""Structural integration checks for the preserved EDA manifests."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from language_identification.data.manifests import (
    DevelopmentPartition,
    ExperimentScope,
    ManifestError,
    TestOverlapRecord as OverlapRecord,
    TrainValidationRecord,
    load_experiment_manifests,
    validate_reference_cardinalities,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def reference_manifests():
    split_directory = REPOSITORY_ROOT / "data" / "splits"
    pilot_metadata_path = REPOSITORY_ROOT / "results" / "eda" / "tables" / "pilot_metadata.json"
    pilot_metadata = json.loads(pilot_metadata_path.read_text(encoding="utf-8"))
    expected_pilot_labels = frozenset(pilot_metadata["language_labels"])

    full = load_experiment_manifests(split_directory, ExperimentScope.FULL)
    pilot = load_experiment_manifests(split_directory, ExperimentScope.PILOT)
    return full, pilot, expected_pilot_labels


def test_preserved_manifests_match_documented_reference_scope(reference_manifests) -> None:
    validate_reference_cardinalities(*reference_manifests)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("counts", "full development cardinalities"),
        ("training_class", "Full training does not contain all 235"),
        ("validation_class", "Full validation does not contain all 235"),
        ("support", "Full development labels do not each contain 500"),
        ("overlap", "full non-overlapping test cardinality"),
    ],
)
def test_reference_validation_rejects_modified_metadata(
    reference_manifests, mutation: str, message: str
) -> None:
    full, pilot, labels = reference_manifests
    records = full.train_validation.records
    nonpilot = sorted({row.label for row in records if isinstance(row, TrainValidationRecord)} - labels)
    first, second = nonpilot[:2]
    if mutation == "overlap":
        pilot_ids = {row.sample_id for row in pilot.test.records}
        rows = list(full.test.records)
        index = next(i for i, row in enumerate(rows)
                     if isinstance(row, OverlapRecord) and row.sample_id not in pilot_ids)
        rows[index] = replace(rows[index], overlaps_official_training=not rows[index].overlaps_official_training)
        full = replace(full, test=replace(full.test, records=tuple(rows)))
    else:
        rows = list(records)
        if mutation == "counts":
            index = next(i for i, row in enumerate(rows)
                         if row.label == first and row.partition is DevelopmentPartition.TRAIN)
            rows[index] = replace(rows[index], partition=DevelopmentPartition.VALIDATION)
        elif mutation == "support":
            index = next(i for i, row in enumerate(rows) if row.label == first)
            rows[index] = replace(rows[index], label=second)
        else:
            partition = (DevelopmentPartition.TRAIN if mutation == "training_class"
                         else DevelopmentPartition.VALIDATION)
            rows = [replace(row, label=second) if row.label == first and row.partition is partition
                    else row for row in rows]
        full = replace(full, train_validation=replace(full.train_validation, records=tuple(rows)))
    with pytest.raises(ManifestError, match=message):
        validate_reference_cardinalities(full, pilot, labels)
