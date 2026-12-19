"""Loading, validating and applying the fixed WiLI-2018 split manifests."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TypeAlias

from language_identification.data.wili import WiliPartition, WiliSample
from language_identification.language_codes import validate_language_code


MAX_WILI_SAMPLES_PER_SOURCE = 117_500
_SAMPLE_ID_PATTERN = re.compile(r"(?P<source>train|test):(?P<index>[0-9]{6})\Z")
_HASH_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class ManifestError(ValueError):
    """Raised when a split manifest is malformed or internally inconsistent."""


class ManifestKind(str, Enum):
    """The schema and scope represented by a manifest file."""

    FULL_TRAIN_VALIDATION = "full_train_validation"
    FULL_TEST_OVERLAP = "full_test_overlap"
    PILOT_TRAIN_VALIDATION = "pilot_train_validation"
    PILOT_TEST = "pilot_test"


class ExperimentScope(str, Enum):
    """A predefined dataset scope supported by the project."""

    FULL = "full"
    PILOT = "pilot"


class ExperimentPartition(str, Enum):
    """A selectable partition in an experiment."""

    TRAINING = "training"
    VALIDATION = "validation"
    OFFICIAL_TEST = "official_test"
    NON_OVERLAPPING_TEST = "non_overlapping_test"


class DevelopmentPartition(str, Enum):
    """The two partitions represented in a train-validation manifest."""

    TRAIN = "train"
    VALIDATION = "validation"


@dataclass(frozen=True, slots=True)
class TrainValidationRecord:
    """One fixed training or validation assignment."""

    sample_id: str
    label: str
    normalized_hash: str
    partition: DevelopmentPartition


@dataclass(frozen=True, slots=True)
class TestOverlapRecord:
    """One official-test record and its precomputed overlap indicator."""

    sample_id: str
    overlaps_official_training: bool


@dataclass(frozen=True, slots=True)
class PilotTestRecord:
    """One pilot-test record with its label and overlap indicator."""

    sample_id: str
    label: str
    overlaps_official_training: bool


ManifestRecord: TypeAlias = TrainValidationRecord | TestOverlapRecord | PilotTestRecord


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """A parsed manifest retaining its declared kind and source path."""

    kind: ManifestKind
    path: Path
    records: tuple[ManifestRecord, ...]


@dataclass(frozen=True, slots=True)
class ExperimentManifests:
    """The development and test manifests for one experiment scope."""

    scope: ExperimentScope
    train_validation: DatasetManifest
    test: DatasetManifest


@dataclass(frozen=True, slots=True)
class ManifestSample:
    """An original sample associated with its manifest metadata."""

    sample: WiliSample
    normalized_hash: str | None = None
    overlaps_official_training: bool | None = None


@dataclass(frozen=True, slots=True)
class DatasetSubset:
    """An ordered sample selection belonging to one experiment partition."""

    scope: ExperimentScope
    partition: ExperimentPartition
    samples: tuple[ManifestSample, ...]


@dataclass(frozen=True, slots=True)
class ExperimentSplits:
    """Training, validation and two related test views for an experiment."""

    scope: ExperimentScope
    training: DatasetSubset
    validation: DatasetSubset
    official_test: DatasetSubset
    non_overlapping_test: DatasetSubset


_SCHEMAS: dict[ManifestKind, tuple[str, ...]] = {
    ManifestKind.FULL_TRAIN_VALIDATION: (
        "sample_id",
        "label",
        "normalized_hash",
        "partition",
    ),
    ManifestKind.FULL_TEST_OVERLAP: (
        "sample_id",
        "overlaps_official_training",
    ),
    ManifestKind.PILOT_TRAIN_VALIDATION: (
        "sample_id",
        "label",
        "normalized_hash",
        "partition",
    ),
    ManifestKind.PILOT_TEST: (
        "sample_id",
        "label",
        "overlaps_official_training",
    ),
}

_FILE_NAMES: dict[ManifestKind, str] = {
    ManifestKind.FULL_TRAIN_VALIDATION: "train_validation_manifest.csv",
    ManifestKind.FULL_TEST_OVERLAP: "test_overlap_manifest.csv",
    ManifestKind.PILOT_TRAIN_VALIDATION: "pilot_train_validation_manifest.csv",
    ManifestKind.PILOT_TEST: "pilot_test_manifest.csv",
}


def _parse_sample_id(sample_id: str, expected_source: str) -> int:
    """Validate a canonical one-based ID and return its source position."""
    match = _SAMPLE_ID_PATTERN.fullmatch(sample_id)
    if match is None:
        raise ManifestError(f"Invalid sample_id format: {sample_id!r}.")
    if match.group("source") != expected_source:
        raise ManifestError(
            f"sample_id {sample_id!r} has the wrong source prefix; "
            f"expected {expected_source!r}."
        )
    index = int(match.group("index"))
    if not 1 <= index <= MAX_WILI_SAMPLES_PER_SOURCE:
        raise ManifestError(
            f"sample_id {sample_id!r} is outside the one-based WiLI-2018 range."
        )
    return index


def _validate_label(label: str, *, context: str) -> None:
    """Validate a WiLI language code while preserving the valid code ``nan``."""
    try:
        validate_language_code(label, context=context)
    except ValueError as exc:
        raise ManifestError(str(exc)) from exc


def _parse_boolean(value: str, *, context: str) -> bool:
    """Parse the exact Boolean spellings used by the EDA manifests."""
    if value == "True":
        return True
    if value == "False":
        return False
    raise ManifestError(
        f"Invalid Boolean value {value!r} at {context}; expected 'True' or 'False'."
    )


def _parse_record(
    row: dict[str, str],
    kind: ManifestKind,
    *,
    path: Path,
    line_number: int,
) -> ManifestRecord:
    """Convert one schema-validated CSV row into its typed record."""
    sample_id = row["sample_id"]
    expected_source = (
        "train"
        if kind in (
            ManifestKind.FULL_TRAIN_VALIDATION,
            ManifestKind.PILOT_TRAIN_VALIDATION,
        )
        else "test"
    )
    _parse_sample_id(sample_id, expected_source)
    context = f"{path} at line {line_number}"

    if kind in (
        ManifestKind.FULL_TRAIN_VALIDATION,
        ManifestKind.PILOT_TRAIN_VALIDATION,
    ):
        label = row["label"]
        _validate_label(label, context=context)
        normalized_hash = row["normalized_hash"]
        if _HASH_PATTERN.fullmatch(normalized_hash) is None:
            raise ManifestError(
                f"Invalid normalized_hash {normalized_hash!r} at {context}; "
                "expected 64 lowercase hexadecimal characters."
            )
        try:
            partition = DevelopmentPartition(row["partition"])
        except ValueError as exc:
            raise ManifestError(
                f"Invalid development partition {row['partition']!r} at {context}; "
                "expected 'train' or 'validation'."
            ) from exc
        return TrainValidationRecord(
            sample_id=sample_id,
            label=label,
            normalized_hash=normalized_hash,
            partition=partition,
        )

    overlaps = _parse_boolean(
        row["overlaps_official_training"],
        context=context,
    )
    if kind is ManifestKind.PILOT_TEST:
        label = row["label"]
        _validate_label(label, context=context)
        return PilotTestRecord(
            sample_id=sample_id,
            label=label,
            overlaps_official_training=overlaps,
        )
    return TestOverlapRecord(
        sample_id=sample_id,
        overlaps_official_training=overlaps,
    )


def _validate_unique_ids(records: tuple[ManifestRecord, ...], path: Path) -> None:
    """Reject repeated sample assignments within one manifest."""
    seen: set[str] = set()
    for record in records:
        if record.sample_id in seen:
            raise ManifestError(f"Duplicate sample_id {record.sample_id!r} in {path}.")
        seen.add(record.sample_id)


def _validate_development_groups(
    records: tuple[ManifestRecord, ...],
    path: Path,
) -> None:
    """Ensure a normalized text group never crosses train and validation."""
    partitions_by_hash: dict[str, set[DevelopmentPartition]] = {}
    for record in records:
        if not isinstance(record, TrainValidationRecord):
            continue
        partitions_by_hash.setdefault(record.normalized_hash, set()).add(record.partition)
    shared = [
        text_hash
        for text_hash, partitions in partitions_by_hash.items()
        if len(partitions) > 1
    ]
    if shared:
        raise ManifestError(
            f"{len(shared)} normalized_hash group(s) cross training and validation in {path}."
        )


def load_manifest(path: Path | str, kind: ManifestKind) -> DatasetManifest:
    """Load and validate one of the four fixed WiLI-2018 split schemas.

    Column order in the CSV is not significant, but the exact required column
    set is. All fields are parsed as strings before the schema-specific checks.
    """
    if not isinstance(kind, ManifestKind):
        raise ValueError(f"Unsupported manifest kind: {kind!r}.")
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {source_path}")

    expected_columns = _SCHEMAS[kind]
    try:
        with source_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if header is None:
                raise ManifestError(f"Manifest is empty and has no header: {source_path}")
            if len(header) != len(set(header)):
                raise ManifestError(f"Manifest has duplicate column names: {source_path}")
            if len(header) != len(expected_columns) or set(header) != set(expected_columns):
                raise ManifestError(
                    f"Incompatible columns in {source_path}; expected "
                    f"{list(expected_columns)!r}, received {header!r}."
                )

            column_index = {name: index for index, name in enumerate(header)}
            records: list[ManifestRecord] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise ManifestError(
                        f"Invalid field count at {source_path} line {line_number}: "
                        f"expected {len(header)}, received {len(values)}."
                    )
                row = {name: values[index] for name, index in column_index.items()}
                if any(value == "" for value in row.values()):
                    raise ManifestError(
                        f"Required value is empty at {source_path} line {line_number}."
                    )
                records.append(
                    _parse_record(row, kind, path=source_path, line_number=line_number)
                )
    except ManifestError:
        raise
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ManifestError(f"Invalid CSV manifest {source_path}: {exc}") from exc
    except OSError as exc:
        raise ManifestError(f"Could not read manifest {source_path}: {exc}") from exc

    if not records:
        raise ManifestError(f"Manifest contains no data rows: {source_path}")

    typed_records = tuple(records)
    _validate_unique_ids(typed_records, source_path)
    if kind in (
        ManifestKind.FULL_TRAIN_VALIDATION,
        ManifestKind.PILOT_TRAIN_VALIDATION,
    ):
        _validate_development_groups(typed_records, source_path)

    return DatasetManifest(kind=kind, path=source_path, records=typed_records)


def load_experiment_manifests(
    splits_dir: Path | str,
    scope: ExperimentScope,
) -> ExperimentManifests:
    """Load the authoritative development and test manifests for a scope."""
    if not isinstance(scope, ExperimentScope):
        raise ValueError(f"Unsupported experiment scope: {scope!r}.")
    root = Path(splits_dir)
    if scope is ExperimentScope.FULL:
        development_kind = ManifestKind.FULL_TRAIN_VALIDATION
        test_kind = ManifestKind.FULL_TEST_OVERLAP
    else:
        development_kind = ManifestKind.PILOT_TRAIN_VALIDATION
        test_kind = ManifestKind.PILOT_TEST
    return ExperimentManifests(
        scope=scope,
        train_validation=load_manifest(root / _FILE_NAMES[development_kind], development_kind),
        test=load_manifest(root / _FILE_NAMES[test_kind], test_kind),
    )


def validate_manifest_relationships(
    full: ExperimentManifests,
    pilot: ExperimentManifests,
    expected_pilot_labels: set[str] | frozenset[str],
) -> None:
    """Validate that pilot manifests are consistent subsets of full manifests."""
    if full.scope is not ExperimentScope.FULL or pilot.scope is not ExperimentScope.PILOT:
        raise ManifestError("Expected full and pilot manifest sets in that order.")
    if (
        full.train_validation.kind is not ManifestKind.FULL_TRAIN_VALIDATION
        or full.test.kind is not ManifestKind.FULL_TEST_OVERLAP
        or pilot.train_validation.kind is not ManifestKind.PILOT_TRAIN_VALIDATION
        or pilot.test.kind is not ManifestKind.PILOT_TEST
    ):
        raise ManifestError("Manifest kinds do not match their declared experiment scopes.")
    if not expected_pilot_labels:
        raise ManifestError("The expected pilot language set cannot be empty.")
    for label in expected_pilot_labels:
        _validate_label(label, context="expected pilot scope")

    full_development = {
        row.sample_id: row
        for row in full.train_validation.records
        if isinstance(row, TrainValidationRecord)
    }
    pilot_development = [
        row
        for row in pilot.train_validation.records
        if isinstance(row, TrainValidationRecord)
    ]
    if len(full_development) != len(full.train_validation.records):
        raise ManifestError("Full development manifest has an incompatible record type.")
    if len(pilot_development) != len(pilot.train_validation.records):
        raise ManifestError("Pilot development manifest has an incompatible record type.")
    expected_development = {
        row.sample_id: row
        for row in full_development.values()
        if row.label in expected_pilot_labels
    }
    actual_development = {row.sample_id: row for row in pilot_development}
    if set(actual_development) != set(expected_development):
        missing = sorted(set(expected_development) - set(actual_development))
        extra = sorted(set(actual_development) - set(expected_development))
        raise ManifestError(
            "Pilot development manifest does not exactly cover the full-manifest "
            f"records for the declared pilot labels (missing={missing[:5]!r}, "
            f"extra={extra[:5]!r})."
        )
    for sample_id, row in actual_development.items():
        if expected_development.get(sample_id) != row:
            raise ManifestError(
                f"Pilot development record {sample_id!r} does not match the full manifest."
            )
    pilot_development_labels = {row.label for row in pilot_development}
    if pilot_development_labels != set(expected_pilot_labels):
        raise ManifestError("Pilot development language set differs from the declared scope.")

    full_test = {
        row.sample_id: row
        for row in full.test.records
        if isinstance(row, TestOverlapRecord)
    }
    pilot_test = [row for row in pilot.test.records if isinstance(row, PilotTestRecord)]
    if len(full_test) != len(full.test.records):
        raise ManifestError("Full test manifest has an incompatible record type.")
    if len(pilot_test) != len(pilot.test.records):
        raise ManifestError("Pilot test manifest has an incompatible record type.")
    for row in pilot_test:
        full_row = full_test.get(row.sample_id)
        if full_row is None:
            raise ManifestError(
                f"Pilot test record {row.sample_id!r} is absent from the full test manifest."
            )
        if row.overlaps_official_training != full_row.overlaps_official_training:
            raise ManifestError(
                f"Overlap indicator differs between full and pilot manifests for "
                f"{row.sample_id!r}."
            )
    if {row.label for row in pilot_test} != set(expected_pilot_labels):
        raise ManifestError("Pilot test language set differs from the declared scope.")


def validate_reference_cardinalities(
    full: ExperimentManifests,
    pilot: ExperimentManifests,
    expected_pilot_labels: set[str] | frozenset[str],
) -> None:
    """Validate documented WiLI-2018 reference cardinalities and class support."""
    validate_manifest_relationships(full, pilot, expected_pilot_labels)
    if len(expected_pilot_labels) != 20:
        raise ManifestError(
            f"Expected 20 pilot language labels, received {len(expected_pilot_labels)}."
        )

    full_development = [
        row for row in full.train_validation.records if isinstance(row, TrainValidationRecord)
    ]
    full_test = [row for row in full.test.records if isinstance(row, TestOverlapRecord)]
    full_counts = Counter(row.partition for row in full_development)
    full_labels = {row.label for row in full_development}
    full_training_labels = {
        row.label
        for row in full_development
        if row.partition is DevelopmentPartition.TRAIN
    }
    full_validation_labels = {
        row.label
        for row in full_development
        if row.partition is DevelopmentPartition.VALIDATION
    }
    if full_counts != {
        DevelopmentPartition.TRAIN: 94_224,
        DevelopmentPartition.VALIDATION: 23_276,
    }:
        raise ManifestError(f"Unexpected full development cardinalities: {full_counts!r}.")
    if len(full_labels) != 235 or len(full_test) != 117_500:
        raise ManifestError("Unexpected full benchmark class or test cardinality.")
    if full_training_labels != full_labels:
        raise ManifestError("Full training does not contain all 235 benchmark languages.")
    if full_validation_labels != full_labels:
        raise ManifestError("Full validation does not contain all 235 benchmark languages.")
    full_support = Counter(row.label for row in full_development)
    if set(full_support.values()) != {500}:
        raise ManifestError("Full development labels do not each contain 500 records.")
    if sum(not row.overlaps_official_training for row in full_test) != 114_353:
        raise ManifestError("Unexpected full non-overlapping test cardinality.")

    pilot_development = [
        row for row in pilot.train_validation.records if isinstance(row, TrainValidationRecord)
    ]
    pilot_test = [row for row in pilot.test.records if isinstance(row, PilotTestRecord)]
    pilot_counts = Counter(row.partition for row in pilot_development)
    pilot_training_labels = {
        row.label
        for row in pilot_development
        if row.partition is DevelopmentPartition.TRAIN
    }
    pilot_validation_labels = {
        row.label
        for row in pilot_development
        if row.partition is DevelopmentPartition.VALIDATION
    }
    if pilot_counts != {
        DevelopmentPartition.TRAIN: 8_016,
        DevelopmentPartition.VALIDATION: 1_984,
    }:
        raise ManifestError(f"Unexpected pilot development cardinalities: {pilot_counts!r}.")
    if len(pilot_test) != 10_000:
        raise ManifestError("Unexpected pilot official-test cardinality.")
    if pilot_training_labels != set(expected_pilot_labels):
        raise ManifestError("Pilot training does not contain every declared pilot language.")
    if pilot_validation_labels != set(expected_pilot_labels):
        raise ManifestError("Pilot validation does not contain every declared pilot language.")
    if set(Counter(row.label for row in pilot_development).values()) != {500}:
        raise ManifestError("Pilot development labels do not each total 500 records.")
    if set(Counter(row.label for row in pilot_test).values()) != {500}:
        raise ManifestError("Pilot test labels do not each contain 500 records.")
    if sum(not row.overlaps_official_training for row in pilot_test) != 9_989:
        raise ManifestError("Unexpected pilot non-overlapping test cardinality.")


def _source_index(sample_id: str, source: str) -> int:
    """Return the validated one-based sample position for deterministic ordering."""
    return _parse_sample_id(sample_id, source)


def _join_development(
    manifest: DatasetManifest,
    source: WiliPartition,
    *,
    scope: ExperimentScope,
    expected_pilot_labels: set[str] | frozenset[str] | None,
) -> tuple[DatasetSubset, DatasetSubset]:
    """Join train-validation rows to source samples by stable ID."""
    if source.name != "train":
        raise ManifestError("A train source partition is required for development manifests.")
    rows = [row for row in manifest.records if isinstance(row, TrainValidationRecord)]
    if len(rows) != len(manifest.records):
        raise ManifestError("Development manifest contains an incompatible record type.")
    if not any(row.partition is DevelopmentPartition.TRAIN for row in rows):
        raise ManifestError("Development manifest has no training records.")
    if not any(row.partition is DevelopmentPartition.VALIDATION for row in rows):
        raise ManifestError("Development manifest has no validation records.")

    source_by_id = {sample.sample_id: sample for sample in source.samples}
    if len(source_by_id) != len(source.samples):
        raise ManifestError("Source training partition contains duplicate sample IDs.")
    manifest_ids = {row.sample_id for row in rows}
    if scope is ExperimentScope.FULL and manifest_ids != set(source_by_id):
        raise ManifestError("Full development manifest does not cover the source training partition.")
    if scope is ExperimentScope.PILOT and not manifest_ids.issubset(source_by_id):
        missing = sorted(manifest_ids - set(source_by_id))
        raise ManifestError(f"Pilot development IDs are absent from source training: {missing[:5]!r}.")

    if scope is ExperimentScope.PILOT:
        if not expected_pilot_labels:
            raise ManifestError("Expected pilot labels are required when selecting the pilot scope.")
        expected_labels = set(expected_pilot_labels)
        source_pilot_ids = {
            sample.sample_id
            for sample in source.samples
            if sample.label in expected_labels
        }
        source_pilot_labels = {
            sample.label for sample in source.samples if sample.label in expected_labels
        }
        if source_pilot_labels != expected_labels:
            raise ManifestError(
                "Source training partition does not contain every declared pilot language."
            )
        if manifest_ids != source_pilot_ids:
            missing = sorted(source_pilot_ids - manifest_ids)
            extra = sorted(manifest_ids - source_pilot_ids)
            raise ManifestError(
                "Pilot development manifest does not exactly cover the source training "
                f"records for the declared pilot labels (missing={missing[:5]!r}, "
                f"extra={extra[:5]!r})."
            )

    joined: dict[DevelopmentPartition, list[tuple[int, ManifestSample]]] = {
        DevelopmentPartition.TRAIN: [],
        DevelopmentPartition.VALIDATION: [],
    }
    for row in rows:
        sample = source_by_id.get(row.sample_id)
        if sample is None:
            raise ManifestError(f"Source training sample {row.sample_id!r} is missing.")
        if sample.label != row.label:
            raise ManifestError(
                f"Label mismatch for {row.sample_id!r}: manifest={row.label!r}, "
                f"source={sample.label!r}."
            )
        joined[row.partition].append(
            (
                _source_index(row.sample_id, "train"),
                ManifestSample(sample=sample, normalized_hash=row.normalized_hash),
            )
        )

    if scope is ExperimentScope.PILOT:
        expected_labels = set(expected_pilot_labels or ())
        for partition, partition_rows in joined.items():
            observed_labels = {item.sample.label for _, item in partition_rows}
            if observed_labels != expected_labels:
                raise ManifestError(
                    f"Pilot {partition.value} does not contain every declared pilot language."
                )

    def make_subset(partition: DevelopmentPartition) -> DatasetSubset:
        ordered = sorted(joined[partition], key=lambda item: item[0])
        experiment_partition = (
            ExperimentPartition.TRAINING
            if partition is DevelopmentPartition.TRAIN
            else ExperimentPartition.VALIDATION
        )
        return DatasetSubset(
            scope=scope,
            partition=experiment_partition,
            samples=tuple(item[1] for item in ordered),
        )

    return make_subset(DevelopmentPartition.TRAIN), make_subset(
        DevelopmentPartition.VALIDATION
    )


def select_development_subsets(
    manifest: DatasetManifest, official_training: WiliPartition,
) -> tuple[DatasetSubset, DatasetSubset]:
    """Select full training and validation without loading any test records."""
    if manifest.kind is not ManifestKind.FULL_TRAIN_VALIDATION:
        raise ManifestError("The full development manifest is required.")
    return _join_development(
        manifest, official_training, scope=ExperimentScope.FULL,
        expected_pilot_labels=None,
    )


def _join_test(
    manifest: DatasetManifest,
    source: WiliPartition,
    *,
    scope: ExperimentScope,
    expected_pilot_labels: set[str] | frozenset[str] | None,
) -> tuple[DatasetSubset, DatasetSubset]:
    """Join overlap records to source test samples by stable ID."""
    if source.name != "test":
        raise ManifestError("A test source partition is required for test manifests.")
    source_by_id = {sample.sample_id: sample for sample in source.samples}
    if len(source_by_id) != len(source.samples):
        raise ManifestError("Source test partition contains duplicate sample IDs.")

    if manifest.kind is ManifestKind.FULL_TEST_OVERLAP:
        rows: list[TestOverlapRecord | PilotTestRecord] = [
            row for row in manifest.records if isinstance(row, TestOverlapRecord)
        ]
    elif manifest.kind is ManifestKind.PILOT_TEST:
        rows = [row for row in manifest.records if isinstance(row, PilotTestRecord)]
    else:
        raise ManifestError("Test selection requires a test-overlap manifest.")
    if len(rows) != len(manifest.records):
        raise ManifestError("Test manifest contains an incompatible record type.")

    manifest_ids = {row.sample_id for row in rows}
    if scope is ExperimentScope.FULL and manifest_ids != set(source_by_id):
        raise ManifestError("Full test manifest does not cover the source test partition.")
    if scope is ExperimentScope.PILOT and not manifest_ids.issubset(source_by_id):
        missing = sorted(manifest_ids - set(source_by_id))
        raise ManifestError(f"Pilot test IDs are absent from source test: {missing[:5]!r}.")

    if scope is ExperimentScope.PILOT:
        if not expected_pilot_labels:
            raise ManifestError("Expected pilot labels are required when selecting the pilot scope.")
        expected_labels = set(expected_pilot_labels)
        source_pilot_ids = {
            sample.sample_id
            for sample in source.samples
            if sample.label in expected_labels
        }
        source_pilot_labels = {
            sample.label for sample in source.samples if sample.label in expected_labels
        }
        if source_pilot_labels != expected_labels:
            raise ManifestError(
                "Source test partition does not contain every declared pilot language."
            )
        if manifest_ids != source_pilot_ids:
            missing = sorted(source_pilot_ids - manifest_ids)
            extra = sorted(manifest_ids - source_pilot_ids)
            raise ManifestError(
                "Pilot test manifest does not exactly cover the source test records "
                f"for the declared pilot labels (missing={missing[:5]!r}, "
                f"extra={extra[:5]!r})."
            )
        pilot_labels = {row.label for row in rows if isinstance(row, PilotTestRecord)}
        if pilot_labels != expected_labels:
            raise ManifestError("Pilot test labels differ from the declared pilot scope.")

    ordered: list[tuple[int, ManifestSample]] = []
    for row in rows:
        sample = source_by_id.get(row.sample_id)
        if sample is None:
            raise ManifestError(f"Source test sample {row.sample_id!r} is missing.")
        if isinstance(row, PilotTestRecord) and sample.label != row.label:
            raise ManifestError(
                f"Label mismatch for {row.sample_id!r}: manifest={row.label!r}, "
                f"source={sample.label!r}."
            )
        ordered.append(
            (
                _source_index(row.sample_id, "test"),
                ManifestSample(
                    sample=sample,
                    overlaps_official_training=row.overlaps_official_training,
                ),
            )
        )
    ordered.sort(key=lambda item: item[0])

    official_test = DatasetSubset(
        scope=scope,
        partition=ExperimentPartition.OFFICIAL_TEST,
        samples=tuple(item[1] for item in ordered),
    )
    non_overlapping = DatasetSubset(
        scope=scope,
        partition=ExperimentPartition.NON_OVERLAPPING_TEST,
        samples=tuple(
            item for item in official_test.samples if item.overlaps_official_training is False
        ),
    )
    return official_test, non_overlapping


def select_experiment_splits(
    manifests: ExperimentManifests,
    official_training: WiliPartition,
    official_test: WiliPartition,
    *,
    expected_pilot_labels: set[str] | frozenset[str] | None = None,
) -> ExperimentSplits:
    """Associate raw source samples with all four fixed experiment partitions.

    Manifest row order is ignored. Returned samples follow original source
    order, determined by their stable one-based IDs.
    """
    if manifests.scope is ExperimentScope.FULL:
        expected_development_kind = ManifestKind.FULL_TRAIN_VALIDATION
        expected_test_kind = ManifestKind.FULL_TEST_OVERLAP
    elif manifests.scope is ExperimentScope.PILOT:
        expected_development_kind = ManifestKind.PILOT_TRAIN_VALIDATION
        expected_test_kind = ManifestKind.PILOT_TEST
    else:
        raise ManifestError(f"Unsupported experiment scope: {manifests.scope!r}.")
    if manifests.train_validation.kind is not expected_development_kind:
        raise ManifestError("Development manifest kind does not match the experiment scope.")
    if manifests.test.kind is not expected_test_kind:
        raise ManifestError("Test manifest kind does not match the experiment scope.")

    training, validation = _join_development(
        manifests.train_validation,
        official_training,
        scope=manifests.scope,
        expected_pilot_labels=expected_pilot_labels,
    )
    official_test_subset, non_overlapping_test = _join_test(
        manifests.test,
        official_test,
        scope=manifests.scope,
        expected_pilot_labels=expected_pilot_labels,
    )
    return ExperimentSplits(
        scope=manifests.scope,
        training=training,
        validation=validation,
        official_test=official_test_subset,
        non_overlapping_test=non_overlapping_test,
    )
