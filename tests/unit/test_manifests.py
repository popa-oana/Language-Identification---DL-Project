"""Unit tests for WiLI-2018 split manifest loading and sample selection."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from language_identification.data.manifests import (
    DatasetManifest,
    DevelopmentPartition,
    ExperimentManifests,
    ExperimentPartition,
    ExperimentScope,
    ManifestError,
    ManifestKind,
    PilotTestRecord,
    TestOverlapRecord as OverlapRecord,
    TrainValidationRecord,
    load_experiment_manifests,
    load_manifest,
    select_experiment_splits,
    validate_manifest_relationships,
    validate_reference_cardinalities,
)
from language_identification.data.wili import WiliPartition, WiliSample


SCHEMAS = {
    ManifestKind.FULL_TRAIN_VALIDATION: [
        "sample_id",
        "label",
        "normalized_hash",
        "partition",
    ],
    ManifestKind.FULL_TEST_OVERLAP: [
        "sample_id",
        "overlaps_official_training",
    ],
    ManifestKind.PILOT_TRAIN_VALIDATION: [
        "sample_id",
        "label",
        "normalized_hash",
        "partition",
    ],
    ManifestKind.PILOT_TEST: [
        "sample_id",
        "label",
        "overlaps_official_training",
    ],
}


def _write_csv(
    path: Path,
    columns: list[str],
    rows: list[list[str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _row(kind: ManifestKind, **values: str) -> list[str]:
    return [values[column] for column in SCHEMAS[kind]]


def _hash(index: int) -> str:
    return f"{index:064x}"


def _write_experiment(
    root: Path,
    scope: ExperimentScope,
    development_rows: list[list[str]],
    test_rows: list[list[str]],
) -> None:
    if scope is ExperimentScope.FULL:
        development_kind = ManifestKind.FULL_TRAIN_VALIDATION
        test_kind = ManifestKind.FULL_TEST_OVERLAP
    else:
        development_kind = ManifestKind.PILOT_TRAIN_VALIDATION
        test_kind = ManifestKind.PILOT_TEST
    names = {
        ManifestKind.FULL_TRAIN_VALIDATION: "train_validation_manifest.csv",
        ManifestKind.FULL_TEST_OVERLAP: "test_overlap_manifest.csv",
        ManifestKind.PILOT_TRAIN_VALIDATION: "pilot_train_validation_manifest.csv",
        ManifestKind.PILOT_TEST: "pilot_test_manifest.csv",
    }
    _write_csv(root / names[development_kind], SCHEMAS[development_kind], development_rows)
    _write_csv(root / names[test_kind], SCHEMAS[test_kind], test_rows)


def _sample(source: str, index: int, label: str) -> WiliSample:
    return WiliSample(
        sample_id=f"{source}:{index:06d}",
        text=f"sample text {index}",
        label=label,
    )


@pytest.mark.parametrize(
    ("kind", "values", "expected_type"),
    [
        (
            ManifestKind.FULL_TRAIN_VALIDATION,
            {
                "sample_id": "train:000001",
                "label": "nan",
                "normalized_hash": _hash(1),
                "partition": "train",
            },
            TrainValidationRecord,
        ),
        (
            ManifestKind.FULL_TEST_OVERLAP,
            {"sample_id": "test:000001", "overlaps_official_training": "True"},
            OverlapRecord,
        ),
        (
            ManifestKind.PILOT_TRAIN_VALIDATION,
            {
                "sample_id": "train:000001",
                "label": "be-tarask",
                "normalized_hash": _hash(1),
                "partition": "validation",
            },
            TrainValidationRecord,
        ),
        (
            ManifestKind.PILOT_TEST,
            {
                "sample_id": "test:000001",
                "label": "zh-yue",
                "overlaps_official_training": "False",
            },
            PilotTestRecord,
        ),
    ],
)
def test_loads_each_manifest_schema_as_typed_records(
    tmp_path: Path,
    kind: ManifestKind,
    values: dict[str, str],
    expected_type: type,
) -> None:
    path = tmp_path / "manifest.csv"
    _write_csv(path, SCHEMAS[kind], [_row(kind, **values)])

    manifest = load_manifest(path, kind)

    assert manifest.kind is kind
    assert isinstance(manifest.records[0], expected_type)
    if isinstance(manifest.records[0], TrainValidationRecord):
        assert manifest.records[0].label in {"nan", "be-tarask"}
    if isinstance(manifest.records[0], OverlapRecord):
        assert manifest.records[0].overlaps_official_training is True
    if isinstance(manifest.records[0], PilotTestRecord):
        assert manifest.records[0].overlaps_official_training is False


def test_accepts_reordered_columns_and_preserves_nan(tmp_path: Path) -> None:
    columns = ["partition", "normalized_hash", "label", "sample_id"]
    _write_csv(tmp_path / "manifest.csv", columns, [["train", _hash(1), "nan", "train:000001"]])

    record = load_manifest(
        tmp_path / "manifest.csv",
        ManifestKind.FULL_TRAIN_VALIDATION,
    ).records[0]

    assert isinstance(record, TrainValidationRecord)
    assert record.label == "nan"


@pytest.mark.parametrize(
    "columns",
    [
        ["sample_id", "label", "normalized_hash"],
        ["sample_id", "label", "normalized_hash", "partition", "extra"],
        ["sample_id", "sample_id", "normalized_hash", "partition"],
    ],
)
def test_rejects_missing_extra_or_duplicate_columns(
    tmp_path: Path,
    columns: list[str],
) -> None:
    values = {
        "sample_id": "train:000001",
        "label": "eng",
        "normalized_hash": _hash(1),
        "partition": "train",
        "extra": "value",
    }
    _write_csv(tmp_path / "manifest.csv", columns, [[values[column] for column in columns]])

    with pytest.raises(ManifestError, match="Incompatible columns|duplicate column"):
        load_manifest(tmp_path / "manifest.csv", ManifestKind.FULL_TRAIN_VALIDATION)


@pytest.mark.parametrize("row", [["train:000001", "eng"], ["train:000001", "eng", _hash(1), "train", "extra"]])
def test_rejects_rows_with_incorrect_field_counts(tmp_path: Path, row: list[str]) -> None:
    path = tmp_path / "manifest.csv"
    _write_csv(path, SCHEMAS[ManifestKind.FULL_TRAIN_VALIDATION], [row])

    with pytest.raises(ManifestError, match="field count"):
        load_manifest(path, ManifestKind.FULL_TRAIN_VALIDATION)


def test_rejects_malformed_csv(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text(
        "sample_id,label,normalized_hash,partition\n"
        'train:000001,"eng,0000000000000000000000000000000000000000000000000000000000000000,train\n',
        encoding="utf-8",
    )

    with pytest.raises(ManifestError, match="Invalid CSV"):
        load_manifest(path, ManifestKind.FULL_TRAIN_VALIDATION)


def test_rejects_missing_and_empty_manifests(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.csv", ManifestKind.PILOT_TEST)
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("", encoding="utf-8")
    with pytest.raises(ManifestError, match="no header"):
        load_manifest(empty_path, ManifestKind.PILOT_TEST)
    _write_csv(tmp_path / "header_only.csv", SCHEMAS[ManifestKind.PILOT_TEST], [])
    with pytest.raises(ManifestError, match="no data rows"):
        load_manifest(tmp_path / "header_only.csv", ManifestKind.PILOT_TEST)


@pytest.mark.parametrize(
    "sample_id",
    ["train:000000", "train:117501", "train:00001", "test:000001", "train:000001 "],
)
def test_rejects_invalid_prefix_format_or_out_of_range_ids(
    tmp_path: Path,
    sample_id: str,
) -> None:
    kind = ManifestKind.FULL_TRAIN_VALIDATION
    _write_csv(
        tmp_path / "manifest.csv",
        SCHEMAS[kind],
        [_row(kind, sample_id=sample_id, label="eng", normalized_hash=_hash(1), partition="train")],
    )

    with pytest.raises(ManifestError, match="sample_id"):
        load_manifest(tmp_path / "manifest.csv", kind)


def test_rejects_duplicate_sample_ids(tmp_path: Path) -> None:
    kind = ManifestKind.FULL_TEST_OVERLAP
    row = _row(kind, sample_id="test:000001", overlaps_official_training="False")
    _write_csv(tmp_path / "manifest.csv", SCHEMAS[kind], [row, row])

    with pytest.raises(ManifestError, match="Duplicate sample_id"):
        load_manifest(tmp_path / "manifest.csv", kind)


@pytest.mark.parametrize("label", ["", " eng", "eng ", "eng l", "bad_code", "be-", "en"])
def test_rejects_blank_or_malformed_language_labels(tmp_path: Path, label: str) -> None:
    kind = ManifestKind.PILOT_TEST
    row = _row(
        kind,
        sample_id="test:000001",
        label=label,
        overlaps_official_training="False",
    )
    _write_csv(tmp_path / "manifest.csv", SCHEMAS[kind], [row])

    with pytest.raises(ManifestError, match="label|Required value"):
        load_manifest(tmp_path / "manifest.csv", kind)


@pytest.mark.parametrize("partition", ["testing", "TRAIN", "train ", ""])
def test_rejects_invalid_development_partition(tmp_path: Path, partition: str) -> None:
    kind = ManifestKind.FULL_TRAIN_VALIDATION
    row = _row(
        kind,
        sample_id="train:000001",
        label="eng",
        normalized_hash=_hash(1),
        partition=partition,
    )
    _write_csv(tmp_path / "manifest.csv", SCHEMAS[kind], [row])

    with pytest.raises(ManifestError, match="partition|Required value"):
        load_manifest(tmp_path / "manifest.csv", kind)


@pytest.mark.parametrize("value", ["true", "false", "1", "0", " True", "False ", "yes"])
def test_rejects_boolean_spellings_other_than_exact_true_false(
    tmp_path: Path,
    value: str,
) -> None:
    kind = ManifestKind.FULL_TEST_OVERLAP
    row = _row(kind, sample_id="test:000001", overlaps_official_training=value)
    _write_csv(tmp_path / "manifest.csv", SCHEMAS[kind], [row])

    with pytest.raises(ManifestError, match="Boolean"):
        load_manifest(tmp_path / "manifest.csv", kind)


@pytest.mark.parametrize("text_hash", ["", "a" * 63, "G" * 64, "a" * 65])
def test_rejects_invalid_normalized_hash(tmp_path: Path, text_hash: str) -> None:
    kind = ManifestKind.FULL_TRAIN_VALIDATION
    row = _row(
        kind,
        sample_id="train:000001",
        label="eng",
        normalized_hash=text_hash,
        partition="train",
    )
    _write_csv(tmp_path / "manifest.csv", SCHEMAS[kind], [row])

    with pytest.raises(ManifestError, match="normalized_hash|Required value"):
        load_manifest(tmp_path / "manifest.csv", kind)


def test_rejects_a_hash_group_crossing_train_and_validation(tmp_path: Path) -> None:
    kind = ManifestKind.FULL_TRAIN_VALIDATION
    rows = [
        _row(kind, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train"),
        _row(kind, sample_id="train:000002", label="eng", normalized_hash=_hash(1), partition="validation"),
    ]
    _write_csv(tmp_path / "manifest.csv", SCHEMAS[kind], rows)

    with pytest.raises(ManifestError, match="cross training and validation"):
        load_manifest(tmp_path / "manifest.csv", kind)


def test_loads_scope_manifest_paths(tmp_path: Path) -> None:
    full_rows = [
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train")
    ]
    full_test_rows = [
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000001", overlaps_official_training="False")
    ]
    pilot_rows = [
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train")
    ]
    pilot_test_rows = [
        _row(ManifestKind.PILOT_TEST, sample_id="test:000001", label="eng", overlaps_official_training="False")
    ]
    _write_experiment(tmp_path / "full", ExperimentScope.FULL, full_rows, full_test_rows)
    _write_experiment(tmp_path / "pilot", ExperimentScope.PILOT, pilot_rows, pilot_test_rows)

    assert load_experiment_manifests(
        tmp_path / "full", ExperimentScope.FULL
    ).train_validation.kind is ManifestKind.FULL_TRAIN_VALIDATION
    assert load_experiment_manifests(
        tmp_path / "pilot", ExperimentScope.PILOT
    ).test.kind is ManifestKind.PILOT_TEST


def _relationship_sets(tmp_path: Path):
    full_development = [
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train"),
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000002", label="nan", normalized_hash=_hash(2), partition="validation"),
    ]
    full_test = [
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000001", overlaps_official_training="False"),
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000002", overlaps_official_training="True"),
    ]
    pilot_development = [
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train")
    ]
    pilot_test = [
        _row(ManifestKind.PILOT_TEST, sample_id="test:000001", label="eng", overlaps_official_training="False")
    ]
    _write_experiment(tmp_path / "full", ExperimentScope.FULL, full_development, full_test)
    _write_experiment(tmp_path / "pilot", ExperimentScope.PILOT, pilot_development, pilot_test)
    return (
        load_experiment_manifests(tmp_path / "full", ExperimentScope.FULL),
        load_experiment_manifests(tmp_path / "pilot", ExperimentScope.PILOT),
    )


def test_validates_pilot_as_a_subset_of_full_manifests(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)

    validate_manifest_relationships(full, pilot, {"eng"})


def test_rejects_pilot_development_metadata_different_from_full(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)
    pilot_row = pilot.train_validation.records[0]
    assert isinstance(pilot_row, TrainValidationRecord)
    altered = TrainValidationRecord(
        sample_id=pilot_row.sample_id,
        label=pilot_row.label,
        normalized_hash=_hash(99),
        partition=pilot_row.partition,
    )
    pilot_manifest = DatasetManifest(
        kind=pilot.train_validation.kind,
        path=pilot.train_validation.path,
        records=(altered,),
    )
    pilot = type(pilot)(scope=pilot.scope, train_validation=pilot_manifest, test=pilot.test)

    with pytest.raises(ManifestError, match="does not match the full manifest"):
        validate_manifest_relationships(full, pilot, {"eng"})


def test_rejects_pilot_overlap_flag_different_from_full(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)
    pilot_row = pilot.test.records[0]
    assert isinstance(pilot_row, PilotTestRecord)
    altered = PilotTestRecord(
        sample_id=pilot_row.sample_id,
        label=pilot_row.label,
        overlaps_official_training=True,
    )
    pilot_manifest = DatasetManifest(
        kind=pilot.test.kind,
        path=pilot.test.path,
        records=(altered,),
    )
    pilot = type(pilot)(scope=pilot.scope, train_validation=pilot.train_validation, test=pilot_manifest)

    with pytest.raises(ManifestError, match="Overlap indicator differs"):
        validate_manifest_relationships(full, pilot, {"eng"})


def test_rejects_pilot_label_scope_mismatch(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)

    with pytest.raises(ManifestError, match="does not exactly cover"):
        validate_manifest_relationships(full, pilot, {"ron"})


def test_rejects_pilot_development_sample_absent_from_full(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)
    changed_row = _row(
        ManifestKind.PILOT_TRAIN_VALIDATION,
        sample_id="train:000003",
        label="eng",
        normalized_hash=_hash(3),
        partition="train",
    )
    path = pilot.train_validation.path
    _write_csv(path, SCHEMAS[ManifestKind.PILOT_TRAIN_VALIDATION], [changed_row])
    pilot = load_experiment_manifests(path.parent, ExperimentScope.PILOT)

    with pytest.raises(ManifestError, match="does not exactly cover"):
        validate_manifest_relationships(full, pilot, {"eng"})


def test_rejects_incomplete_pilot_development_subset_when_all_labels_remain(
    tmp_path: Path,
) -> None:
    full, pilot = _relationship_sets(tmp_path)
    full_path = full.train_validation.path
    full_rows = [
        [row.sample_id, row.label, row.normalized_hash, row.partition.value]
        for row in full.train_validation.records
        if isinstance(row, TrainValidationRecord)
    ]
    full_rows.append(["train:000003", "eng", _hash(3), "train"])
    full_rows.append(["train:000004", "ron", _hash(4), "validation"])
    _write_csv(full_path, SCHEMAS[ManifestKind.FULL_TRAIN_VALIDATION], full_rows)
    full = load_experiment_manifests(full_path.parent, ExperimentScope.FULL)
    pilot_path = pilot.train_validation.path
    pilot_rows = [
        [row.sample_id, row.label, row.normalized_hash, row.partition.value]
        for row in pilot.train_validation.records
        if isinstance(row, TrainValidationRecord)
    ]
    pilot_rows.append(["train:000004", "ron", _hash(4), "validation"])
    _write_csv(pilot_path, SCHEMAS[ManifestKind.PILOT_TRAIN_VALIDATION], pilot_rows)
    pilot = load_experiment_manifests(pilot_path.parent, ExperimentScope.PILOT)

    with pytest.raises(ManifestError, match="does not exactly cover"):
        validate_manifest_relationships(full, pilot, {"eng", "ron"})


def test_accepts_exact_pilot_development_subset(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)
    full_path = full.train_validation.path
    pilot_path = pilot.train_validation.path
    added_row = ["train:000003", "eng", _hash(3), "train"]

    with full_path.open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerow(added_row)
    with pilot_path.open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerow(added_row)
    full = load_experiment_manifests(full_path.parent, ExperimentScope.FULL)
    pilot = load_experiment_manifests(pilot_path.parent, ExperimentScope.PILOT)

    validate_manifest_relationships(full, pilot, {"eng"})


def test_rejects_pilot_test_sample_absent_from_full(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)
    changed_row = _row(
        ManifestKind.PILOT_TEST,
        sample_id="test:000003",
        label="eng",
        overlaps_official_training="False",
    )
    path = pilot.test.path
    _write_csv(path, SCHEMAS[ManifestKind.PILOT_TEST], [changed_row])
    pilot = load_experiment_manifests(path.parent, ExperimentScope.PILOT)

    with pytest.raises(ManifestError, match="absent from the full test"):
        validate_manifest_relationships(full, pilot, {"eng"})


def test_selects_samples_by_id_and_returns_source_order(tmp_path: Path) -> None:
    development = [
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000004", label="nan", normalized_hash=_hash(4), partition="validation"),
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000002", label="eng", normalized_hash=_hash(2), partition="train"),
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000003", label="nan", normalized_hash=_hash(3), partition="validation"),
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train"),
    ]
    test_rows = [
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000004", overlaps_official_training="True"),
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000002", overlaps_official_training="True"),
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000003", overlaps_official_training="False"),
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000001", overlaps_official_training="False"),
    ]
    _write_experiment(tmp_path, ExperimentScope.FULL, development, test_rows)
    manifests = load_experiment_manifests(tmp_path, ExperimentScope.FULL)
    training = WiliPartition(
        name="train",
        samples=(_sample("train", 1, "eng"), _sample("train", 2, "eng"), _sample("train", 3, "nan"), _sample("train", 4, "nan")),
    )
    test = WiliPartition(
        name="test",
        samples=(_sample("test", 1, "eng"), _sample("test", 2, "eng"), _sample("test", 3, "nan"), _sample("test", 4, "nan")),
    )

    splits = select_experiment_splits(manifests, training, test)

    assert [item.sample.sample_id for item in splits.training.samples] == [
        "train:000001",
        "train:000002",
    ]
    assert [item.sample.sample_id for item in splits.validation.samples] == [
        "train:000003",
        "train:000004",
    ]
    assert [item.sample.sample_id for item in splits.official_test.samples] == [
        "test:000001",
        "test:000002",
        "test:000003",
        "test:000004",
    ]
    assert [item.sample.sample_id for item in splits.non_overlapping_test.samples] == [
        "test:000001",
        "test:000003",
    ]
    assert splits.non_overlapping_test.partition is ExperimentPartition.NON_OVERLAPPING_TEST
    assert splits.non_overlapping_test.samples[0] is splits.official_test.samples[0]


def test_rejects_source_label_mismatch_during_association(tmp_path: Path) -> None:
    development = [
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train"),
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000002", label="ron", normalized_hash=_hash(2), partition="validation"),
    ]
    test_rows = [
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000001", overlaps_official_training="False")
    ]
    _write_experiment(tmp_path, ExperimentScope.FULL, development, test_rows)
    manifests = load_experiment_manifests(tmp_path, ExperimentScope.FULL)

    with pytest.raises(ManifestError, match="Label mismatch"):
        select_experiment_splits(
            manifests,
            WiliPartition(name="train", samples=(_sample("train", 1, "ron"), _sample("train", 2, "ron"))),
            WiliPartition(name="test", samples=(_sample("test", 1, "eng"),)),
        )


def test_rejects_pilot_selection_without_declared_scope(tmp_path: Path) -> None:
    development = [
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train"),
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000002", label="eng", normalized_hash=_hash(2), partition="validation"),
    ]
    test_rows = [
        _row(ManifestKind.PILOT_TEST, sample_id="test:000001", label="eng", overlaps_official_training="False")
    ]
    _write_experiment(tmp_path, ExperimentScope.PILOT, development, test_rows)
    manifests = load_experiment_manifests(tmp_path, ExperimentScope.PILOT)

    with pytest.raises(ManifestError, match="Expected pilot labels are required"):
        select_experiment_splits(
            manifests,
            WiliPartition(name="train", samples=(_sample("train", 1, "eng"), _sample("train", 2, "eng"))),
            WiliPartition(name="test", samples=(_sample("test", 1, "eng"),)),
        )


def _pilot_selection_fixture(
    root: Path,
    development_rows: list[list[str]],
    test_rows: list[list[str]],
) -> tuple[ExperimentManifests, WiliPartition, WiliPartition]:
    _write_experiment(root, ExperimentScope.PILOT, development_rows, test_rows)
    manifests = load_experiment_manifests(root, ExperimentScope.PILOT)
    training = WiliPartition(
        name="train",
        samples=(
            _sample("train", 1, "eng"),
            _sample("train", 2, "eng"),
            _sample("train", 3, "ron"),
            _sample("train", 4, "ron"),
        ),
    )
    test = WiliPartition(
        name="test",
        samples=(
            _sample("test", 1, "eng"),
            _sample("test", 2, "eng"),
            _sample("test", 3, "ron"),
            _sample("test", 4, "ron"),
        ),
    )
    return manifests, training, test


def _pilot_development_row(
    index: int,
    label: str,
    partition: str,
) -> list[str]:
    return _row(
        ManifestKind.PILOT_TRAIN_VALIDATION,
        sample_id=f"train:{index:06d}",
        label=label,
        normalized_hash=_hash(index),
        partition=partition,
    )


def _pilot_test_row(index: int, label: str) -> list[str]:
    return _row(
        ManifestKind.PILOT_TEST,
        sample_id=f"test:{index:06d}",
        label=label,
        overlaps_official_training="False",
    )


def test_rejects_omitted_pilot_development_source_sample(tmp_path: Path) -> None:
    development_rows = [
        _pilot_development_row(1, "eng", "train"),
        _pilot_development_row(3, "ron", "train"),
        _pilot_development_row(4, "ron", "validation"),
    ]
    test_rows = [_pilot_test_row(1, "eng"), _pilot_test_row(3, "ron")]
    manifests, training, test = _pilot_selection_fixture(
        tmp_path, development_rows, test_rows
    )

    with pytest.raises(ManifestError, match="does not exactly cover the source training"):
        select_experiment_splits(
            manifests, training, test, expected_pilot_labels={"eng", "ron"}
        )


def test_rejects_omitted_pilot_test_source_sample(tmp_path: Path) -> None:
    development_rows = [
        _pilot_development_row(1, "eng", "train"),
        _pilot_development_row(3, "ron", "train"),
        _pilot_development_row(2, "eng", "validation"),
        _pilot_development_row(4, "ron", "validation"),
    ]
    test_rows = [
        _pilot_test_row(1, "eng"),
        _pilot_test_row(3, "ron"),
        _pilot_test_row(4, "ron"),
    ]
    manifests, training, test = _pilot_selection_fixture(
        tmp_path, development_rows, test_rows
    )

    with pytest.raises(ManifestError, match="does not exactly cover the source test"):
        select_experiment_splits(
            manifests, training, test, expected_pilot_labels={"eng", "ron"}
        )


def test_rejects_pilot_language_missing_from_training(tmp_path: Path) -> None:
    development_rows = [
        _pilot_development_row(1, "eng", "train"),
        _pilot_development_row(2, "eng", "validation"),
        _pilot_development_row(3, "ron", "validation"),
        _pilot_development_row(4, "ron", "validation"),
    ]
    test_rows = [_pilot_test_row(1, "eng"), _pilot_test_row(3, "ron")]
    manifests, training, test = _pilot_selection_fixture(
        tmp_path, development_rows, test_rows
    )

    with pytest.raises(ManifestError, match="Pilot train does not contain every"):
        select_experiment_splits(
            manifests, training, test, expected_pilot_labels={"eng", "ron"}
        )


def test_rejects_pilot_language_missing_from_validation(tmp_path: Path) -> None:
    development_rows = [
        _pilot_development_row(1, "eng", "train"),
        _pilot_development_row(2, "eng", "train"),
        _pilot_development_row(3, "ron", "train"),
        _pilot_development_row(4, "ron", "validation"),
    ]
    test_rows = [_pilot_test_row(1, "eng"), _pilot_test_row(3, "ron")]
    manifests, training, test = _pilot_selection_fixture(
        tmp_path, development_rows, test_rows
    )

    with pytest.raises(ManifestError, match="Pilot validation does not contain every"):
        select_experiment_splits(
            manifests, training, test, expected_pilot_labels={"eng", "ron"}
        )


def test_accepts_complete_pilot_source_and_language_coverage(tmp_path: Path) -> None:
    development_rows = [
        _pilot_development_row(1, "eng", "train"),
        _pilot_development_row(3, "ron", "train"),
        _pilot_development_row(2, "eng", "validation"),
        _pilot_development_row(4, "ron", "validation"),
    ]
    test_rows = [
        _pilot_test_row(1, "eng"),
        _pilot_test_row(2, "eng"),
        _pilot_test_row(3, "ron"),
        _pilot_test_row(4, "ron"),
    ]
    manifests, training, test = _pilot_selection_fixture(
        tmp_path, development_rows, test_rows
    )

    splits = select_experiment_splits(
        manifests, training, test, expected_pilot_labels={"eng", "ron"}
    )

    assert {row.sample.label for row in splits.training.samples} == {"eng", "ron"}
    assert {row.sample.label for row in splits.validation.samples} == {"eng", "ron"}
    assert len(splits.training.samples) == 2
    assert len(splits.validation.samples) == 2
    assert len(splits.official_test.samples) == 4


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("train_name", "train source partition"),
        ("test_name", "test source partition"),
        ("train_duplicate", "Source training partition contains duplicate"),
        ("test_duplicate", "Source test partition contains duplicate"),
        ("train_missing", "Pilot development IDs are absent"),
        ("test_missing", "Pilot test IDs are absent"),
        ("train_label", "Source training partition does not contain every"),
        ("test_label", "Source test partition does not contain every"),
    ],
)
def test_pilot_selection_rejects_inconsistent_sources(tmp_path: Path, mutation: str, message: str) -> None:
    development = [
        _pilot_development_row(1, "eng", "train"),
        _pilot_development_row(2, "eng", "validation"),
        _pilot_development_row(3, "ron", "train"),
        _pilot_development_row(4, "ron", "validation"),
    ]
    test_rows = [_pilot_test_row(i, "eng" if i <= 2 else "ron") for i in range(1, 5)]
    manifests, training, test = _pilot_selection_fixture(tmp_path, development, test_rows)
    if mutation == "train_name":
        training = replace(training, name="test")
    elif mutation == "test_name":
        test = replace(test, name="train")
    elif mutation == "train_duplicate":
        training = replace(training, samples=(*training.samples, training.samples[0]))
    elif mutation == "test_duplicate":
        test = replace(test, samples=(*test.samples, test.samples[0]))
    elif mutation == "train_missing":
        training = replace(training, samples=training.samples[:-1])
    elif mutation == "test_missing":
        test = replace(test, samples=test.samples[:-1])
    elif mutation == "train_label":
        training = replace(training, samples=tuple(replace(s, label="deu") if s.label == "ron" else s
                                                    for s in training.samples))
    else:
        test = replace(test, samples=tuple(replace(s, label="deu") if s.label == "ron" else s
                                           for s in test.samples))
    with pytest.raises(ManifestError, match=message):
        select_experiment_splits(manifests, training, test, expected_pilot_labels={"eng", "ron"})


@pytest.mark.parametrize("mutation", ["scope", "development_kind", "test_kind"])
def test_selection_rejects_mismatched_manifest_declarations(tmp_path: Path, mutation: str) -> None:
    full, _ = _relationship_sets(tmp_path)
    if mutation == "scope":
        invalid = replace(full, scope="full")
    elif mutation == "development_kind":
        invalid = replace(full, train_validation=replace(full.train_validation, kind=ManifestKind.PILOT_TRAIN_VALIDATION))
    else:
        invalid = replace(full, test=replace(full.test, kind=ManifestKind.PILOT_TEST))
    with pytest.raises(ManifestError, match="scope"):
        select_experiment_splits(invalid, WiliPartition("train", ()), WiliPartition("test", ()))


@pytest.mark.parametrize("partition", ["train", "test"])
def test_full_selection_requires_complete_source_coverage(tmp_path: Path, partition: str) -> None:
    full, _ = _relationship_sets(tmp_path)
    training = WiliPartition("train", (_sample("train", 1, "eng"), _sample("train", 2, "nan")))
    test = WiliPartition("test", (_sample("test", 1, "eng"), _sample("test", 2, "nan")))
    if partition == "train":
        training = replace(training, samples=(*training.samples, _sample("train", 3, "eng")))
        message = "Full development manifest does not cover"
    else:
        test = replace(test, samples=(*test.samples, _sample("test", 3, "eng")))
        message = "Full test manifest does not cover"
    with pytest.raises(ManifestError, match=message):
        select_experiment_splits(full, training, test)


@pytest.mark.parametrize("mutation", ["scope", "kind", "empty_labels"])
def test_relationships_reject_invalid_declarations(tmp_path: Path, mutation: str) -> None:
    full, pilot = _relationship_sets(tmp_path)
    labels = {"eng"}
    if mutation == "scope":
        full = replace(full, scope=ExperimentScope.PILOT)
        message = "Expected full and pilot"
    elif mutation == "kind":
        full = replace(full, test=replace(full.test, kind=ManifestKind.PILOT_TEST))
        message = "Manifest kinds"
    else:
        labels = set()
        message = "cannot be empty"
    with pytest.raises(ManifestError, match=message):
        validate_manifest_relationships(full, pilot, labels)


def test_reference_cardinalities_require_twenty_pilot_labels(tmp_path: Path) -> None:
    full, pilot = _relationship_sets(tmp_path)
    with pytest.raises(ManifestError, match="Expected 20 pilot language labels"):
        validate_reference_cardinalities(full, pilot, {"eng"})


def test_rejects_pilot_test_label_mismatch_with_source(tmp_path: Path) -> None:
    development = [
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train"),
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000002", label="ron", normalized_hash=_hash(2), partition="train"),
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000003", label="eng", normalized_hash=_hash(3), partition="validation"),
        _row(ManifestKind.PILOT_TRAIN_VALIDATION, sample_id="train:000004", label="ron", normalized_hash=_hash(4), partition="validation"),
    ]
    test_rows = [
        _row(ManifestKind.PILOT_TEST, sample_id="test:000001", label="ron", overlaps_official_training="False"),
        _row(ManifestKind.PILOT_TEST, sample_id="test:000002", label="eng", overlaps_official_training="False"),
    ]
    _write_experiment(tmp_path, ExperimentScope.PILOT, development, test_rows)
    manifests = load_experiment_manifests(tmp_path, ExperimentScope.PILOT)

    with pytest.raises(ManifestError, match="Label mismatch"):
        select_experiment_splits(
            manifests,
            WiliPartition(
                name="train",
                samples=(
                    _sample("train", 1, "eng"),
                    _sample("train", 2, "ron"),
                    _sample("train", 3, "eng"),
                    _sample("train", 4, "ron"),
                ),
            ),
            WiliPartition(
                name="test",
                samples=(_sample("test", 1, "eng"), _sample("test", 2, "ron")),
            ),
            expected_pilot_labels={"eng", "ron"},
        )


def test_rejects_empty_development_partition_during_selection(tmp_path: Path) -> None:
    development = [
        _row(ManifestKind.FULL_TRAIN_VALIDATION, sample_id="train:000001", label="eng", normalized_hash=_hash(1), partition="train")
    ]
    test_rows = [
        _row(ManifestKind.FULL_TEST_OVERLAP, sample_id="test:000001", overlaps_official_training="False")
    ]
    _write_experiment(tmp_path, ExperimentScope.FULL, development, test_rows)
    manifests = load_experiment_manifests(tmp_path, ExperimentScope.FULL)

    with pytest.raises(ManifestError, match="no validation records"):
        select_experiment_splits(
            manifests,
            WiliPartition(name="train", samples=(_sample("train", 1, "eng"),)),
            WiliPartition(name="test", samples=(_sample("test", 1, "eng"),)),
        )
