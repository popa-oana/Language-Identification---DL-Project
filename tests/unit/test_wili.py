"""Unit tests for loading the official WiLI-2018 source partitions."""

from pathlib import Path

import pytest

from language_identification.data.wili import (
    WiliDatasetError,
    load_wili_partition,
)


def _write_partition(
    directory: Path,
    partition: str,
    text_bytes: bytes,
    label_bytes: bytes,
) -> None:
    (directory / f"x_{partition}.txt").write_bytes(text_bytes)
    (directory / f"y_{partition}.txt").write_bytes(label_bytes)


@pytest.mark.parametrize("partition", ["train", "test"])
def test_loads_each_official_partition_with_stable_one_based_ids(
    tmp_path: Path,
    partition: str,
) -> None:
    _write_partition(
        tmp_path,
        partition,
        "first\r\nsecond".encode("utf-8"),
        "eng\r\nron".encode("utf-8"),
    )

    loaded = load_wili_partition(tmp_path, partition)

    assert loaded.name == partition
    assert len(loaded) == 2
    assert [sample.sample_id for sample in loaded] == [
        f"{partition}:000001",
        f"{partition}:000002",
    ]
    assert [(sample.text, sample.label) for sample in loaded] == [
        ("first", "eng"),
        ("second", "ron"),
    ]


def test_preserves_original_order_text_and_labels_without_normalization(
    tmp_path: Path,
) -> None:
    unicode_text = (
        "e\u0301 \u2014 \u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac "
        "\U00010437 \u0085\u2028\u2029"
    )
    texts = (
        "  Hello\t "
        "\r\n"
        + unicode_text
        + "\n\r"
        + "last record without a final terminator"
    )
    labels = "nan\r\nell\neng\r\nron"
    _write_partition(
        tmp_path,
        "train",
        texts.encode("utf-8"),
        labels.encode("utf-8"),
    )

    loaded = load_wili_partition(tmp_path, "train")

    assert [sample.text for sample in loaded] == [
        "  Hello\t ",
        unicode_text,
        "",
        "last record without a final terminator",
    ]
    assert [sample.label for sample in loaded] == ["nan", "ell", "eng", "ron"]
    assert [sample.sample_id for sample in loaded] == [
        "train:000001",
        "train:000002",
        "train:000003",
        "train:000004",
    ]


def test_accepts_nan_as_a_valid_language_label(tmp_path: Path) -> None:
    _write_partition(tmp_path, "train", b"text\n", b"nan\n")

    loaded = load_wili_partition(tmp_path, "train")

    assert loaded.samples[0].label == "nan"


def test_rejects_invalid_partition(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected 'train' or 'test'"):
        load_wili_partition(tmp_path, "validation")  # type: ignore[arg-type]


def test_reports_all_missing_source_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="x_train.txt.*y_train.txt"):
        load_wili_partition(tmp_path, "train")


@pytest.mark.parametrize(
    ("present_name", "missing_name"),
    [("x_train.txt", "y_train.txt"), ("y_train.txt", "x_train.txt")],
)
def test_reports_a_single_missing_source_file(
    tmp_path: Path,
    present_name: str,
    missing_name: str,
) -> None:
    (tmp_path / present_name).write_text("record\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match=missing_name):
        load_wili_partition(tmp_path, "train")


def test_reports_mismatched_text_and_label_counts(tmp_path: Path) -> None:
    _write_partition(tmp_path, "test", b"one\ntwo\n", b"eng\n")

    with pytest.raises(WiliDatasetError, match="2 texts and 1 labels"):
        load_wili_partition(tmp_path, "test")


@pytest.mark.parametrize("label_bytes", [b"\n", b"   \n", b" eng\n", b"eng \n"])
def test_rejects_blank_or_whitespace_padded_labels(
    tmp_path: Path,
    label_bytes: bytes,
) -> None:
    _write_partition(tmp_path, "train", b"text\n", label_bytes)

    with pytest.raises(WiliDatasetError, match="Invalid language label"):
        load_wili_partition(tmp_path, "train")


def test_reports_invalid_utf8_with_source_path(tmp_path: Path) -> None:
    _write_partition(tmp_path, "train", b"text\n\xff", b"eng\nron\n")

    with pytest.raises(WiliDatasetError, match="not valid UTF-8.*x_train.txt"):
        load_wili_partition(tmp_path, "train")
