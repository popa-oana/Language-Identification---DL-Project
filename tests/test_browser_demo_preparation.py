"""Synthetic preparation checks without accessing a dataset or model graph."""
import csv
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_browser_demo import build, language_names


def metadata(labels, names=None):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["label", "language"])
    writer.writerows(zip(labels, names if names is not None else labels))
    return stream.getvalue().encode("utf-8")


LABELS = ["nan", "ron"] + [f"synthetic-{i}" for i in range(233)]


def test_language_names_preserve_codes_and_exact_coverage():
    names = ["Min Nan Chinese", "Romanian"] + LABELS[2:]
    result = language_names(metadata(LABELS, names), LABELS)
    assert len(result) == 235
    assert result["nan"] == "Min Nan Chinese"
    assert result["ron"] == "Romanian"


@pytest.mark.parametrize("rows", [
    LABELS[:-1],
    LABELS[:-1] + [LABELS[0]],
    LABELS[:-1] + ["unknown"],
])
def test_language_names_reject_missing_duplicate_or_extra_labels(rows):
    with pytest.raises(ValueError, match="do not match"):
        language_names(metadata(rows), LABELS)


def test_language_names_reject_empty_name():
    with pytest.raises(ValueError, match="do not match"):
        language_names(metadata(LABELS, [""] + LABELS[1:]), LABELS)


def test_prepare_rejects_nonmatching_archive_before_extraction(tmp_path):
    archive = tmp_path / "fake.zip"
    archive.write_bytes(b"not the frozen archive")
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match="archive mismatch"):
        build(archive, output)
    assert not output.exists()


def test_prepare_rejects_existing_output(tmp_path):
    with pytest.raises(ValueError, match="new private external directory"):
        build(tmp_path / "missing.zip", tmp_path)
