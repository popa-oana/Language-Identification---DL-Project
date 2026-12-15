"""Exercise the complete data path using only temporary synthetic WiLI files."""

import csv
import hashlib
from pathlib import Path

import torch

from language_identification.data.dataloaders import build_data_loaders
from language_identification.data.manifests import (
    ExperimentScope,
    load_experiment_manifests,
    select_experiment_splits,
)
from language_identification.data.pipeline import build_experiment_datasets
from language_identification.data.wili import load_wili_partition


def _write_fixture(root: Path) -> None:
    """Write source records and independently specified manifest metadata."""
    raw = root / "raw"
    manifests = root / "manifests"
    raw.mkdir()
    manifests.mkdir()
    training = ["  e\u0301\tA  ", "é\u00a0A", "abq", "ab", "é A!", "aqqqZ", "aqqqZ", "é A!!"]
    training_labels = ["fra", "fra", "eng", "eng", "fra", "eng", "eng", "fra"]
    canonical = ["é A", "é A", "abq", "ab", "é A!", "aqqqZ", "aqqqZ", "é A!!"]
    test = ["é A", "ab", "aqqqqZ?", "é A??", "ab", "x"]
    test_labels = ["fra", "eng", "eng", "fra", "eng", "eng"]
    for name, records in (
        ("x_train", training), ("y_train", training_labels),
        ("x_test", test), ("y_test", test_labels),
    ):
        (raw / f"{name}.txt").write_text(
            "\n".join(records) + "\n", encoding="utf-8", newline="\n"
        )
    with (manifests / "train_validation_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample_id", "label", "normalized_hash", "partition"])
        for index, (label, text) in enumerate(zip(training_labels, canonical, strict=True), 1):
            writer.writerow([
                f"train:{index:06d}", label, hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "train" if index <= 4 else "validation",
            ])
    with (manifests / "test_overlap_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample_id", "overlaps_official_training"])
        for index, overlap in enumerate([True, True, False, False, True, False], 1):
            writer.writerow([f"test:{index:06d}", str(overlap)])


def _check_batch(batch, ids, tokens, labels, original_lengths, lengths) -> None:
    """Check all tensor fields against independently specified values."""
    assert batch["sample_ids"] == ids
    assert batch["input_ids"].tolist() == tokens
    assert batch["labels"].tolist() == labels
    assert batch["original_lengths"].tolist() == original_lengths
    assert batch["lengths"].tolist() == lengths
    assert batch["attention_mask"].tolist() == [
        [position < length for position in range(len(row))]
        for row, length in zip(tokens, lengths, strict=True)
    ]
    for field in ("input_ids", "labels", "original_lengths", "lengths", "attention_mask"):
        assert batch[field].device.type == "cpu"
        assert batch[field].dtype == (torch.bool if field == "attention_mask" else torch.long)


def test_synthetic_raw_files_to_tensor_batches(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    train = load_wili_partition(tmp_path / "raw", "train")
    test = load_wili_partition(tmp_path / "raw", "test")
    assert train.samples[0].text == "  e\u0301\tA  "
    assert train.samples[1].text == "é\u00a0A"
    assert test.samples[2].sample_id == "test:000003"

    manifests = load_experiment_manifests(tmp_path / "manifests", ExperimentScope.FULL)
    splits = select_experiment_splits(manifests, train, test)
    assert splits.training.samples[0].normalized_hash == splits.training.samples[1].normalized_hash
    assert [item.sample.sample_id for item in splits.validation.samples] == [
        "train:000005", "train:000006", "train:000007", "train:000008",
    ]
    assert [item.sample.sample_id for item in splits.non_overlapping_test.samples] == [
        "test:000003", "test:000004", "test:000006",
    ]
    datasets = build_experiment_datasets(splits, expected_labels={"eng", "fra"}, min_frequency=2)
    assert datasets.vocabulary.id_to_token == ("[PAD]", "[UNK]", " ", "A", "a", "b", "é")
    assert datasets.label_encoder.id_to_label == ("eng", "fra")
    for dataset in (datasets.training, datasets.validation, datasets.official_test,
                    datasets.non_overlapping_test):
        assert dataset.tokenizer is datasets.tokenizer
        assert dataset.label_encoder is datasets.label_encoder
    loaders = build_data_loaders(datasets, batch_size=3, max_length=4, seed=13)
    training_batches = list(loaders.training)
    training_rows = {}
    for batch in training_batches:
        for sample_id, row, label, length in zip(
            batch["sample_ids"], batch["input_ids"].tolist(), batch["labels"].tolist(),
            batch["lengths"].tolist(), strict=True
        ):
            training_rows[sample_id] = (row[:length], label)
    assert training_rows == {
        "train:000001": ([6, 2, 3], 1),
        "train:000002": ([6, 2, 3], 1),
        "train:000003": ([4, 5, 1], 0),
        "train:000004": ([4, 5], 0),
    }
    official = list(loaders.official_test)
    assert len(official) == 2
    _check_batch(official[0], ["test:000001", "test:000002", "test:000003"],
                 [[6, 2, 3, 0], [4, 5, 0, 0], [4, 1, 1, 1]], [1, 0, 0],
                 [3, 2, 7], [3, 2, 4])
    _check_batch(official[1], ["test:000004", "test:000005", "test:000006"],
                 [[6, 2, 3, 1], [4, 5, 0, 0], [1, 0, 0, 0]], [1, 0, 0],
                 [5, 2, 1], [4, 2, 1])
    non_overlapping = list(loaders.non_overlapping_test)
    assert len(non_overlapping) == 1
    _check_batch(non_overlapping[0], ["test:000003", "test:000004", "test:000006"],
                 [[4, 1, 1, 1], [6, 2, 3, 1], [1, 0, 0, 0]], [0, 1, 0],
                 [7, 5, 1], [4, 4, 1])
    validation = list(loaders.validation)
    assert [sample_id for batch in validation for sample_id in batch["sample_ids"]] == [
        "train:000005", "train:000006", "train:000007", "train:000008",
    ]
    _check_batch(validation[0], ["train:000005", "train:000006", "train:000007"],
                 [[6, 2, 3, 1], [4, 1, 1, 1], [4, 1, 1, 1]], [1, 0, 0],
                 [4, 5, 5], [4, 4, 4])
    _check_batch(validation[1], ["train:000008"], [[6, 2, 3, 1]], [1], [5], [4])
