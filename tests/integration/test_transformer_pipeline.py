"""Integrate the Transformer with the real preprocessing pipeline on synthetic files."""

import csv
from pathlib import Path

import torch
from torch import nn

from language_identification.data.dataloaders import build_data_loaders
from language_identification.data.manifests import (
    ExperimentScope,
    load_experiment_manifests,
    select_experiment_splits,
)
from language_identification.data.pipeline import build_experiment_datasets
from language_identification.data.wili import load_wili_partition
from language_identification.models import CharacterTransformerClassifier, TransformerConfig
from language_identification.preprocessing.normalization import compute_normalized_hash, normalize_text


def write_synthetic_sources(root: Path) -> None:
    """Write small WiLI-format sources and manifests into the temporary directory."""
    raw, manifests = root / "raw", root / "manifests"
    raw.mkdir()
    manifests.mkdir()
    training = ["  e\u0301\tA  ", "ab", "abbb", "é A!", "aΩ", "é A??"]
    labels = ["fra", "eng", "eng", "fra", "eng", "fra"]
    test = ["ab", "Ωé A!!!"]
    test_labels = ["eng", "fra"]
    for name, records in (("x_train", training), ("y_train", labels),
                          ("x_test", test), ("y_test", test_labels)):
        (raw / f"{name}.txt").write_text("\n".join(records) + "\n", encoding="utf-8", newline="\n")
    with (manifests / "train_validation_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample_id", "label", "normalized_hash", "partition"])
        for index, (text, label) in enumerate(zip(training, labels, strict=True), 1):
            writer.writerow([f"train:{index:06d}", label, compute_normalized_hash(text),
                             "train" if index <= 4 else "validation"])
    with (manifests / "test_overlap_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample_id", "overlaps_official_training"])
        writer.writerow(["test:000001", "True"])
        writer.writerow(["test:000002", "False"])


def test_synthetic_pipeline_to_transformer_backward(tmp_path: Path) -> None:
    write_synthetic_sources(tmp_path)
    train = load_wili_partition(tmp_path / "raw", "train")
    test = load_wili_partition(tmp_path / "raw", "test")
    manifests = load_experiment_manifests(tmp_path / "manifests", ExperimentScope.FULL)
    splits = select_experiment_splits(manifests, train, test)
    datasets = build_experiment_datasets(splits, expected_labels={"eng", "fra"})
    assert normalize_text(train.samples[0].text) == "é A"
    assert datasets.vocabulary.id_to_token == ("[PAD]", "[UNK]", " ", "!", "A", "a", "b", "é")
    assert datasets.tokenizer.encode(train.samples[0].text) == [7, 2, 4]
    assert datasets.tokenizer.encode("aΩ") == [5, 1]
    assert datasets.label_encoder.id_to_label == ("eng", "fra")
    assert datasets.label_encoder.label_to_id == {"eng": 0, "fra": 1}
    assert datasets.training.tokenizer is datasets.tokenizer
    assert datasets.validation.label_encoder is datasets.label_encoder

    max_length = 4
    loaders = build_data_loaders(datasets, batch_size=2, max_length=max_length, seed=13)
    batch = next(iter(loaders.validation))
    assert batch["sample_ids"] == ["train:000005", "train:000006"]
    assert batch["input_ids"].tolist() == [[5, 1, 0, 0], [7, 2, 4, 1]]
    assert batch["attention_mask"].tolist() == [[True, True, False, False], [True, True, True, True]]
    assert batch["labels"].tolist() == [0, 1]
    assert batch["original_lengths"].tolist() == [2, 5]
    assert batch["lengths"].tolist() == [2, 4]
    for key in ("input_ids", "labels", "lengths", "original_lengths"):
        assert batch[key].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.bool

    cfg = TransformerConfig(
        vocab_size=datasets.vocabulary.size, num_classes=datasets.label_encoder.num_classes,
        pad_id=datasets.vocabulary.PAD_ID, max_length=max_length, d_model=8,
        num_heads=2, num_layers=2, ff_dim=11, dropout=0.,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = CharacterTransformerClassifier(cfg)

    model.eval()
    with torch.no_grad():
        validation_logits = model(batch["input_ids"], batch["attention_mask"])
        assert validation_logits.shape == (len(batch["sample_ids"]), cfg.num_classes)
        assert not validation_logits.requires_grad and torch.isfinite(validation_logits).all()
        validation_loss = nn.CrossEntropyLoss()(validation_logits, batch["labels"])
        assert torch.isfinite(validation_loss)
        for sample_id, label in zip(batch["sample_ids"], batch["labels"].tolist(), strict=True):
            source = train.samples[int(sample_id.split(":")[1]) - 1]
            assert datasets.label_encoder.get_label(label) == source.label
        short_length = int(batch["lengths"][0])
        short_logits = model(batch["input_ids"][:1, :short_length], batch["attention_mask"][:1, :short_length])
        torch.testing.assert_close(short_logits, validation_logits[:1], atol=2e-6, rtol=2e-5)

    model.train()
    training_batch = next(iter(loaders.training))
    assert training_batch["attention_mask"].equal(training_batch["input_ids"] != cfg.pad_id)
    assert all(0 <= label < cfg.num_classes for label in training_batch["labels"].tolist())
    for sample_id, label in zip(training_batch["sample_ids"], training_batch["labels"].tolist(), strict=True):
        source = train.samples[int(sample_id.split(":")[1]) - 1]
        assert datasets.label_encoder.get_label(label) == source.label
    logits = model(training_batch["input_ids"], training_batch["attention_mask"])
    assert logits.shape == (2, cfg.num_classes) and torch.isfinite(logits).all()
    loss = nn.CrossEntropyLoss()(logits, training_batch["labels"])
    assert torch.isfinite(loss)
    print(f"synthetic loss={loss.item():.9g}, logits shape={tuple(logits.shape)}")
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    embedding = model.input_embedding.character_embedding.embedding.weight
    assert torch.count_nonzero(embedding.grad[cfg.pad_id]) == 0
