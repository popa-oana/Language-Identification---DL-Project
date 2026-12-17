"""Tests for prediction collection on synthetic evaluation batches."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from language_identification.data.dataloaders import (
    LanguageIdentificationCollator,
    build_data_loaders,
)
from language_identification.data.dataset import EncodedSample, LanguageIdentificationDataset
from language_identification.data.manifests import ExperimentScope
from language_identification.data.pipeline import ExperimentDatasets
from language_identification.data.wili import WiliSample
from language_identification.evaluation import PredictionRecord, collect_predictions
from language_identification.models import CharacterTransformerClassifier, TransformerConfig
from language_identification.preprocessing import (
    CharacterLevelTokenizer,
    CharacterVocabulary,
    LanguageLabelEncoder,
)


@pytest.fixture(autouse=True)
def preserve_cpu_rng():
    """Keep DataLoader iterator seeding local to each test."""
    with torch.random.fork_rng(devices=[]):
        yield


class Probe(nn.Module):
    """Return controlled logits and record the inference context."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.dropout = nn.Dropout()
        self.register_buffer("table", torch.tensor([
            [0., 2., 2.], [3., 0., -1.], [0., 0., 1.], [1., 0., 0.],
        ]))
        self.calls = []

    def forward(self, input_ids, attention_mask):
        self.calls.append((self.training, self.dropout.training, torch.is_grad_enabled(),
                           input_ids.device.type, attention_mask.device.type))
        return self.table[input_ids[:, 0] - 1] + self.scale * 0


def _samples():
    return [
        EncodedSample("z", [1, 2, 3], 0),
        EncodedSample("a", [2], 1),
        EncodedSample("m", [3, 1], 2),
    ]


def _loader(samples=None, **kwargs):
    return DataLoader(
        _samples() if samples is None else samples, batch_size=2,
        collate_fn=LanguageIdentificationCollator(vocab_size=5, num_classes=3, max_length=2),
        **kwargs,
    )


def _batch():
    return next(iter(_loader()))


def test_collection_preserves_order_lengths_ties_modes_parameters_and_gradients():
    model = Probe()
    model.train()
    model.dropout.eval()
    model.scale.grad = torch.tensor(7.)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    gradient = model.scale.grad.clone()
    records = collect_predictions(model, _loader(), device="cpu", num_classes=3)
    assert records == (
        PredictionRecord("z", 0, 1, 3, 2),
        PredictionRecord("a", 1, 0, 1, 1),
        PredictionRecord("m", 2, 2, 2, 2),
    )
    assert model.calls == [(False, False, False, "cpu", "cpu")] * 2
    assert model.training and not model.dropout.training
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    assert torch.equal(model.scale.grad, gradient)
    with pytest.raises(FrozenInstanceError):
        records[0].sample_id = "other"


def test_collection_preserves_sampler_order_without_sorting():
    records = collect_predictions(Probe(), _loader(sampler=[2, 0, 1]), device="cpu", num_classes=3)
    assert [record.sample_id for record in records] == ["m", "z", "a"]


def test_real_transformer_and_existing_dataloader_integration():
    samples = tuple(WiliSample(f"train:{i:06d}", text, label)
                    for i, (text, label) in enumerate(
                        [("abc", "eng"), ("ab", "fra"), ("cabc", "eng")], start=1))
    vocab = CharacterVocabulary.from_texts(s.text for s in samples)
    labels = LanguageLabelEncoder.from_labels(s.label for s in samples)
    tokenizer = CharacterLevelTokenizer(vocab)
    dataset = LanguageIdentificationDataset(samples, tokenizer, labels)
    datasets = ExperimentDatasets(ExperimentScope.PILOT, vocab, labels, tokenizer,
                                  dataset, dataset, dataset, dataset)
    loaders = build_data_loaders(datasets, batch_size=2, max_length=2, seed=42)
    config = TransformerConfig(vocab.size, labels.num_classes, 0, 2, 4, 2, 1, 8, 0.1)
    with torch.random.fork_rng(devices=[]):
        model = CharacterTransformerClassifier(config)
    model.eval()
    with torch.no_grad():
        expected = [int(value) for batch in loaders.validation
                    for value in model(batch["input_ids"], batch["attention_mask"]).argmax(dim=1)]
    model.train()
    records = collect_predictions(model, loaders.validation, device="cpu", num_classes=2)
    assert [record.predicted_label_id for record in records] == expected
    assert [record.sample_id for record in records] == [s.sample_id for s in samples]
    assert [record.true_label_id for record in records] == [0, 1, 0]
    assert [record.original_length for record in records] == [3, 2, 4]
    assert [record.effective_length for record in records] == [2, 2, 2]
    assert model.training and all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("kind", ["duplicate", "dropped", "subset", "empty"])
def test_rejects_incomplete_or_ambiguous_collections_and_restores_mode(kind):
    model = Probe()
    model.dropout.eval()
    if kind == "duplicate":
        samples = _samples()
        samples[2] = EncodedSample("z", [3], 2)
        loader = _loader(samples)
    elif kind == "dropped":
        loader = _loader(drop_last=True)
    elif kind == "subset":
        loader = _loader(sampler=[0, 1])
    else:
        loader = []
    with pytest.raises(ValueError):
        collect_predictions(model, loader, device="cpu", num_classes=3)
    assert model.training and not model.dropout.training


@pytest.mark.parametrize("mutation", [
    "missing", "not_mapping", "ids_dtype", "ids_shape", "mask_dtype", "mask_shape",
    "labels_dtype", "labels_shape", "labels_range", "original_shape", "length_shape",
    "negative_length", "original_too_short", "mask_count", "left_padding",
    "sample_count", "empty_id", "nonstring_id", "duplicate_id",
])
def test_invalid_batches_are_rejected_and_mode_restored(mutation):
    batch = _batch()
    if mutation == "missing":
        del batch["lengths"]
    elif mutation == "not_mapping":
        batch = None
    elif mutation == "ids_dtype":
        batch["input_ids"] = batch["input_ids"].float()
    elif mutation == "ids_shape":
        batch["input_ids"] = batch["input_ids"][0]
    elif mutation == "mask_dtype":
        batch["attention_mask"] = batch["attention_mask"].long()
    elif mutation == "mask_shape":
        batch["attention_mask"] = batch["attention_mask"][:, :1]
    elif mutation == "labels_dtype":
        batch["labels"] = batch["labels"].float()
    elif mutation == "labels_shape":
        batch["labels"] = batch["labels"][:, None]
    elif mutation == "labels_range":
        batch["labels"][0] = 3
    elif mutation == "original_shape":
        batch["original_lengths"] = batch["original_lengths"][:1]
    elif mutation == "length_shape":
        batch["lengths"] = batch["lengths"][:, None]
    elif mutation == "negative_length":
        batch["lengths"][0] = -1
    elif mutation == "original_too_short":
        batch["original_lengths"][0] = 1
    elif mutation == "mask_count":
        batch["lengths"][0] = 1
    elif mutation == "left_padding":
        batch["attention_mask"][1] = torch.tensor([False, True])
    elif mutation == "sample_count":
        batch["sample_ids"] = ["z"]
    elif mutation == "empty_id":
        batch["sample_ids"][0] = ""
    elif mutation == "nonstring_id":
        batch["sample_ids"][0] = 1
    else:
        batch["sample_ids"][1] = batch["sample_ids"][0]
    model = Probe()
    model.dropout.eval()
    with pytest.raises((TypeError, ValueError)):
        collect_predictions(model, [batch], device="cpu", num_classes=3)
    assert model.training and not model.dropout.training
    assert not model.calls


@pytest.mark.parametrize("kind", ["shape", "classes", "nan", "inf", "integer", "not_tensor", "raises"])
def test_invalid_logits_or_forward_failure_restore_model_mode(kind, monkeypatch):
    model = Probe()
    model.dropout.eval()

    def forward(ids, mask):
        assert not model.training and not model.dropout.training and not torch.is_grad_enabled()
        if kind == "raises":
            raise RuntimeError("forward failed")
        if kind == "not_tensor":
            return [[0, 1, 2]] * len(ids)
        if kind == "shape":
            return torch.zeros(len(ids))
        if kind == "classes":
            return torch.zeros(len(ids), 2)
        if kind == "integer":
            return torch.zeros(len(ids), 3, dtype=torch.long)
        result = torch.zeros(len(ids), 3)
        result[0, 0] = float(kind)
        return result

    monkeypatch.setattr(model, "forward", forward)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        collect_predictions(model, [_batch()], device="cpu", num_classes=3)
    assert model.training and not model.dropout.training
    assert torch.is_grad_enabled()


def test_invalid_model_device_and_class_configuration():
    with pytest.raises(TypeError):
        collect_predictions(None, [], device="cpu", num_classes=3)
    for count in (True, 0, -1, 3.0):
        with pytest.raises((TypeError, ValueError)):
            collect_predictions(Probe(), [], device="cpu", num_classes=count)
    with pytest.raises(ValueError):
        collect_predictions(Probe().to("meta"), [], device="cpu", num_classes=3)
    with pytest.raises(ValueError):
        collect_predictions(Probe(), [], device="mps", num_classes=3)
    with pytest.raises(ValueError):
        collect_predictions(Probe(), [], device=torch.device("cpu:0"), num_classes=3)
    config = TransformerConfig(5, 2, 0, 2, 4, 2, 1, 8, 0.)
    with torch.random.fork_rng(devices=[]):
        model = CharacterTransformerClassifier(config)
    with pytest.raises(ValueError, match="model configuration"):
        collect_predictions(model, [], device="cpu", num_classes=3)


def test_explicit_cuda_does_not_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        collect_predictions(Probe(), _loader(), device="cuda", num_classes=3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_cuda_prediction_on_explicitly_moved_model():
    model = Probe().to("cuda")
    records = collect_predictions(model, _loader(), device="cuda", num_classes=3)
    assert [record.predicted_label_id for record in records] == [1, 0, 2]
    assert all(call[-2:] == ("cuda", "cuda") for call in model.calls)
    assert model.training
