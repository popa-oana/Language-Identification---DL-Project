"""Synthetic tests for the single-epoch training and validation engine."""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import FrozenInstanceError

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from language_identification.data.dataloaders import (
    LanguageIdentificationCollator,
    build_data_loaders,
)
from language_identification.data.dataset import EncodedSample
from language_identification.data.manifests import (
    DatasetSubset,
    ExperimentPartition,
    ExperimentScope,
    ExperimentSplits,
    ManifestSample,
)
from language_identification.data.pipeline import build_experiment_datasets
from language_identification.data.wili import WiliSample
from language_identification.evaluation import compute_classification_metrics
from language_identification.models import CharacterTransformerClassifier, TransformerConfig
from language_identification.preprocessing import compute_normalized_hash
from language_identification.training import (
    OptimizerConfig,
    TrainingEngineError,
    build_criterion,
    build_optimizer,
    train_one_epoch,
    validate_one_epoch,
)


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    """Keep the small synthetic tests fast and restore the prior setting."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def preserve_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        yield


class ToyClassifier(nn.Module):
    """A small differentiable classifier with a padded embedding."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4, padding_idx=0)
        self.head = nn.Linear(4, 3)
        self.dropout = nn.Dropout(0.0)
        self.register_buffer("offset", torch.zeros(3))
        self.calls = []

    def forward(self, ids, mask):
        self.calls.append((self.training, self.dropout.training, torch.is_grad_enabled(),
                           ids.device.type, mask.device.type))
        values = self.embedding(ids)
        pooled = (values * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return self.head(self.dropout(pooled)) + self.offset


def _samples():
    return [
        EncodedSample("s4", [1, 2, 3], 0),
        EncodedSample("s1", [2], 1),
        EncodedSample("s3", [3, 4], 2),
        EncodedSample("s2", [4, 5, 6], 0),
        EncodedSample("s5", [5, 1], 1),
    ]


def _loader(*, samples=None, batch_size=2, **kwargs):
    return DataLoader(
        _samples() if samples is None else samples, batch_size=batch_size,
        collate_fn=LanguageIdentificationCollator(8, 3, max_length=2),
        generator=torch.Generator().manual_seed(7), **kwargs,
    )


def _assert_nested_close(first, second):
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, rtol=1e-6, atol=1e-7)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            _assert_nested_close(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for left, right in zip(first, second, strict=True):
            _assert_nested_close(left, right)
    else:
        assert first == second


def _independent_optimizer(model, config):
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate, weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2), eps=config.epsilon,
    )


def test_optimizer_factory_configuration_frozen_parameters_and_state_round_trip():
    model = ToyClassifier()
    model.embedding.weight.requires_grad_(False)
    original = copy.deepcopy(model.state_dict())
    config = OptimizerConfig(learning_rate=0.012, weight_decay=0.03, beta1=0.8, beta2=0.95, epsilon=1e-6)
    optimizer = build_optimizer(model, config)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert (group["lr"], group["weight_decay"], group["betas"], group["eps"]) == (
        0.012, 0.03, (0.8, 0.95), 1e-6,
    )
    assert {id(p) for p in group["params"]} == {id(p) for p in model.parameters() if p.requires_grad}
    _assert_nested_close(model.state_dict(), original)
    train_one_epoch(model, _loader(), optimizer, build_criterion(), device="cpu", num_classes=3)
    restored = build_optimizer(model, config)
    restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    _assert_nested_close(restored.state_dict(), optimizer.state_dict())


def test_optimizer_rejects_invalid_inputs_and_no_trainable_parameters():
    model = ToyClassifier()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    with pytest.raises(ValueError, match="trainable"):
        build_optimizer(model, OptimizerConfig())
    with pytest.raises(TypeError):
        build_optimizer(None, OptimizerConfig())
    with pytest.raises(TypeError):
        build_optimizer(ToyClassifier(), None)


def test_criterion_is_unweighted_mean_cross_entropy_on_raw_logits():
    criterion = build_criterion()
    assert isinstance(criterion, nn.CrossEntropyLoss)
    assert criterion.weight is None and criterion.reduction == "mean"
    assert criterion.label_smoothing == 0
    logits = torch.tensor([[2., -1., 0.], [0., 1., -2.]])
    labels = torch.tensor([0, 2])
    expected = sum(math.log(sum(math.exp(x) for x in row)) - row[label]
                   for row, label in zip(logits.tolist(), labels.tolist(), strict=True)) / 2
    assert float(criterion(logits, labels)) == pytest.approx(expected, abs=1e-7)


def test_training_matches_independent_adamw_updates_from_nonempty_state():
    config = OptimizerConfig(learning_rate=0.01, weight_decay=0.02, beta1=0.8, beta2=0.96, epsilon=1e-7)
    model = ToyClassifier()
    optimizer = build_optimizer(model, config)
    warm = next(iter(_loader()))
    optimizer.zero_grad(set_to_none=True)
    F.cross_entropy(model(warm["input_ids"], warm["attention_mask"]), warm["labels"]).backward()
    optimizer.step()

    reference = copy.deepcopy(model)
    reference_optimizer = _independent_optimizer(reference, config)
    reference_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    model.calls.clear()
    reference.calls.clear()
    reference.train()
    losses, true, predicted = [], [], []
    for batch in _loader():
        reference_optimizer.zero_grad(set_to_none=True)
        logits = reference(batch["input_ids"], batch["attention_mask"])
        individual = F.cross_entropy(logits, batch["labels"], reduction="none")
        losses.extend(individual.detach().tolist())
        true.extend(batch["labels"].tolist())
        predicted.extend(logits.detach().argmax(dim=1).tolist())
        individual.mean().backward()
        reference_optimizer.step()

    result = train_one_epoch(model, _loader(), optimizer, build_criterion(),
                             device="cpu", num_classes=3, global_step=7)
    assert result.mean_loss == pytest.approx(math.fsum(losses) / len(losses), abs=1e-7)
    assert (result.num_samples, result.num_batches, result.optimizer_updates, result.global_step) == (5, 3, 3, 10)
    assert result.metrics == compute_classification_metrics(true, predicted, 3)
    assert result.duration_seconds >= 0
    _assert_nested_close(model.state_dict(), reference.state_dict())
    _assert_nested_close(optimizer.state_dict(), reference_optimizer.state_dict())
    assert all(training and dropout and grad for training, dropout, grad, *_ in model.calls)
    assert torch.count_nonzero(model.embedding.weight[0]) == 0
    with pytest.raises(FrozenInstanceError):
        result.global_step = 0


def test_validation_is_single_pass_weighted_and_preserves_state():
    model = ToyClassifier()
    model.train()
    model.dropout.eval()
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.75)
    state = copy.deepcopy(model.state_dict())
    gradients = [p.grad.clone() for p in model.parameters()]
    model.eval()
    with torch.no_grad():
        all_losses = []
        batch_means = []
        true, predicted = [], []
        for batch in _loader():
            logits = model(batch["input_ids"], batch["attention_mask"])
            individual = F.cross_entropy(logits, batch["labels"], reduction="none")
            all_losses.extend(individual.tolist())
            batch_means.append(float(individual.mean()))
            true.extend(batch["labels"].tolist())
            predicted.extend(logits.argmax(dim=1).tolist())
    model.train()
    model.dropout.eval()
    model.calls.clear()
    result = validate_one_epoch(model, _loader(), build_criterion(),
                                device="cpu", num_classes=3, global_step=19)
    assert result.mean_loss == pytest.approx(math.fsum(all_losses) / 5, abs=1e-7)
    assert result.mean_loss != pytest.approx(sum(batch_means) / 3, abs=1e-5)
    assert (result.num_samples, result.num_batches) == (5, 3)
    assert result.metrics == compute_classification_metrics(true, predicted, 3)
    assert result.duration_seconds >= 0
    assert model.calls == [(False, False, False, "cpu", "cpu")] * 3
    assert model.training and not model.dropout.training
    _assert_nested_close(model.state_dict(), state)
    for parameter, gradient in zip(model.parameters(), gradients, strict=True):
        assert torch.equal(parameter.grad, gradient)


def test_training_and_validation_restore_mixed_modes_and_do_not_reseed():
    model = ToyClassifier()
    model.eval()
    model.dropout.train()
    optimizer = build_optimizer(model, OptimizerConfig())
    rng = torch.get_rng_state().clone()
    result = train_one_epoch(model, _loader(), optimizer, build_criterion(), device="cpu", num_classes=3)
    assert result.global_step == 3
    assert not model.training and model.dropout.training
    validate_one_epoch(model, _loader(), build_criterion(), device="cpu", num_classes=3)
    assert not model.training and model.dropout.training
    assert torch.equal(rng, torch.get_rng_state())


def test_validation_preserves_existing_optimizer_state():
    model = ToyClassifier()
    optimizer = build_optimizer(model, OptimizerConfig())
    trained = train_one_epoch(model, _loader(), optimizer, build_criterion(),
                              device="cpu", num_classes=3)
    state = copy.deepcopy(optimizer.state_dict())
    model_state = copy.deepcopy(model.state_dict())
    gradients = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    result = validate_one_epoch(model, _loader(), build_criterion(), device="cpu",
                                num_classes=3, global_step=trained.global_step)
    assert result.num_samples == 5
    _assert_nested_close(optimizer.state_dict(), state)
    _assert_nested_close(model.state_dict(), model_state)
    for parameter, gradient in zip(model.parameters(), gradients, strict=True):
        _assert_nested_close(parameter.grad, gradient)


def test_explicit_cpu_does_not_query_or_initialize_cuda(monkeypatch):
    model = ToyClassifier()
    initial_parameters = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    initially_initialized = torch.cuda.is_initialized()
    original_available = torch.cuda.is_available
    in_step = False

    def forbid(*args, **kwargs):
        raise AssertionError("CPU execution must not initialize or synchronize CUDA.")

    def checked_available():
        caller = sys._getframe(1).f_globals.get("__name__", "")
        if not in_step or not caller.startswith("torch."):
            raise AssertionError("CUDA availability queried outside the PyTorch AdamW step.")
        return original_available()

    monkeypatch.setattr(torch.cuda, "is_available", checked_available)
    for name in ("init", "_lazy_init", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, forbid)
    optimizer = build_optimizer(model, OptimizerConfig())
    original_step = optimizer.step

    def observed_step(*args, **kwargs):
        nonlocal in_step
        assert not in_step
        in_step = True
        try:
            return original_step(*args, **kwargs)
        finally:
            in_step = False

    monkeypatch.setattr(optimizer, "step", observed_step)
    training = train_one_epoch(model, _loader(), optimizer, build_criterion(), device="cpu", num_classes=3)
    validation = validate_one_epoch(model, _loader(), build_criterion(), device="cpu", num_classes=3)
    assert training.optimizer_updates == training.num_batches > 0
    assert validation.num_samples == training.num_samples
    assert any(not torch.equal(parameter, initial_parameters[name]) for name, parameter in model.named_parameters())
    assert all(parameter.device.type == "cpu" and parameter.grad is not None
               and parameter.grad.device.type == "cpu" for parameter in model.parameters())
    assert len(optimizer.state) == len(list(model.parameters()))
    for state in optimizer.state.values():
        assert {"step", "exp_avg", "exp_avg_sq"} <= state.keys()
        assert all(value.device.type == "cpu" for value in state.values() if isinstance(value, torch.Tensor))
    assert all(ids == mask == "cpu" for _, _, _, ids, mask in model.calls)
    assert torch.cuda.is_initialized() == initially_initialized
    assert not in_step

    # A query introduced into the engine's CPU path must still be detected.
    from language_identification.training import engine

    def unexpected_query(*args, **kwargs):
        torch.cuda.is_available()

    with monkeypatch.context() as context:
        context.setattr(engine, "_check_model", unexpected_query)
        with pytest.raises(AssertionError, match="outside the PyTorch AdamW step"):
            validate_one_epoch(model, _loader(), build_criterion(), device="cpu", num_classes=3)


def test_autocast_is_rejected_for_fp32_protocol():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="Autocast"):
            validate_one_epoch(ToyClassifier(), _loader(), build_criterion(), device="cpu", num_classes=3)


def test_subset_sampler_counts_follow_sampler_not_dataset():
    model = ToyClassifier()
    result = validate_one_epoch(model, _loader(sampler=[4, 0, 2]), build_criterion(),
                                device="cpu", num_classes=3)
    assert (result.num_samples, result.num_batches) == (3, 2)


def test_validation_uses_global_macro_f1_instead_of_batch_means():
    class FixedLogits(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.tensor([[5., 0., 0.], [0., 5., 0.]]))

        def forward(self, ids, mask):
            return self.table[ids[:, 0] - 1]

    samples = [EncodedSample(f"s{i}", [token], label)
               for i, (token, label) in enumerate([(1, 0), (1, 0), (1, 1), (1, 1), (2, 1)])]
    loader = _loader(samples=samples)
    result = validate_one_epoch(FixedLogits(), loader, build_criterion(), device="cpu", num_classes=3)
    assert result.metrics.confusion_matrix == ((2, 0, 0), (2, 1, 0), (0, 0, 0))
    assert result.metrics.macro_f1 == pytest.approx((2 / 3 + 1 / 2) / 3)
    batch_mean = (1 / 3 + 0 + 1 / 3) / 3
    assert result.metrics.macro_f1 != pytest.approx(batch_mean)


def test_missing_samples_and_drop_last_are_rejected():
    model = ToyClassifier()
    criterion = build_criterion()
    with pytest.raises(ValueError, match="drop_last"):
        validate_one_epoch(model, _loader(drop_last=True), criterion, device="cpu", num_classes=3)
    collator = LanguageIdentificationCollator(8, 3, max_length=2)
    loader = DataLoader(_samples(), batch_size=5, collate_fn=lambda samples: collator(samples[:-1]))
    with pytest.raises(TrainingEngineError, match="expected 5") as error:
        validate_one_epoch(model, loader, criterion, device="cpu", num_classes=3)
    assert error.value.operation == "check epoch completeness"


@pytest.mark.parametrize("training", [False, True])
def test_empty_epoch_is_an_error_and_restores_mode(training):
    model = ToyClassifier()
    model.eval()
    model.dropout.train()
    criterion = build_criterion()
    optimizer = build_optimizer(model, OptimizerConfig())
    with pytest.raises(TrainingEngineError, match="at least one") as error:
        if training:
            train_one_epoch(model, _loader(samples=[]), optimizer, criterion, device="cpu", num_classes=3)
        else:
            validate_one_epoch(model, _loader(samples=[]), criterion, device="cpu", num_classes=3)
    assert error.value.operation == "check epoch completeness"
    assert not model.training and model.dropout.training


@pytest.mark.parametrize("kind", ["weighted", "sum", "smoothing", "ignored_class", "wrong_type"])
def test_rejects_incompatible_criterion(kind):
    model = ToyClassifier()
    criterion = {
        "weighted": nn.CrossEntropyLoss(weight=torch.ones(3)),
        "sum": nn.CrossEntropyLoss(reduction="sum"),
        "smoothing": nn.CrossEntropyLoss(label_smoothing=0.1),
        "ignored_class": nn.CrossEntropyLoss(ignore_index=1),
        "wrong_type": nn.MSELoss(),
    }[kind]
    with pytest.raises((TypeError, ValueError)):
        validate_one_epoch(model, _loader(), criterion, device="cpu", num_classes=3)


def test_incompatible_optimizer_and_device_are_rejected():
    model = ToyClassifier()
    wrong = build_optimizer(ToyClassifier(), OptimizerConfig())
    with pytest.raises(ValueError, match="match"):
        train_one_epoch(model, _loader(), wrong, build_criterion(), device="cpu", num_classes=3)
    with pytest.raises(TypeError):
        train_one_epoch(model, _loader(), torch.optim.SGD(model.parameters(), lr=0.1),
                        build_criterion(), device="cpu", num_classes=3)
    with pytest.raises(ValueError, match="already"):
        validate_one_epoch(model.to("meta"), _loader(), build_criterion(), device="cpu", num_classes=3)
    with pytest.raises(TypeError, match="FP32"):
        validate_one_epoch(ToyClassifier().double(), _loader(), build_criterion(), device="cpu", num_classes=3)
    with pytest.raises(ValueError):
        validate_one_epoch(ToyClassifier(), _loader(), build_criterion(), device="mps", num_classes=3)


@pytest.mark.parametrize(("name", "value"), [
    ("num_classes", 0), ("num_classes", True), ("global_step", -1), ("global_step", False),
])
def test_invalid_epoch_arguments(name, value):
    options = {"device": "cpu", "num_classes": 3, "global_step": 0}
    options[name] = value
    with pytest.raises((TypeError, ValueError)):
        validate_one_epoch(ToyClassifier(), _loader(), build_criterion(), **options)


@pytest.mark.parametrize("kind", ["label", "shape", "nan_logits", "inf_logits", "loss", "gradient"])
def test_pre_update_failures_do_not_step(kind, monkeypatch):
    model = ToyClassifier()
    model.eval()
    model.dropout.train()
    optimizer = build_optimizer(model, OptimizerConfig())
    criterion = build_criterion()
    before = copy.deepcopy(model.state_dict())
    calls = []
    monkeypatch.setattr(optimizer, "step", lambda: calls.append(True))
    loader = _loader()
    if kind == "label":
        batches = list(loader)
        batches[0]["labels"][0] = -100
        loader = batches
    elif kind in ("shape", "nan_logits", "inf_logits"):
        forward = model.forward

        def broken(ids, mask):
            logits = forward(ids, mask)
            if kind == "shape":
                return logits[:, :2]
            return logits * float("nan" if kind == "nan_logits" else "inf")

        monkeypatch.setattr(model, "forward", broken)
    elif kind == "loss":
        monkeypatch.setattr(criterion, "forward", lambda logits, labels: logits.sum() * float("nan"))
    else:
        model.head.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    with pytest.raises(TrainingEngineError) as error:
        train_one_epoch(model, loader, optimizer, criterion, device="cpu", num_classes=3, global_step=12)
    assert error.value.batch_index == 1 and error.value.global_step == 12
    assert not error.value.update_may_have_applied and not calls
    assert not model.training and model.dropout.training
    _assert_nested_close(model.state_dict(), before)


def test_nonfinite_post_update_is_reported_as_invalid_state(monkeypatch):
    model = ToyClassifier()
    optimizer = build_optimizer(model, OptimizerConfig())
    step = optimizer.step

    def corrupt():
        step()
        with torch.no_grad():
            model.head.weight[0, 0] = float("nan")

    monkeypatch.setattr(optimizer, "step", corrupt)
    with pytest.raises(TrainingEngineError, match="state may be invalid") as error:
        train_one_epoch(model, _loader(), optimizer, build_criterion(),
                        device="cpu", num_classes=3, global_step=4)
    assert error.value.operation == "check updated parameters"
    assert error.value.batch_index == 1 and error.value.global_step == 4
    assert error.value.update_may_have_applied
    assert not torch.isfinite(model.head.weight).all()


def test_failure_after_valid_update_reports_last_valid_step(monkeypatch):
    model = ToyClassifier()
    optimizer = build_optimizer(model, OptimizerConfig())
    batches = list(_loader())
    batches[1]["labels"][0] = -100
    step = optimizer.step
    updates = []

    def tracked_step():
        updates.append(True)
        return step()

    monkeypatch.setattr(optimizer, "step", tracked_step)
    with pytest.raises(TrainingEngineError) as error:
        train_one_epoch(model, batches, optimizer, build_criterion(),
                        device="cpu", num_classes=3, global_step=6)
    assert (error.value.operation, error.value.batch_index, error.value.global_step) == ("validate batch", 2, 7)
    assert len(updates) == 1 and not error.value.update_may_have_applied


def test_nonfinite_initial_parameters_are_rejected_before_forward():
    model = ToyClassifier()
    with torch.no_grad():
        model.head.bias[0] = float("inf")
    with pytest.raises(TrainingEngineError) as error:
        validate_one_epoch(model, _loader(), build_criterion(), device="cpu", num_classes=3)
    assert error.value.operation == "check initial parameters"
    assert not model.calls


def test_validation_failure_restores_modes_and_existing_gradients(monkeypatch):
    model = ToyClassifier()
    model.train()
    model.dropout.eval()
    model.head.weight.grad = torch.ones_like(model.head.weight)
    gradient = model.head.weight.grad.clone()

    def fail(ids, mask):
        assert not model.training and not model.dropout.training and not torch.is_grad_enabled()
        raise RuntimeError("forward failed")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(TrainingEngineError) as error:
        validate_one_epoch(model, _loader(), build_criterion(), device="cpu", num_classes=3, global_step=9)
    assert (error.value.operation, error.value.batch_index, error.value.global_step) == ("forward", 1, 9)
    assert model.training and not model.dropout.training
    assert torch.equal(model.head.weight.grad, gradient)


def _synthetic_pipeline():
    """Build isolated synthetic partitions through the existing preprocessing pipeline."""
    scope = ExperimentScope.PILOT

    def development(texts, start, partition):
        samples = []
        for index, (text, label) in enumerate(texts, start=start):
            sample = WiliSample(f"train:{index:06d}", text, label)
            samples.append(ManifestSample(sample, normalized_hash=compute_normalized_hash(text)))
        return DatasetSubset(scope, partition, tuple(samples))

    training = development([("aaaa", "eng"), ("aaab", "eng"), ("bbbb", "fra"), ("bbba", "fra")],
                           1, ExperimentPartition.TRAINING)
    validation = development([("aaba", "eng"), ("bbab", "fra")], 5, ExperimentPartition.VALIDATION)
    # These synthetic placeholders satisfy the pipeline's partition contract.
    placeholder = ManifestSample(WiliSample("test:000001", "abab", "eng"),
                                 overlaps_official_training=False)
    test = DatasetSubset(scope, ExperimentPartition.OFFICIAL_TEST, (placeholder,))
    non_overlap = DatasetSubset(scope, ExperimentPartition.NON_OVERLAPPING_TEST, (placeholder,))
    splits = ExperimentSplits(scope, training, validation, test, non_overlap)
    datasets = build_experiment_datasets(splits, expected_labels={"eng", "fra"})
    loaders = build_data_loaders(datasets, batch_size=4, max_length=4, seed=123)
    config = TransformerConfig(datasets.vocabulary.size, datasets.label_encoder.num_classes,
                               0, 4, 8, 2, 1, 16, 0.0)
    return CharacterTransformerClassifier(config), loaders


def test_synthetic_transformer_training_and_validation_integration():
    model, loaders = _synthetic_pipeline()
    optimizer = build_optimizer(model, OptimizerConfig(learning_rate=0.01))
    criterion = build_criterion()
    training = train_one_epoch(model, loaders.training, optimizer, criterion,
                               device="cpu", num_classes=2)
    validation = validate_one_epoch(model, loaders.validation, criterion, device="cpu",
                                    num_classes=2, global_step=training.global_step)
    assert (training.num_samples, training.num_batches, training.global_step) == (4, 1, 1)
    assert (validation.num_samples, validation.num_batches, validation.metrics.total_support) == (2, 1, 2)
    assert math.isfinite(training.mean_loss) and math.isfinite(validation.mean_loss)
    print(f"Synthetic integration: train_loss={training.mean_loss:.8f}, "
          f"validation_loss={validation.mean_loss:.8f}, "
          f"validation_accuracy={validation.metrics.accuracy:.4f}, "
          f"validation_macro_f1={validation.metrics.macro_f1:.4f}, updates={training.optimizer_updates}")
    pad = model.input_embedding.character_embedding.embedding.weight[0]
    assert torch.count_nonzero(pad) == 0
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_synthetic_overfitting_learns_training_relation():
    """Overfit four synthetic training texts as an engine sanity check."""
    model, loaders = _synthetic_pipeline()
    optimizer = build_optimizer(model, OptimizerConfig(learning_rate=0.02, weight_decay=0.0))
    criterion = build_criterion()
    initial = validate_one_epoch(model, loaders.training, criterion, device="cpu", num_classes=2)
    step = 0
    for _ in range(30):
        result = train_one_epoch(model, loaders.training, optimizer, criterion,
                                 device="cpu", num_classes=2, global_step=step)
        step = result.global_step
    final = validate_one_epoch(model, loaders.training, criterion, device="cpu", num_classes=2,
                               global_step=step)
    print(f"Synthetic overfit: initial_loss={initial.mean_loss:.8f}, final_loss={final.mean_loss:.8f}, "
          f"initial_accuracy={initial.metrics.accuracy:.4f}, final_accuracy={final.metrics.accuracy:.4f}, "
          f"initial_macro_f1={initial.metrics.macro_f1:.4f}, final_macro_f1={final.metrics.macro_f1:.4f}, "
          f"updates={step}")
    assert step == 30
    assert final.mean_loss < initial.mean_loss * 0.5
    assert final.metrics.accuracy >= 0.75
    assert final.metrics.accuracy > initial.metrics.accuracy
    assert final.metrics.macro_f1 > initial.metrics.macro_f1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_cuda_training_validation_and_cpu_agreement():
    """Compare one synthetic FP32 epoch using an explicitly moved model."""
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        cpu = ToyClassifier()
        gpu = copy.deepcopy(cpu).to("cuda")
        config = OptimizerConfig(learning_rate=0.01)
        cpu_result = train_one_epoch(cpu, _loader(), build_optimizer(cpu, config), build_criterion(),
                                     device="cpu", num_classes=3)
        gpu_result = train_one_epoch(gpu, _loader(), build_optimizer(gpu, config), build_criterion(),
                                     device="cuda", num_classes=3)
        validation = validate_one_epoch(gpu, _loader(), build_criterion(), device="cuda", num_classes=3)
        assert gpu_result.mean_loss == pytest.approx(cpu_result.mean_loss, rel=1e-4, abs=1e-5)
        assert gpu_result.global_step == cpu_result.global_step == 3
        assert validation.num_samples == 5 and math.isfinite(validation.mean_loss)
        for left, right in zip(cpu.parameters(), gpu.parameters(), strict=True):
            assert torch.isfinite(right).all() and torch.isfinite(right.grad).all()
            torch.testing.assert_close(left, right.cpu(), rtol=1e-4, atol=1e-5)
