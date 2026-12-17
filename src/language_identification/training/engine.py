"""Single-epoch FP32 training and validation for the character classifier."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import chain

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import BatchSampler, DataLoader

from language_identification.data.dataloaders import LanguageIdentificationBatch
from language_identification.evaluation.metrics import (
    ClassificationMetrics,
    compute_classification_metrics_from_confusion_matrix,
    compute_confusion_matrix,
)
from language_identification.evaluation.prediction import _validate_batch
from language_identification.models.config import TransformerConfig
from language_identification.training.config import OptimizerConfig
from language_identification.training.reproducibility import _execution_device


@dataclass(frozen=True, slots=True)
class EpochTrainingResult:
    """Statistics from one training-mode pass and its validated updates."""

    mean_loss: float
    num_samples: int
    num_batches: int
    optimizer_updates: int
    global_step: int
    metrics: ClassificationMetrics
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class EpochValidationResult:
    """Statistics from one evaluation-mode pass with fixed parameters."""

    mean_loss: float
    num_samples: int
    num_batches: int
    metrics: ClassificationMetrics
    duration_seconds: float


class TrainingEngineError(RuntimeError):
    """An epoch failed at a known operation and last validated global step."""

    def __init__(
        self, operation: str, batch_index: int | None, global_step: int,
        cause: Exception, *, update_may_have_applied: bool = False,
    ) -> None:
        self.operation = operation
        self.batch_index = batch_index
        self.global_step = global_step
        self.update_may_have_applied = update_may_have_applied
        location = f"batch={batch_index}" if batch_index is not None else "batch=none"
        recovery = (
            " An optimizer update may have applied; model and optimizer state may be invalid."
            if update_may_have_applied else ""
        )
        super().__init__(f"{operation} failed ({location}, global_step={global_step}): {cause}.{recovery}")


def build_optimizer(model: nn.Module, config: OptimizerConfig) -> torch.optim.AdamW:
    """Build AdamW over trainable parameters only, with one parameter group."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch module.")
    if type(config) is not OptimizerConfig:
        raise TypeError("config must be an OptimizerConfig.")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("The model must have at least one trainable parameter.")
    return torch.optim.AdamW(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2), eps=config.epsilon,
    )


def build_criterion() -> nn.CrossEntropyLoss:
    """Build unweighted mean cross-entropy for raw logits and integer targets.

    The engine validates all targets against the class range before calling
    the loss, so the negative ignore index cannot silently discard a sample.
    """
    return nn.CrossEntropyLoss(weight=None, reduction="mean", label_smoothing=0.0, ignore_index=-100)


def _integer(value: int, name: str, minimum: int) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


def _device(value: str | torch.device) -> torch.device:
    selected = _execution_device(value)
    if selected == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _check_model(model: nn.Module, device: torch.device, num_classes: int) -> None:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch module.")
    config = getattr(model, "config", None)
    if isinstance(config, TransformerConfig) and config.num_classes != num_classes:
        raise ValueError("num_classes does not match the model configuration.")
    for tensor in chain(model.parameters(), model.buffers()):
        if tensor.device != device:
            raise ValueError(f"Model tensors must already be on {device}.")
        if tensor.is_complex() or (tensor.is_floating_point() and tensor.dtype != torch.float32):
            raise TypeError("The engine supports FP32 model tensors only.")
    if torch.is_autocast_enabled(device.type):
        raise ValueError("Autocast is not supported by this FP32 engine.")


def _check_criterion(criterion: nn.CrossEntropyLoss, num_classes: int) -> None:
    if not isinstance(criterion, nn.CrossEntropyLoss):
        raise TypeError("criterion must be a CrossEntropyLoss.")
    if (criterion.weight is not None or criterion.reduction != "mean"
            or criterion.label_smoothing != 0.0 or 0 <= criterion.ignore_index < num_classes):
        raise ValueError("criterion must use unweighted mean cross-entropy without smoothing or ignored classes.")


def _check_optimizer(model: nn.Module, optimizer: torch.optim.AdamW) -> None:
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("optimizer must be an AdamW optimizer.")
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    actual = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if not expected or len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError("Optimizer parameters must match the model's trainable parameters exactly.")


def _check_parameters(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise FloatingPointError(f"Non-finite model parameter {name!r}.")


def _check_gradients(model: nn.Module) -> None:
    found = False
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        gradient = parameter.grad
        if gradient is None:
            continue
        found = True
        if gradient.layout != torch.strided or not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError(f"Non-finite or unsupported gradient for {name!r}.")
    if not found:
        raise ValueError("No gradients were produced for the optimizer.")


def _expected_counts(loader: object) -> tuple[int | None, int | None]:
    """Use sampler counts for standard batches, including subset samplers."""
    if not isinstance(loader, DataLoader):
        return None, None
    batch_sampler = loader.batch_sampler
    if loader.drop_last or getattr(batch_sampler, "drop_last", False):
        raise ValueError("Epoch DataLoaders must use drop_last=False.")
    samples = batches = None
    if type(batch_sampler) is BatchSampler:
        try:
            samples = len(batch_sampler.sampler)
        except TypeError:
            pass
    try:
        batches = len(loader)
    except TypeError:
        pass
    return samples, batches


@contextmanager
def _model_mode(model: nn.Module, training: bool):
    """Restore individual module flags, including mixed modes, on every exit."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        if training:
            model.train()
        else:
            model.eval()
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _transfer(tensor: Tensor, device: torch.device) -> Tensor:
    non_blocking = device.type == "cuda" and tensor.device.type == "cpu" and tensor.is_pinned()
    return tensor.to(device, non_blocking=non_blocking)


def _check_logits(logits: object, size: int, classes: int, device: torch.device) -> None:
    if not isinstance(logits, Tensor) or logits.dtype != torch.float32:
        raise TypeError("Model logits must be a float32 tensor.")
    if logits.shape != (size, classes) or logits.device != device:
        raise ValueError("Model logits must have shape [B, C] on the selected device.")
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Model logits are non-finite.")


def _run_epoch(
    model: nn.Module, data_loader: Iterable[LanguageIdentificationBatch],
    criterion: nn.CrossEntropyLoss, *, device: str | torch.device, num_classes: int,
    global_step: int, optimizer: torch.optim.AdamW | None,
) -> EpochTrainingResult | EpochValidationResult:
    training = optimizer is not None
    _integer(num_classes, "num_classes", 1)
    _integer(global_step, "global_step", 0)
    selected = _device(device)
    _check_model(model, selected, num_classes)
    _check_criterion(criterion, num_classes)
    if training:
        if torch.is_inference_mode_enabled():
            raise ValueError("Training cannot run inside torch.inference_mode().")
        _check_optimizer(model, optimizer)
    expected_samples, expected_batches = _expected_counts(data_loader)
    try:
        _check_parameters(model)
    except Exception as exc:
        raise TrainingEngineError("check initial parameters", None, global_step, exc) from exc

    initial_step = global_step
    samples = batches = 0
    weighted_losses: list[float] = []
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    grad_context = torch.enable_grad if training else torch.no_grad
    with _model_mode(model, training), grad_context():
        try:
            _synchronize(selected)
        except Exception as exc:
            raise TrainingEngineError("synchronize before epoch", None, global_step, exc) from exc
        started = time.perf_counter()
        operation = "read batch"
        batch_index = 1
        may_have_updated = False
        try:
            iterator = iter(data_loader)
            while True:
                operation = "read batch"
                batch_index = batches + 1
                may_have_updated = False
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
                operation = "validate batch"
                ids, mask, rows = _validate_batch(batch, num_classes)
                size = len(rows)
                labels = batch["labels"]
                operation = "transfer batch"
                ids, mask, labels = (_transfer(tensor, selected) for tensor in (ids, mask, labels))
                if training:
                    operation = "zero gradients"
                    optimizer.zero_grad(set_to_none=True)
                operation = "forward"
                logits = model(ids, mask)
                operation = "validate logits"
                _check_logits(logits, size, num_classes, selected)
                operation = "compute loss"
                loss = criterion(logits, labels)
                if (not isinstance(loss, Tensor) or loss.ndim != 0 or loss.dtype != torch.float32
                        or loss.device != selected):
                    raise ValueError("Loss must be a scalar float32 tensor on the selected device.")
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Loss is non-finite.")
                batch_loss = float(loss.detach().item())
                operation = "accumulate batch counts"
                batch_matrix = compute_confusion_matrix(labels, logits.detach().argmax(dim=1), num_classes)
                if training:
                    operation = "backward"
                    loss.backward()
                    operation = "check gradients"
                    _check_gradients(model)
                    operation = "optimizer step"
                    may_have_updated = True
                    optimizer.step()
                    operation = "check updated parameters"
                    _check_parameters(model)
                    global_step += 1
                operation = "accumulate epoch statistics"
                matrix += batch_matrix
                weighted_losses.append(batch_loss * size)
                samples += size
                batches += 1
            operation = "check epoch completeness"
            batch_index = None
            may_have_updated = False
            if not samples or not batches:
                raise ValueError("An epoch requires at least one sample and batch.")
            if expected_samples is not None and samples != expected_samples:
                raise ValueError(f"Processed {samples} samples, expected {expected_samples} from the sampler.")
            if expected_batches is not None and batches != expected_batches:
                raise ValueError(f"Processed {batches} batches, expected {expected_batches} from the DataLoader.")
            operation = "compute epoch metrics"
            metrics = compute_classification_metrics_from_confusion_matrix(matrix)
            mean_loss = math.fsum(weighted_losses) / samples
            operation = "synchronize after epoch"
            _synchronize(selected)
            duration = time.perf_counter() - started
        except Exception as exc:
            raise TrainingEngineError(
                operation, batch_index, global_step, exc, update_may_have_applied=may_have_updated,
            ) from exc
    if training:
        return EpochTrainingResult(mean_loss, samples, batches, global_step - initial_step,
                                   global_step, metrics, duration)
    return EpochValidationResult(mean_loss, samples, batches, metrics, duration)


def train_one_epoch(
    model: nn.Module, data_loader: Iterable[LanguageIdentificationBatch],
    optimizer: torch.optim.AdamW, criterion: nn.CrossEntropyLoss, *,
    device: str | torch.device, num_classes: int, global_step: int = 0,
) -> EpochTrainingResult:
    """Train once, restoring module modes even on failure.

    Metrics use training-mode logits before each corresponding update. They
    describe the evolving model, not a fixed final checkpoint. Timing covers
    iteration and computation with CUDA synchronization at both boundaries.
    A failed or non-finite update cannot be rolled back by this function.
    """
    if optimizer is None:
        raise TypeError("optimizer must be an AdamW optimizer.")
    result = _run_epoch(model, data_loader, criterion, device=device, num_classes=num_classes,
                        global_step=global_step, optimizer=optimizer)
    assert isinstance(result, EpochTrainingResult)
    return result


def validate_one_epoch(
    model: nn.Module, data_loader: Iterable[LanguageIdentificationBatch],
    criterion: nn.CrossEntropyLoss, *, device: str | torch.device, num_classes: int,
    global_step: int = 0,
) -> EpochValidationResult:
    """Validate once without gradients or optimizer updates, restoring module modes.

    global_step is diagnostic context only and is never incremented. Timing
    covers iteration and computation with CUDA synchronization at both boundaries.
    """
    result = _run_epoch(model, data_loader, criterion, device=device, num_classes=num_classes,
                        global_step=global_step, optimizer=None)
    assert isinstance(result, EpochValidationResult)
    return result
