"""Collect class predictions and source identifiers from evaluation batches."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import chain

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from language_identification.models.config import TransformerConfig
from language_identification.training.reproducibility import resolve_device


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """One prediction associated with its source sample and sequence lengths."""

    sample_id: str
    true_label_id: int
    predicted_label_id: int
    original_length: int
    effective_length: int


_BATCH_FIELDS = frozenset({
    "input_ids", "attention_mask", "labels", "original_lengths", "lengths", "sample_ids",
})


def _device(value: str | torch.device) -> torch.device:
    if isinstance(value, torch.device):
        if value.index is not None:
            raise ValueError("Use an unindexed cpu or cuda device.")
        value = value.type
    selected = resolve_device(value)
    if selected.type == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    return selected


def _batch_tensor(batch: Mapping, name: str, *, dtype: torch.dtype, ndim: int) -> Tensor:
    value = batch[name]
    if not isinstance(value, Tensor) or value.dtype != dtype or value.layout != torch.strided:
        raise TypeError(f"Batch {name} must be a strided tensor with dtype {dtype}.")
    if value.ndim != ndim or value.device.type == "meta":
        raise ValueError(f"Batch {name} must be a {ndim}D tensor with materialized values.")
    return value


def _validate_batch(batch: object, num_classes: int) -> tuple[Tensor, Tensor, list[tuple]]:
    if not isinstance(batch, Mapping) or not _BATCH_FIELDS.issubset(batch):
        raise ValueError("Batch must contain all required DataLoader fields.")
    ids = _batch_tensor(batch, "input_ids", dtype=torch.long, ndim=2)
    mask = _batch_tensor(batch, "attention_mask", dtype=torch.bool, ndim=2)
    labels = _batch_tensor(batch, "labels", dtype=torch.long, ndim=1)
    original = _batch_tensor(batch, "original_lengths", dtype=torch.long, ndim=1)
    lengths = _batch_tensor(batch, "lengths", dtype=torch.long, ndim=1)
    batch_size, width = ids.shape
    if batch_size < 1 or width < 1 or mask.shape != ids.shape:
        raise ValueError("input_ids and attention_mask must have matching nonempty [B, T] shapes.")
    if any(value.shape != (batch_size,) for value in (labels, original, lengths)):
        raise ValueError("Labels and lengths must have shape [B].")
    sample_ids = batch["sample_ids"]
    if not isinstance(sample_ids, (list, tuple)) or len(sample_ids) != batch_size:
        raise ValueError("sample_ids must contain one identifier per sample.")
    if any(type(item) is not str or not item for item in sample_ids):
        raise ValueError("Sample identifiers must be nonempty strings.")
    true = labels.detach().cpu().tolist()
    original_lengths = original.detach().cpu().tolist()
    effective_lengths = lengths.detach().cpu().tolist()
    cpu_mask = mask.detach().cpu()
    if any(label < 0 or label >= num_classes for label in true):
        raise ValueError("Batch labels must be within the fixed class range.")
    if any(not 1 <= length <= width or length > source
           for length, source in zip(effective_lengths, original_lengths, strict=True)):
        raise ValueError("Sequence lengths must be positive and no greater than original lengths or batch width.")
    if cpu_mask.sum(dim=1).tolist() != effective_lengths:
        raise ValueError("Effective lengths must match the attention mask.")
    if width > 1 and bool((cpu_mask[:, 1:] & ~cpu_mask[:, :-1]).any()):
        raise ValueError("The attention mask must use right padding.")
    rows = list(zip(sample_ids, true, original_lengths, effective_lengths, strict=True))
    return ids, mask, rows


def collect_predictions(
    model: nn.Module, data_loader: Iterable[Mapping], *, device: str | torch.device,
    num_classes: int,
) -> tuple[PredictionRecord, ...]:
    """Collect predictions in traversal order without training or moving the model.

    The model must already be on the selected device. Ties in logits select
    the first class ID. Every module's original training flag is restored,
    including on failure. No logits, texts, or probabilities are retained.
    A DataLoader must cover its complete dataset once without dropping rows.
    For other iterables, only the batches actually supplied can be checked.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch module.")
    if type(num_classes) is not int:
        raise TypeError("num_classes must be an integer.")
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")
    config = getattr(model, "config", None)
    if isinstance(config, TransformerConfig) and config.num_classes != num_classes:
        raise ValueError("num_classes does not match the model configuration.")
    selected = _device(device)
    for tensor in chain(model.parameters(), model.buffers()):
        if tensor.device != selected:
            raise ValueError(f"Model tensors must already be on {selected}.")
    expected_count = None
    if isinstance(data_loader, DataLoader):
        if data_loader.drop_last:
            raise ValueError("Prediction DataLoaders must not drop the final batch.")
        try:
            expected_count = len(data_loader.dataset)
        except TypeError:
            pass
    modes = [(module, module.training) for module in model.modules()]
    records: list[PredictionRecord] = []
    seen: set[str] = set()
    try:
        model.eval()
        with torch.no_grad():
            for batch in data_loader:
                ids, mask, rows = _validate_batch(batch, num_classes)
                for sample_id, *_ in rows:
                    if sample_id in seen:
                        raise ValueError(f"Duplicate sample_id: {sample_id!r}.")
                    seen.add(sample_id)
                logits = model(ids.to(selected), mask.to(selected))
                if not isinstance(logits, Tensor) or not logits.is_floating_point():
                    raise TypeError("Model logits must be a floating-point tensor.")
                if logits.shape != (len(rows), num_classes) or logits.device != selected:
                    raise ValueError("Model logits must have shape [B, C] on the selected device.")
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Model logits must be finite.")
                predictions = logits.argmax(dim=1).cpu().tolist()
                records.extend(
                    PredictionRecord(sample_id, true, predicted, original, length)
                    for (sample_id, true, original, length), predicted
                    in zip(rows, predictions, strict=True)
                )
        if not records:
            raise ValueError("Prediction collection requires at least one sample.")
        if expected_count is not None and len(records) != expected_count:
            raise ValueError("Prediction count does not match the DataLoader dataset size.")
    finally:
        for module, training in modes:
            module.training = training
    return tuple(records)
