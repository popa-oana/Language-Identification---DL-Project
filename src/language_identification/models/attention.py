"""Explicit scaled dot-product self-attention for projected character sequences."""

from __future__ import annotations

import math
from typing import Literal, overload

import torch
from torch import Tensor
from torch.nn import functional as F


def _validate_attention_inputs(
    query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor
) -> None:
    """Validate shapes, devices and key availability before computing scores."""
    for name, tensor in (("query", query), ("key", key), ("value", value)):
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a Tensor.")
        if tensor.ndim != 4 or min(tensor.shape) < 1:
            raise ValueError(f"{name} must have shape [B, H, T, d_k] with positive dimensions.")
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must have a floating-point dtype.")
    if key.shape != query.shape or value.shape != query.shape:
        raise ValueError("query, key and value must have identical shapes.")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise TypeError("query, key and value must have the same dtype.")
    if key.device != query.device or value.device != query.device:
        raise ValueError("query, key and value must be on the same device.")
    if not isinstance(attention_mask, Tensor):
        raise TypeError("attention_mask must be a Tensor.")
    if attention_mask.dtype != torch.bool:
        raise TypeError("attention_mask must have dtype torch.bool.")
    if attention_mask.shape != (query.shape[0], query.shape[2]):
        raise ValueError("attention_mask must have shape [B, T].")
    if attention_mask.device != query.device:
        raise ValueError("attention_mask must be on the query device.")
    if not attention_mask.any(dim=-1).all().item():
        raise ValueError("Each sequence must have at least one valid key.")


@overload
def scaled_dot_product_attention(
    query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor, *,
    dropout_p: float = 0.0, training: bool = False, return_weights: Literal[False] = False,
) -> Tensor: ...


@overload
def scaled_dot_product_attention(
    query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor, *,
    dropout_p: float = 0.0, training: bool = False, return_weights: Literal[True],
) -> tuple[Tensor, Tensor]: ...


def scaled_dot_product_attention(
    query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor, *,
    dropout_p: float = 0.0, training: bool = False, return_weights: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute bidirectional attention for equal-shaped Q/K/V [B, H, T, d_k].

    The Boolean [B, T] mask marks valid keys with True. Query padding is not
    zeroed here. Each example must have at least one valid key.

    Q/K/V must be finite. Values are not scanned for finiteness or sanitized;
    nonfinite inputs and arithmetic overflow can propagate to the output.
    FP16 and BF16 inputs use FP32 intermediates, including the QK product and
    value aggregation. The output has the input dtype. Optional weights are
    softmax probabilities before dropout, in the intermediate dtype.
    """
    if type(dropout_p) not in (int, float):
        raise TypeError("dropout_p must be a number, not a boolean or other type.")
    if not 0 <= dropout_p < 1 or not math.isfinite(dropout_p):
        raise ValueError("dropout_p must be finite and in [0, 1).")
    if type(training) is not bool:
        raise TypeError("training must be a boolean.")
    if type(return_weights) is not bool:
        raise TypeError("return_weights must be a boolean.")
    _validate_attention_inputs(query, key, value, attention_mask)

    # Disable autocast so the declared intermediate precision is respected.
    with torch.autocast(device_type=query.device.type, enabled=False):
        compute_dtype = torch.float32 if query.dtype in (torch.float16, torch.bfloat16) else query.dtype
        q, k, v = (tensor.to(dtype=compute_dtype) for tensor in (query, key, value))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(query.shape[-1])
        scores = scores.masked_fill(~attention_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        dropped = F.dropout(weights, p=float(dropout_p), training=training)
        output = (dropped @ v).to(dtype=query.dtype)
    if return_weights:
        return output, weights
    return output
