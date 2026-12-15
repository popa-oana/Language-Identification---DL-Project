"""Character embeddings and sinusoidal positions for the Transformer encoder."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from language_identification.models.config import TransformerConfig


def _validate_config(config: TransformerConfig) -> None:
    if not isinstance(config, TransformerConfig):
        raise TypeError("config must be a TransformerConfig.")


def _validate_ids(input_ids: Tensor, config: TransformerConfig, device: torch.device) -> None:
    """Validate public character IDs before the embedding lookup."""
    if not isinstance(input_ids, Tensor):
        raise TypeError("input_ids must be a Tensor.")
    if input_ids.dtype != torch.long:
        raise TypeError("input_ids must have dtype torch.long.")
    if input_ids.ndim != 2 or min(input_ids.shape) < 1:
        raise ValueError("input_ids must have shape [B, T] with B and T positive.")
    if input_ids.shape[1] > config.max_length:
        raise ValueError("input_ids sequence length exceeds max_length.")
    if input_ids.device != device:
        raise ValueError("input_ids must be on the embedding device.")
    if torch.any((input_ids < 0) | (input_ids >= config.vocab_size)).item():
        raise ValueError("input_ids must be in [0, vocab_size).")


def _validate_mask(input_ids: Tensor, attention_mask: Tensor, pad_id: int) -> None:
    """Validate the integrated input contract after checking the IDs' shape."""
    if not isinstance(attention_mask, Tensor):
        raise TypeError("attention_mask must be a Tensor.")
    if attention_mask.dtype != torch.bool:
        raise TypeError("attention_mask must have dtype torch.bool.")
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must have the same [B, T] shape as input_ids.")
    if attention_mask.device != input_ids.device:
        raise ValueError("attention_mask and input_ids must be on the same device.")
    if not torch.equal(attention_mask, input_ids != pad_id):
        raise ValueError("attention_mask must match input_ids != pad_id.")
    if not torch.all(attention_mask.any(dim=1)).item():
        raise ValueError("Each sequence must contain at least one valid character.")


class CharacterEmbedding(nn.Module):
    """Look up character IDs and scale embeddings by sqrt(d_model).

    Standalone lookup accepts PAD at any position, including all-PAD inputs.
    Padding is excluded from lookup gradients through the embedding padding index.
    UNK is an ordinary token. With min_frequency=1 it may receive no training
    examples in the reference pipeline.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        _validate_config(config)
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=config.d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[config.pad_id].zero_()

    def forward(self, input_ids: Tensor) -> Tensor:
        """Return scaled floating-point representations of shape [B, T, D]."""
        _validate_ids(input_ids, self.config, self.embedding.weight.device)
        return self.embedding(input_ids) * math.sqrt(self.config.d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """Add fixed sinusoidal positions to floating-point [B, T, D] inputs.

    The formula is evaluated in float64 on CPU at construction, then stored in
    the default floating dtype. Later dtype conversions do not recompute it.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        _validate_config(config)
        self.d_model = config.d_model
        self.max_length = config.max_length
        positions = torch.arange(config.max_length, dtype=torch.float64, device="cpu").unsqueeze(1)
        dimensions = torch.arange(0, config.d_model, 2, dtype=torch.float64, device="cpu")
        angles = positions * torch.exp(-math.log(10000.0) * dimensions / config.d_model)
        encoding = torch.empty(config.max_length, config.d_model, dtype=torch.float64, device="cpu")
        encoding[:, 0::2] = torch.sin(angles)
        encoding[:, 1::2] = torch.cos(angles[:, : config.d_model // 2])
        self.register_buffer(
            "positional_encoding", encoding.unsqueeze(0).to(torch.get_default_dtype()),
            persistent=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Add the positional prefix without changing the input dtype or device."""
        if not isinstance(x, Tensor):
            raise TypeError("x must be a Tensor.")
        if not x.is_floating_point():
            raise TypeError("x must have a floating-point dtype.")
        if x.ndim != 3 or min(x.shape) < 1:
            raise ValueError("x must have shape [B, T, D] with positive dimensions.")
        if x.shape[2] != self.d_model:
            raise ValueError("x last dimension must equal d_model.")
        if x.shape[1] > self.max_length:
            raise ValueError("x sequence length exceeds max_length.")
        if x.device != self.positional_encoding.device:
            raise ValueError("x must be on the positional encoding device.")
        positions = self.positional_encoding[:, : x.shape[1], :].to(dtype=x.dtype)
        return x + positions


class CharacterInputEmbedding(nn.Module):
    """Combine scaled lookup, positions, one dropout and explicit PAD masking.

    The integrated interface requires a boolean mask equal to input_ids != pad_id
    and at least one valid token per row. The elementary modules remain usable
    independently. Value checks are isolated from the tensor transformations.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        _validate_config(config)
        self.config = config
        self.character_embedding = CharacterEmbedding(config)
        self.positional_encoding = SinusoidalPositionalEncoding(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return [B, T, D] representations with zeros at PAD positions."""
        embedded = self.character_embedding(input_ids)
        _validate_mask(input_ids, attention_mask, self.config.pad_id)
        positioned = self.positional_encoding(embedded)
        return self.dropout(positioned).masked_fill(~attention_mask.unsqueeze(-1), 0.0)
