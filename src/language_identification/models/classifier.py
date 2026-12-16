"""Masked mean pooling, a linear classification head and a complete character Transformer classifier."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from language_identification.models.config import TransformerConfig
from language_identification.models.embeddings import CharacterInputEmbedding
from language_identification.models.encoder import TransformerEncoderBlock


def masked_mean_pooling(x: Tensor, attention_mask: Tensor) -> Tensor:
    """Average valid positions in [B, T, D], excluding masked PAD values.

    The Boolean [B, T] mask uses True for valid positions. Each row must have
    at least one valid position. Inputs are expected to be finite. Masking
    excludes PAD from the reduction but does not sanitize nonfinite values at
    valid positions.

    FP16 and BF16 inputs accumulate in FP32, and the pooled result is cast
    back to the input dtype. Float32 and float64 retain their input precision.
    """
    if not isinstance(x, Tensor):
        raise TypeError("x must be a Tensor.")
    if x.ndim != 3 or min(x.shape) < 1:
        raise ValueError("x must have shape [B, T, D] with positive dimensions.")
    if not x.is_floating_point():
        raise TypeError("x must have a floating-point dtype.")
    if not isinstance(attention_mask, Tensor):
        raise TypeError("attention_mask must be a Tensor.")
    if attention_mask.dtype != torch.bool:
        raise TypeError("attention_mask must have dtype torch.bool.")
    if attention_mask.shape != x.shape[:2]:
        raise ValueError("attention_mask must have shape [B, T].")
    if attention_mask.device != x.device:
        raise ValueError("attention_mask must be on the same device as x.")
    if not attention_mask.any(dim=1).all().item():
        raise ValueError("Each sequence must contain at least one valid position.")

    output_dtype = x.dtype
    accumulation_dtype = torch.float32 if output_dtype in (torch.float16, torch.bfloat16) else output_dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        values = x.to(dtype=accumulation_dtype)
        masked = values.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        numerator = masked.sum(dim=1)
        denominator = attention_mask.sum(dim=1, keepdim=True).to(dtype=accumulation_dtype)
        pooled = numerator / denominator
    return pooled.to(dtype=output_dtype)


class ClassificationHead(nn.Module):
    """Map pooled [B, D] representations directly to raw class logits."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if not isinstance(config, TransformerConfig):
            raise TypeError("config must be a TransformerConfig.")
        self.projection = nn.Linear(config.d_model, config.num_classes, bias=True)
        nn.init.xavier_uniform_(self.projection.weight, gain=1.0)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return unnormalized logits [B, C]; dtype rules follow nn.Linear."""
        if not isinstance(x, Tensor):
            raise TypeError("x must be a Tensor.")
        if not x.is_floating_point():
            raise TypeError("x must have a floating-point dtype.")
        if x.ndim != 2 or min(x.shape) < 1:
            raise ValueError("x must have shape [B, D] with positive dimensions.")
        if x.shape[1] != self.projection.in_features:
            raise ValueError("x last dimension must equal d_model.")
        if x.device != self.projection.weight.device:
            raise ValueError("x must be on the projection device.")
        return self.projection(x)


class CharacterTransformerClassifier(nn.Module):
    """Classify character sequences with independent Post-LN encoder blocks."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if not isinstance(config, TransformerConfig):
            raise TypeError("config must be a TransformerConfig.")
        self.config = config
        self.input_embedding = CharacterInputEmbedding(config)
        self.encoder_blocks = nn.ModuleList(
            TransformerEncoderBlock(config) for _ in range(config.num_layers)
        )
        self.classification_head = ClassificationHead(config)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return raw logits [B, C] for IDs and their Boolean [B, T] mask.

        The embedding validates IDs, mask consistency and nonempty sequences.
        Encoder blocks and pooling also validate their mask contracts. On
        accelerators these checks can synchronize with the host at each layer.
        """
        x = self.input_embedding(input_ids, attention_mask)
        for encoder_block in self.encoder_blocks:
            x = encoder_block(x, attention_mask)
        pooled = masked_mean_pooling(x, attention_mask)
        return self.classification_head(pooled)
