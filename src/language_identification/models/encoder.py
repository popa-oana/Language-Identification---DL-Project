"""Position-wise feed-forward network and post-normalization encoder block."""

from __future__ import annotations

from torch import Tensor, nn

from language_identification.models.attention import MultiHeadSelfAttention
from language_identification.models.config import TransformerConfig


class PositionwiseFeedForward(nn.Module):
    """Apply the same two linear projections independently at each position."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if not isinstance(config, TransformerConfig):
            raise TypeError("config must be a TransformerConfig.")
        self.config = config
        self.input_projection = nn.Linear(config.d_model, config.ff_dim, bias=True)
        self.activation = nn.GELU(approximate="none")
        self.dropout = nn.Dropout(config.dropout)
        self.output_projection = nn.Linear(config.ff_dim, config.d_model, bias=True)
        for projection in (self.input_projection, self.output_projection):
            nn.init.xavier_uniform_(projection.weight, gain=1.0)
            nn.init.zeros_(projection.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Transform [B, T, D] independently; dtype compatibility follows Linear."""
        if not isinstance(x, Tensor):
            raise TypeError("x must be a Tensor.")
        if not x.is_floating_point():
            raise TypeError("x must have a floating-point dtype.")
        if x.ndim != 3 or min(x.shape) < 1:
            raise ValueError("x must have shape [B, T, D] with positive dimensions.")
        if x.shape[2] != self.config.d_model:
            raise ValueError("x last dimension must equal d_model.")
        if x.shape[1] > self.config.max_length:
            raise ValueError("x sequence length exceeds max_length.")
        if x.device != self.input_projection.weight.device:
            raise ValueError("x must be on the projection device.")
        return self.output_projection(self.dropout(self.activation(self.input_projection(x))))


class TransformerEncoderBlock(nn.Module):
    """Bidirectional Post-LN encoder block with explicit query padding masking."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if not isinstance(config, TransformerConfig):
            raise TypeError("config must be a TransformerConfig.")
        self.self_attention = MultiHeadSelfAttention(config)
        self.feed_forward = PositionwiseFeedForward(config)
        self.attention_output_dropout = nn.Dropout(config.dropout)
        self.ffn_output_dropout = nn.Dropout(config.dropout)
        self.attention_layer_norm = nn.LayerNorm(
            config.d_model, eps=config.layer_norm_eps, elementwise_affine=True
        )
        self.ffn_layer_norm = nn.LayerNorm(
            config.d_model, eps=config.layer_norm_eps, elementwise_affine=True
        )
        for norm in (self.attention_layer_norm, self.ffn_layer_norm):
            nn.init.ones_(norm.weight)
            nn.init.zeros_(norm.bias)

    def forward(self, x: Tensor, attention_mask: Tensor) -> Tensor:
        """Encode [B, T, D] using a Boolean valid-key mask [B, T].

        Attention validates input shape, device and mask, including nonempty
        rows. Linear operations follow PyTorch dtype and autocast rules.
        Inputs must be finite.
        """
        attention_output = self.self_attention(x, attention_mask)
        residual = x + self.attention_output_dropout(attention_output)
        normalized = self.attention_layer_norm(residual)
        x1 = normalized.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        ffn_output = self.feed_forward(x1)
        residual = x1 + self.ffn_output_dropout(ffn_output)
        normalized = self.ffn_layer_norm(residual)
        return normalized.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
