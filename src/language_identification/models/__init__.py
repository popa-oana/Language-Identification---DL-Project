"""Configuration and components for the character-level Transformer."""

from language_identification.models.config import TransformerConfig

__all__ = [
    "TransformerConfig",
    "CharacterEmbedding",
    "CharacterInputEmbedding",
    "SinusoidalPositionalEncoding",
    "scaled_dot_product_attention",
    "MultiHeadSelfAttention",
    "PositionwiseFeedForward",
    "TransformerEncoderBlock",
    "masked_mean_pooling",
    "ClassificationHead",
    "CharacterTransformerClassifier",
]


def __getattr__(name: str) -> object:
    """Load PyTorch components only when explicitly requested."""
    if name in {"masked_mean_pooling", "ClassificationHead", "CharacterTransformerClassifier"}:
        from language_identification.models import classifier

        return getattr(classifier, name)
    if name in {"PositionwiseFeedForward", "TransformerEncoderBlock"}:
        from language_identification.models import encoder

        return getattr(encoder, name)
    if name == "scaled_dot_product_attention":
        from language_identification.models.attention import scaled_dot_product_attention

        return scaled_dot_product_attention
    if name == "MultiHeadSelfAttention":
        from language_identification.models.attention import MultiHeadSelfAttention

        return MultiHeadSelfAttention
    if name in {"CharacterEmbedding", "CharacterInputEmbedding", "SinusoidalPositionalEncoding"}:
        from language_identification.models import embeddings

        return getattr(embeddings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
