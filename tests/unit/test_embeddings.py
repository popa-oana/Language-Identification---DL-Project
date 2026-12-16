"""Tests for character lookup, sinusoidal positions and input embeddings."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from language_identification.data.dataloaders import LanguageIdentificationCollator
from language_identification.data.dataset import EncodedSample
from language_identification.models import (
    CharacterEmbedding,
    CharacterInputEmbedding,
    SinusoidalPositionalEncoding,
    TransformerConfig,
)


@pytest.fixture
def config() -> TransformerConfig:
    return TransformerConfig(11, 3, 2, 8, 6, 2, 1, 12, 0.1)


def test_config_import_does_not_import_torch() -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); "
         "from language_identification.models import TransformerConfig; "
         "assert 'torch' not in sys.modules", str(Path(__file__).resolve().parents[2] / "src")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("dimension", [1, 5, 6])
def test_embedding_shape_initialization_and_count(
    config: TransformerConfig, dimension: int
) -> None:
    cfg = replace(config, d_model=dimension, num_heads=1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        first = CharacterEmbedding(cfg)
        torch.random.default_generator.manual_seed(42)
        second = CharacterEmbedding(cfg)
    assert torch.equal(first.embedding.weight, second.embedding.weight)
    assert first.embedding.weight.shape == (11, dimension)
    assert sum(p.numel() for p in first.parameters()) == 11 * dimension
    assert torch.count_nonzero(first.embedding.weight[cfg.pad_id]) == 0
    assert first(torch.tensor([[0, 1, 2], [3, 4, 5]])).shape == (2, 3, dimension)


def test_lookup_scaling_and_gradients(config: TransformerConfig) -> None:
    module = CharacterEmbedding(config)
    with torch.no_grad():
        module.embedding.weight.copy_(torch.arange(66).reshape(11, 6))
        module.embedding.weight[config.pad_id].zero_()
    ids = torch.tensor([[1, 3, 2], [3, 1, 2]])
    output = module(ids)
    expected = torch.tensor([[[6, 7, 8, 9, 10, 11], [18, 19, 20, 21, 22, 23], [0]*6],
                             [[18, 19, 20, 21, 22, 23], [6, 7, 8, 9, 10, 11], [0]*6]],
                            dtype=torch.float32) * math.sqrt(6)
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    gradient = module.embedding.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient[2]) == 0
    torch.testing.assert_close(gradient[1], torch.full((6,), 2 * math.sqrt(6)))
    torch.testing.assert_close(gradient[3], torch.full((6,), 2 * math.sqrt(6)))
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("value,error", [
    (None, TypeError), ([[1]], TypeError), (torch.tensor([[1.0]]), TypeError),
    (torch.tensor([1]), ValueError), (torch.empty((0, 1), dtype=torch.long), ValueError),
    (torch.empty((1, 0), dtype=torch.long), ValueError),
    (torch.zeros((1, 9), dtype=torch.long), ValueError),
    (torch.tensor([[-1]]), ValueError), (torch.tensor([[11]]), ValueError),
])
def test_embedding_rejects_invalid_ids(config, value, error) -> None:
    with pytest.raises(error):
        CharacterEmbedding(config)(value)


@pytest.mark.parametrize("dimension", [1, 2, 5, 6, 9])
def test_sinusoidal_formula_independently(config: TransformerConfig, dimension: int) -> None:
    cfg = replace(config, d_model=dimension, num_heads=1)
    module = SinusoidalPositionalEncoding(cfg)
    expected = torch.tensor([
        [((math.sin if d % 2 == 0 else math.cos)
          (p / (10000 ** ((2 * (d // 2)) / dimension)))) for d in range(dimension)]
        for p in range(cfg.max_length)
    ], dtype=module.positional_encoding.dtype).unsqueeze(0)
    torch.testing.assert_close(module.positional_encoding, expected, atol=1e-7, rtol=1e-6)
    assert module.positional_encoding.shape == (1, 8, dimension)
    assert list(module.parameters()) == []
    assert "positional_encoding" in dict(module.named_buffers())
    assert "positional_encoding" not in module.state_dict()
    assert not module.positional_encoding.requires_grad
    other = SinusoidalPositionalEncoding(cfg)
    assert torch.equal(module.positional_encoding, other.positional_encoding)


def test_position_buffer_conversions_preserve_stored_values(config: TransformerConfig) -> None:
    config = replace(config, max_length=512, d_model=7, num_heads=1)
    original = SinusoidalPositionalEncoding(config)
    stored = original.positional_encoding.clone()
    expected = torch.tensor([
        [((math.sin if d % 2 == 0 else math.cos)
          (position / (10000 ** ((2 * (d // 2)) / config.d_model))))
         for d in range(config.d_model)]
        for position in range(config.max_length)
    ], dtype=torch.float64).unsqueeze(0)
    epsilon = torch.finfo(stored.dtype).eps
    torch.testing.assert_close(stored.double(), expected, atol=epsilon, rtol=0)
    assert torch.equal(stored, SinusoidalPositionalEncoding(config).positional_encoding)
    for conversion, dtype in (("double", torch.float64), ("half", torch.float16),
                              ("bfloat16", torch.bfloat16)):
        converted = getattr(SinusoidalPositionalEncoding(config), conversion)()
        buffer = converted.positional_encoding
        assert buffer.dtype == dtype
        assert torch.equal(buffer, stored.to(dtype=dtype))
        # Conversion retains the precision of the original stored buffer.
        tolerance = epsilon + torch.finfo(dtype).eps
        torch.testing.assert_close(buffer.double(), expected, atol=tolerance, rtol=0)
        assert "positional_encoding" not in converted.state_dict()
        assert "positional_encoding" in dict(converted.named_buffers())
    assert torch.equal(original.positional_encoding, stored)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_position_dtype_broadcast_and_gradient(config: TransformerConfig, dtype) -> None:
    module = SinusoidalPositionalEncoding(config).to(dtype=dtype)
    buffer = module.positional_encoding
    x = torch.zeros((3, 8, 6), dtype=dtype, requires_grad=True)
    y = module(x)
    assert y.dtype == dtype and y.device == x.device
    torch.testing.assert_close(y, buffer.expand(3, -1, -1))
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert module.positional_encoding is buffer
    assert module(torch.zeros((1, 1, 6), dtype=dtype)).shape == (1, 1, 6)


@pytest.mark.parametrize("value,error", [
    (None, TypeError), (torch.zeros(1, 2, 6, dtype=torch.long), TypeError),
    (torch.zeros(2, 6), ValueError), (torch.zeros(0, 2, 6), ValueError),
    (torch.zeros(1, 0, 6), ValueError), (torch.zeros(1, 2, 5), ValueError),
    (torch.zeros(1, 9, 6), ValueError), (torch.empty(1, 1, 6, device="meta"), ValueError),
])
def test_position_rejects_invalid_inputs(config, value, error) -> None:
    with pytest.raises(error):
        SinusoidalPositionalEncoding(config)(value)


@pytest.mark.parametrize("component", [CharacterEmbedding, SinusoidalPositionalEncoding,
                                       CharacterInputEmbedding])
def test_components_require_config(component) -> None:
    with pytest.raises(TypeError, match="config"):
        component(None)


def test_integrated_formula_and_padding_in_evaluation(config: TransformerConfig) -> None:
    module = CharacterInputEmbedding(config).eval()
    ids = torch.tensor([[1, 3, 2, 2], [4, 5, 6, 2]])
    mask = ids != config.pad_id
    output = module(ids, mask)
    expected = module.character_embedding.embedding(ids) * math.sqrt(config.d_model)
    expected = expected + module.positional_encoding.positional_encoding[:, :4]
    expected = expected.masked_fill(~mask.unsqueeze(-1), 0)
    torch.testing.assert_close(output, expected)
    assert torch.count_nonzero(output[~mask]) == 0
    single = module(ids[:1, :2], mask[:1, :2])
    torch.testing.assert_close(single, output[:1, :2])
    padded = torch.tensor([[1, 3, 2, 2, 2, 2]])
    torch.testing.assert_close(single, module(padded, padded != 2)[:, :2])
    assert torch.equal(output, module(ids, mask))


def test_integrated_dropout_and_backward(config: TransformerConfig) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(122)
        module = CharacterInputEmbedding(replace(config, dropout=0.5)).train()
    ids = torch.tensor([[1, 3, 2], [4, 5, 2]])
    mask = ids != 2
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        first = module(ids, mask)
        torch.random.default_generator.manual_seed(123)
        second = module(ids, mask)
    assert torch.equal(first, second)
    assert torch.count_nonzero(first[~mask]) == 0
    assert torch.isfinite(first).all()
    first.sum().backward()
    grad = module.character_embedding.embedding.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[2]) == 0
    assert torch.count_nonzero(grad[1]) > 0


def test_integrated_dropout_matches_controlled_reference(config: TransformerConfig) -> None:
    cfg = replace(config, dropout=0.5)
    ids = torch.tensor([[1, 3, 2, 2], [4, 5, 6, 2]])
    mask = ids != cfg.pad_id
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        module = CharacterInputEmbedding(cfg).train()
        scaled = module.character_embedding.embedding.weight[ids] * math.sqrt(cfg.d_model)
        positioned = scaled + module.positional_encoding.positional_encoding[:, :ids.shape[1]]
        torch.random.default_generator.manual_seed(456)
        expected = F.dropout(positioned, p=cfg.dropout, training=True).masked_fill(~mask.unsqueeze(-1), 0.0)
        torch.random.default_generator.manual_seed(456)
        actual = module(ids, mask)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.count_nonzero(actual[~mask]) == 0
        assert not torch.equal(actual[mask], positioned[mask])

        module.eval()
        expected_eval = positioned.masked_fill(~mask.unsqueeze(-1), 0.0)
        torch.testing.assert_close(module(ids, mask), expected_eval, atol=0, rtol=0)

        no_dropout = CharacterInputEmbedding(replace(cfg, dropout=0.0)).train()
        no_dropout.load_state_dict(module.state_dict(), strict=True)
        torch.testing.assert_close(no_dropout(ids, mask), expected_eval, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_integrated_dtype_and_finite_gradients(config: TransformerConfig, dtype) -> None:
    module = CharacterInputEmbedding(config).to(dtype=dtype).eval()
    ids = torch.tensor([[1, 3, 2]])
    output = module(ids, ids != 2)
    assert output.dtype == dtype
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert torch.isfinite(module.character_embedding.embedding.weight.grad).all()


def test_mask_replaces_nonfinite_pad_representations(config: TransformerConfig) -> None:
    module = CharacterInputEmbedding(config).eval()
    with torch.no_grad():
        module.character_embedding.embedding.weight[config.pad_id].fill_(float("nan"))
    ids = torch.tensor([[1, 3, 2]])
    output = module(ids, ids != 2)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[:, 2]) == 0


def test_standalone_embedding_accepts_all_padding(config: TransformerConfig) -> None:
    ids = torch.full((2, 1), config.pad_id, dtype=torch.long)
    assert torch.count_nonzero(CharacterEmbedding(config)(ids)) == 0


def test_embedding_rejects_mismatched_device(config: TransformerConfig) -> None:
    ids = torch.empty((1, 1), dtype=torch.long, device="meta")
    with pytest.raises(ValueError, match="device"):
        CharacterEmbedding(config)(ids)


@pytest.mark.parametrize("mask,error", [
    (None, TypeError), (torch.tensor([[1, 0]]), TypeError),
    (torch.tensor([True, False]), ValueError), (torch.tensor([[True]]), ValueError),
    (torch.tensor([[True, True]]), ValueError), (torch.tensor([[False, False]]), ValueError),
    (torch.empty((1, 2), dtype=torch.bool, device="meta"), ValueError),
])
def test_integrated_rejects_invalid_masks(config, mask, error) -> None:
    with pytest.raises(error):
        CharacterInputEmbedding(config)(torch.tensor([[1, 2]]), mask)


def test_integrated_rejects_all_padding(config: TransformerConfig) -> None:
    ids = torch.tensor([[1, 2], [2, 2]])
    with pytest.raises(ValueError, match="at least one"):
        CharacterInputEmbedding(config)(ids, ids != 2)


def test_integrated_state_dict_round_trip(config: TransformerConfig) -> None:
    original = CharacterInputEmbedding(config).eval()
    state = original.state_dict()
    assert list(state) == ["character_embedding.embedding.weight"]
    restored = CharacterInputEmbedding(config).eval()
    restored.load_state_dict(state, strict=True)
    ids = torch.tensor([[1, 3, 2]])
    torch.testing.assert_close(original(ids, ids != 2), restored(ids, ids != 2))


@pytest.mark.parametrize("profile", ["tiny", "small", "medium"])
@pytest.mark.parametrize("scope", [(679, 20), (10363, 235)])
def test_parameter_counts_for_candidate_scopes(profile: str, scope: tuple[int, int]) -> None:
    cfg = getattr(TransformerConfig, profile)(*scope)
    module = CharacterInputEmbedding(cfg)
    assert sum(p.numel() for p in module.parameters() if p.requires_grad) == cfg.vocab_size * cfg.d_model
    assert sum(p.numel() for p in module.positional_encoding.parameters()) == 0


def test_collator_batch_contract() -> None:
    cfg = TransformerConfig(11, 3, 0, 8, 6, 2, 1, 12, 0.0)
    batch = LanguageIdentificationCollator(vocab_size=11, num_classes=3, max_length=8)(
        [EncodedSample("a", [1, 3], 0), EncodedSample("b", [4], 1)]
    )
    output = CharacterInputEmbedding(cfg).eval()(batch["input_ids"], batch["attention_mask"])
    assert output.shape == (2, 2, 6)
    assert torch.count_nonzero(output[1, 1]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_transfer_and_gradients(config: TransformerConfig) -> None:
    module = CharacterInputEmbedding(config).cuda().eval()
    ids = torch.tensor([[1, 3, 2]], device="cuda")
    output = module(ids, ids != 2)
    assert output.device.type == "cuda"
    output.sum().backward()
    gradient = module.character_embedding.embedding.weight.grad
    assert gradient is not None and gradient.device == ids.device
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[module.config.pad_id]) == 0
