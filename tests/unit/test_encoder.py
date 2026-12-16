"""Tests for the position-wise FFN and the Post-LN encoder block."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from language_identification.models import (
    CharacterEmbedding,
    CharacterInputEmbedding,
    MultiHeadSelfAttention,
    PositionwiseFeedForward,
    SinusoidalPositionalEncoding,
    TransformerConfig,
    TransformerEncoderBlock,
    scaled_dot_product_attention,
)


def config(**changes) -> TransformerConfig:
    """Return a small configuration with independently chosen dimensions."""
    values = dict(vocab_size=11, num_classes=3, pad_id=0, max_length=6,
                  d_model=4, num_heads=2, num_layers=2, ff_dim=5, dropout=0.0)
    return TransformerConfig(**(values | changes))


def linear(rows, layer):
    """Evaluate an affine projection with Python scalar arithmetic."""
    weights = layer.weight.detach().tolist()
    biases = layer.bias.detach().tolist()
    return [[sum(a * b for a, b in zip(row, weight)) + bias
             for weight, bias in zip(weights, biases)] for row in rows]


def gelu(rows):
    """Evaluate exact GELU using the normal cumulative distribution."""
    return [[0.5 * x * (1 + math.erf(x / math.sqrt(2))) for x in row] for row in rows]


def norm(rows, layer):
    """Evaluate LayerNorm with population variance and affine parameters."""
    gamma, beta = layer.weight.detach().tolist(), layer.bias.detach().tolist()
    result = []
    for row in rows:
        mean = sum(row) / len(row)
        variance = sum((x - mean) ** 2 for x in row) / len(row)
        result.append([g * (x - mean) / math.sqrt(variance + layer.eps) + b
                       for x, g, b in zip(row, gamma, beta)])
    return result


def set_controlled_parameters(module):
    """Use nonzero biases and deterministic, nontrivial weights."""
    with torch.no_grad():
        for index, parameter in enumerate(module.parameters()):
            values = torch.arange(parameter.numel(), dtype=parameter.dtype, device=parameter.device)
            parameter.copy_(((values + 2 * index) % 13 - 6).reshape_as(parameter) / 7)
        for name in ("attention_layer_norm", "ffn_layer_norm"):
            if hasattr(module, name):
                getattr(module, name).weight.add_(1)
                getattr(module, name).bias.add_(0.25)


def attention_reference(rows, mask, attention):
    """Compute multi-head attention entirely with scalar operations."""
    q, k, v = [linear(rows, layer) for layer in (
        attention.query_projection, attention.key_projection, attention.value_projection
    )]
    head_dim = attention.config.head_dim
    combined = []
    for query in q:
        output = []
        for start in range(0, len(query), head_dim):
            scores = [
                sum(query[d] * key[d] for d in range(start, start + head_dim))
                / math.sqrt(head_dim) if valid else -math.inf
                for key, valid in zip(k, mask)
            ]
            peak = max(scores)
            exponentials = [math.exp(score - peak) for score in scores]
            probabilities = [p / sum(exponentials) for p in exponentials]
            output.extend(sum(p * value[d] for p, value in zip(probabilities, v))
                          for d in range(start, start + head_dim))
        combined.append(output)
    return linear(combined, attention.output_projection)


def block_reference(rows, mask, block):
    """Compute each Post-LN sublayer independently of PyTorch forward methods."""
    attention = attention_reference(rows, mask, block.self_attention)
    residual = [[a + b for a, b in zip(x, y)] for x, y in zip(rows, attention)]
    normalized = norm(residual, block.attention_layer_norm)
    x1 = [row if valid else [0.] * len(row) for row, valid in zip(normalized, mask)]
    hidden = gelu(linear(x1, block.feed_forward.input_projection))
    ffn = linear(hidden, block.feed_forward.output_projection)
    residual = [[a + b for a, b in zip(x, y)] for x, y in zip(x1, ffn)]
    normalized = norm(residual, block.ffn_layer_norm)
    return [row if valid else [0.] * len(row) for row, valid in zip(normalized, mask)]


def test_ffn_scalar_reference_exact_gelu() -> None:
    module = PositionwiseFeedForward(config()).double().eval()
    set_controlled_parameters(module)
    x = torch.tensor([[[1., -2., 0., 3.], [-1., 0., 2., -3.]]], dtype=torch.float64)
    hidden = linear(x[0].tolist(), module.input_projection)
    expected = linear(gelu(hidden), module.output_projection)
    assert module.activation.approximate == "none"
    assert min(min(row) for row in hidden) < 0 < max(max(row) for row in hidden)
    torch.testing.assert_close(module(x), torch.tensor([expected], dtype=x.dtype), atol=1e-12, rtol=1e-12)
    assert module.input_projection(x).shape == (1, 2, 5)


def test_block_scalar_reference_post_ln() -> None:
    block = TransformerEncoderBlock(config(layer_norm_eps=0.03)).double().eval()
    set_controlled_parameters(block)
    x = torch.tensor([[[1., -2., 0., 3.], [8., 4., -2., 1.], [-1., 0., 2., -3.]]],
                     dtype=torch.float64)
    mask = torch.tensor([[True, False, True]])
    expected = block_reference(x[0].tolist(), mask[0].tolist(), block)
    torch.testing.assert_close(block(x, mask), torch.tensor([expected], dtype=x.dtype), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("profile", ["tiny", "small", "medium"])
@pytest.mark.parametrize("scope", [(679, 20), (10363, 235)])
def test_parameter_counts_and_initialization(profile, scope) -> None:
    cfg = getattr(TransformerConfig, profile)(*scope)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        first = TransformerEncoderBlock(cfg)
        torch.random.default_generator.manual_seed(42)
        second = TransformerEncoderBlock(cfg)
    d, f = cfg.d_model, cfg.ff_dim
    count = lambda module: sum(p.numel() for p in module.parameters() if p.requires_grad)
    assert count(first.self_attention) == 4 * d**2 + 4 * d
    assert count(first.feed_forward) == 2 * d * f + f + d
    assert count(first.attention_layer_norm) == count(first.ffn_layer_norm) == 2 * d
    assert count(first) == 4 * d**2 + 2 * d * f + 9 * d + f
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    for layer in (first.feed_forward.input_projection, first.feed_forward.output_projection):
        bound = math.sqrt(6 / (layer.in_features + layer.out_features))
        assert layer.weight.abs().max() <= bound
        assert torch.count_nonzero(layer.bias) == 0
    for layer in (first.attention_layer_norm, first.ffn_layer_norm):
        assert torch.equal(layer.weight, torch.ones_like(layer.weight))
        assert torch.count_nonzero(layer.bias) == 0
        assert layer.eps == cfg.layer_norm_eps
    assert first.attention_layer_norm.weight.data_ptr() != first.ffn_layer_norm.weight.data_ptr()


@pytest.mark.parametrize(("d", "f", "heads", "length"), [
    (1, 1, 1, 1), (3, 7, 1, 6), (9, 4, 3, 3), (4, 5, 2, 2),
])
def test_custom_dimensions_and_positionwise_independence(d, f, heads, length) -> None:
    cfg = config(d_model=d, ff_dim=f, num_heads=heads)
    ffn = PositionwiseFeedForward(cfg).eval()
    block = TransformerEncoderBlock(cfg).eval()
    x = torch.randn(2, d, length).transpose(1, 2)
    mask = torch.ones(2, length, dtype=torch.bool)
    assert ffn(x).shape == block(x, mask).shape == (2, length, d)
    torch.testing.assert_close(ffn(x), ffn(x.contiguous()))
    if length > 1:
        changed = x.clone()
        changed[0, 0] += 5
        torch.testing.assert_close(ffn(changed)[0, 1:], ffn(x)[0, 1:])
        torch.testing.assert_close(ffn(changed)[1], ffn(x)[1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pytorch_encoder_reference_outputs_and_gradients(dtype) -> None:
    cfg = config(layer_norm_eps=0.002)
    block = TransformerEncoderBlock(cfg).to(dtype=dtype).eval()
    reference = nn.TransformerEncoderLayer(
        d_model=cfg.d_model, nhead=cfg.num_heads, dim_feedforward=cfg.ff_dim,
        activation="gelu", dropout=0., batch_first=True, norm_first=False,
        layer_norm_eps=cfg.layer_norm_eps, bias=True,
    ).to(dtype=dtype).eval()
    mha, ffn = block.self_attention, block.feed_forward
    with torch.no_grad():
        reference.self_attn.in_proj_weight.copy_(torch.cat([
            layer.weight for layer in (mha.query_projection, mha.key_projection, mha.value_projection)]))
        reference.self_attn.in_proj_bias.copy_(torch.cat([
            layer.bias for layer in (mha.query_projection, mha.key_projection, mha.value_projection)]))
        reference.self_attn.out_proj.load_state_dict(mha.output_projection.state_dict())
        reference.linear1.load_state_dict(ffn.input_projection.state_dict())
        reference.linear2.load_state_dict(ffn.output_projection.state_dict())
        reference.norm1.load_state_dict(block.attention_layer_norm.state_dict())
        reference.norm2.load_state_dict(block.ffn_layer_norm.state_dict())
    x = torch.randn(2, 4, cfg.d_model, dtype=dtype, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    mask = torch.tensor([[True, False, True, True], [False, True, True, False]])
    actual = block(x, mask)
    expected = reference(other, src_key_padding_mask=~mask)
    tol = 2e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(actual[mask], expected[mask], atol=tol, rtol=tol)
    # PyTorch does not zero query padding after each sublayer.
    torch.testing.assert_close(actual, expected.masked_fill(~mask.unsqueeze(-1), 0), atol=tol, rtol=tol)
    weights = torch.arange(actual[mask].numel(), dtype=dtype).reshape_as(actual[mask]) / 7
    (actual[mask] * weights).sum().backward()
    (expected[mask] * weights).sum().backward()
    torch.testing.assert_close(x.grad, other.grad, atol=tol, rtol=tol)
    assert torch.count_nonzero(x.grad[~mask]) == 0
    for field in ("weight", "bias"):
        qkv_grad = getattr(reference.self_attn, f"in_proj_{field}").grad.chunk(3)
        for layer, grad in zip((mha.query_projection, mha.key_projection, mha.value_projection), qkv_grad):
            torch.testing.assert_close(getattr(layer, field).grad, grad, atol=tol, rtol=tol)
        for layer, ref in ((mha.output_projection, reference.self_attn.out_proj),
                           (ffn.input_projection, reference.linear1),
                           (ffn.output_projection, reference.linear2),
                           (block.attention_layer_norm, reference.norm1),
                           (block.ffn_layer_norm, reference.norm2)):
            torch.testing.assert_close(getattr(layer, field).grad, getattr(ref, field).grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("kind", ["ffn", "block"])
def test_gradcheck_and_backward(kind) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(83)
        module = (PositionwiseFeedForward(config()) if kind == "ffn"
                  else TransformerEncoderBlock(config())).double().eval()
        x = torch.randn(1, 3, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    function = (lambda z: module(z)) if kind == "ffn" else (lambda z: module(z, mask))
    assert torch.autograd.gradcheck(function, (x,))
    result = function(x)
    weights = torch.arange(result.numel(), dtype=result.dtype).reshape_as(result) / 5
    loss = (result * weights).sum() if kind == "ffn" else (result[mask] * weights[mask]).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    if kind == "block":
        assert torch.count_nonzero(x.grad[~mask]) == 0


def training_reference(block, x, mask):
    """Reproduce the four stochastic operations in their specified order."""
    mha, ffn = block.self_attention, block.feed_forward
    batch, length, dim = x.shape
    heads = block.self_attention.config.num_heads
    q, k, v = [layer(x).reshape(batch, length, heads, dim // heads).transpose(1, 2)
               for layer in (mha.query_projection, mha.key_projection, mha.value_projection)]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(dim // heads)
    weights = scores.masked_fill(~mask[:, None, None, :], -math.inf).softmax(-1)
    p = block.self_attention.config.dropout
    weights = F.dropout(weights, p=p, training=True)
    attention = (weights @ v).transpose(1, 2).reshape(batch, length, dim)
    attention = mha.output_projection(attention)
    x1 = block.attention_layer_norm(x + F.dropout(attention, p=p, training=True))
    x1 = x1.masked_fill(~mask.unsqueeze(-1), 0)
    hidden = F.gelu(ffn.input_projection(x1), approximate="none")
    hidden = F.dropout(hidden, p=p, training=True)
    result = ffn.output_projection(hidden)
    result = block.ffn_layer_norm(x1 + F.dropout(result, p=p, training=True))
    return result.masked_fill(~mask.unsqueeze(-1), 0)


def test_training_dropout_order_and_eval() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(84)
        block = TransformerEncoderBlock(config(dropout=0.4)).train()
        x = torch.randn(2, 4, 4)
    mask = torch.tensor([[True, False, True, True], [False, True, False, True]])
    saved_mask = mask.clone()
    assert block.self_attention.config.dropout == block.feed_forward.dropout.p == 0.4
    assert block.attention_output_dropout.p == block.ffn_output_dropout.p == 0.4
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        expected = training_reference(block, x, mask)
        torch.random.default_generator.manual_seed(123)
        actual = block(x, mask)
    torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(actual[~mask]) == 0
    assert torch.equal(mask, saved_mask)
    block.eval()
    assert all(not module.training for module in block.modules())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        first = block(x, mask)
        torch.random.default_generator.manual_seed(8)
        second = block(x, mask)
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_zero_dropout_training_equals_evaluation() -> None:
    block = TransformerEncoderBlock(config()).train()
    x = torch.randn(1, 3, 4)
    mask = torch.tensor([[True, True, False]])
    torch.testing.assert_close(block(x, mask), block.eval()(x, mask), atol=0, rtol=0)


def test_padding_invariance_and_intermediate_masking() -> None:
    block = TransformerEncoderBlock(config(dropout=0.35)).double().eval()
    set_controlled_parameters(block)
    x = torch.tensor([[[1., -2., 3., 0.], [2., 1., -3., 4.]]], dtype=torch.float64)
    padded = torch.cat((x, torch.full((1, 2, 4), 17., dtype=x.dtype)), dim=1)
    mask = torch.tensor([[True, True, False, False]])
    captured = []
    handle = block.feed_forward.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
    try:
        expected = block(x, torch.ones(1, 2, dtype=torch.bool))
        actual = block(padded, mask)
        changed = padded.clone()
        changed[:, 2:] = -37
        torch.testing.assert_close(block(changed, mask), actual, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(actual[:, :2], expected, atol=1e-12, rtol=1e-12)
        assert torch.count_nonzero(captured[1][~mask]) == 0
        assert torch.count_nonzero(actual[~mask]) == 0
        mixed = torch.cat((padded, torch.randn_like(padded)), dim=0)
        mixed_mask = torch.tensor([[True, False, True, False], [True, True, True, True]])
        mixed_x = torch.cat((padded[:, :1], padded[:, 2:3], padded[:, 1:2], padded[:, 3:]), dim=1)
        mixed[0] = mixed_x[0]
        torch.testing.assert_close(block(mixed, mixed_mask)[0, [0, 2]], expected[0],
                                   atol=1e-12, rtol=1e-12)
        single_mask = torch.tensor([[False, True, False, False]])
        single = block(padded, single_mask)
        assert torch.count_nonzero(single[~single_mask]) == 0
        torch.testing.assert_close(single[:, 1:2], block(padded[:, 1:2], torch.ones(1, 1, dtype=torch.bool)),
                                   atol=1e-12, rtol=1e-12)
        block.train()
        result = block(padded, mask)
        assert torch.count_nonzero(captured[-1][~mask]) == torch.count_nonzero(result[~mask]) == 0
    finally:
        handle.remove()


@pytest.mark.parametrize("d", [1, 3, 4])
@pytest.mark.parametrize("scale", [0., 1e-5, 1.])
def test_layer_norm_population_variance_and_epsilon(d, scale) -> None:
    block = TransformerEncoderBlock(config(d_model=d, num_heads=1, layer_norm_eps=0.07)).double()
    layer = block.attention_layer_norm
    with torch.no_grad():
        layer.weight.copy_(torch.arange(1, d + 1, dtype=torch.float64))
        layer.bias.fill_(0.3)
    x = (torch.arange(2 * d, dtype=torch.float64).reshape(2, d) * scale + 2).requires_grad_()
    expected = torch.tensor(norm(x.detach().tolist(), layer), dtype=x.dtype)
    actual = layer(x)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    (actual * torch.arange(d, dtype=x.dtype)).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_embedding_integration_and_independent_blocks() -> None:
    cfg = config()
    embedding = CharacterInputEmbedding(cfg).eval()
    first, second = (TransformerEncoderBlock(cfg).eval() for _ in range(2))
    assert {p.data_ptr() for p in first.parameters()}.isdisjoint(p.data_ptr() for p in second.parameters())
    ids = torch.tensor([[1, 2, 0], [3, 0, 4]])
    mask = ids != cfg.pad_id
    result = second(first(embedding(ids, mask), mask), mask)
    assert result.shape == (2, 3, 4) and torch.isfinite(result).all()
    assert torch.count_nonzero(result[~mask]) == 0
    (result[mask] * torch.arange(4)).sum().backward()
    grad = embedding.character_embedding.embedding.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[cfg.pad_id]) == 0
    padded_ids = torch.tensor([[1, 2, 0, 0, 0]])
    padded_mask = padded_ids != cfg.pad_id
    single_ids = ids[:1, :2]
    with torch.no_grad():
        original = second(first(embedding(single_ids, torch.ones_like(single_ids, dtype=torch.bool)),
                                torch.ones_like(single_ids, dtype=torch.bool)),
                          torch.ones_like(single_ids, dtype=torch.bool))
        extended = second(first(embedding(padded_ids, padded_mask), padded_mask), padded_mask)
    torch.testing.assert_close(extended[:, :2], original, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kind", ["ffn", "block"])
def test_state_dict_round_trip(kind) -> None:
    cls = PositionwiseFeedForward if kind == "ffn" else TransformerEncoderBlock
    module, restored = cls(config()).eval(), cls(config()).eval()
    state = module.state_dict()
    expected = {"input_projection.weight", "input_projection.bias", "output_projection.weight", "output_projection.bias"}
    if kind == "block":
        expected = {f"feed_forward.{name}" for name in expected} | {
            f"self_attention.{projection}_projection.{field}"
            for projection in ("query", "key", "value", "output") for field in ("weight", "bias")
        } | {f"{layer}.{field}" for layer in ("attention_layer_norm", "ffn_layer_norm")
             for field in ("weight", "bias")}
    assert set(state) == expected
    restored.load_state_dict(state, strict=True)
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in state.items())
    x = torch.randn(1, 3, 4)
    mask = torch.tensor([[True, False, True]])
    if kind == "ffn":
        torch.testing.assert_close(module(x), restored(x))
    else:
        torch.testing.assert_close(module(x, mask), restored(x, mask))
        assert torch.count_nonzero(restored(x, mask)[~mask]) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["ffn", "block"])
def test_cpu_dtype_forward_backward(dtype, kind) -> None:
    module = (PositionwiseFeedForward(config()) if kind == "ffn" else TransformerEncoderBlock(config())).to(dtype=dtype)
    x = torch.randn(2, 3, 4, dtype=dtype, requires_grad=True)
    mask = torch.tensor([[True, False, True], [True, True, False]])
    output = module(x) if kind == "ffn" else module(x, mask)
    assert output.dtype == dtype and torch.isfinite(output).all()
    output.float().square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_cpu_autocast_precision() -> None:
    block = TransformerEncoderBlock(config()).eval()
    x = torch.randn(1, 3, 4, requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    observed = {}
    handles = [
        block.self_attention.register_forward_hook(lambda m, a, o: observed.update(attention=o.dtype)),
        block.feed_forward.input_projection.register_forward_hook(lambda m, a, o: observed.update(linear=o.dtype)),
        block.feed_forward.activation.register_forward_hook(lambda m, a, o: observed.update(gelu=o.dtype)),
        block.attention_layer_norm.register_forward_hook(lambda m, a, o: observed.update(norm=o.dtype)),
    ]
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = block(x, mask)
            q = block.self_attention.query_projection(x).reshape(1, 3, 2, 2).transpose(1, 2)
            _, weights = scaled_dot_product_attention(q, q, q, mask, return_weights=True)
    finally:
        for handle in handles:
            handle.remove()
    assert observed == {"attention": torch.bfloat16, "linear": torch.bfloat16,
                        "gelu": torch.bfloat16, "norm": torch.float32}
    assert output.dtype == weights.dtype == torch.float32
    output.square().sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("cls", [PositionwiseFeedForward, TransformerEncoderBlock])
def test_invalid_config(cls) -> None:
    with pytest.raises(TypeError, match="config"):
        cls(None)


@pytest.mark.parametrize("kind", ["ffn", "block"])
@pytest.mark.parametrize("x,error", [
    (None, TypeError), ([], TypeError), (torch.ones(2, 4), ValueError),
    (torch.empty(0, 2, 4), ValueError), (torch.empty(1, 0, 4), ValueError),
    (torch.empty(1, 2, 0), ValueError), (torch.ones(1, 2, 3), ValueError),
    (torch.ones(1, 7, 4), ValueError), (torch.ones(1, 2, 4, dtype=torch.long), TypeError),
    (torch.ones(1, 2, 4, dtype=torch.bool), TypeError),
    (torch.empty(1, 2, 4, device="meta"), ValueError),
])
def test_invalid_input(kind, x, error) -> None:
    with pytest.raises(error):
        if kind == "ffn":
            PositionwiseFeedForward(config())(x)
        else:
            TransformerEncoderBlock(config())(x, torch.ones(1, 2, dtype=torch.bool))


@pytest.mark.parametrize("mask,error", [
    (None, TypeError), ([], TypeError), (torch.ones(2, 3), TypeError),
    (torch.ones(2, 3, dtype=torch.long), TypeError),
    (torch.ones(2, 1, 3, dtype=torch.bool), ValueError),
    (torch.ones(1, 3, dtype=torch.bool), ValueError),
    (torch.empty(2, 3, dtype=torch.bool, device="meta"), ValueError),
    (torch.tensor([[True, False, True], [False, False, False]]), ValueError),
])
def test_invalid_mask(mask, error) -> None:
    with pytest.raises(error):
        TransformerEncoderBlock(config())(torch.ones(2, 3, 4), mask)


def test_public_exports_and_lazy_config_import() -> None:
    import language_identification.models as models

    assert all(getattr(models, name) is not None for name in models.__all__)
    assert models.PositionwiseFeedForward is PositionwiseFeedForward
    assert models.TransformerEncoderBlock is TransformerEncoderBlock
    with pytest.raises(AttributeError):
        getattr(models, "unknown_component")
    subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); "
         "from language_identification.models import TransformerConfig; "
         "assert 'torch' not in sys.modules", str(Path(__file__).resolve().parents[2] / "src")],
        check=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("kind", ["ffn", "block"])
def test_cuda_forward_backward(kind) -> None:
    module = (PositionwiseFeedForward(config()) if kind == "ffn"
              else TransformerEncoderBlock(config())).cuda()
    x = torch.randn(2, 3, 4, device="cuda", requires_grad=True)
    mask = torch.tensor([[True, False, True], [True, True, False]], device="cuda")
    output = module(x) if kind == "ffn" else module(x, mask)
    output.square().sum().backward()
    assert output.device == x.device and torch.isfinite(output).all()
    assert x.grad is not None and x.grad.device == x.device and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and p.grad.device == x.device and torch.isfinite(p.grad).all()
               for p in module.parameters())
    if kind == "block":
        assert torch.count_nonzero(output[~mask]) == 0
        assert torch.count_nonzero(x.grad[~mask]) == 0
