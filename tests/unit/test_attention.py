"""Numerical and contract tests for explicit scaled dot-product attention."""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from language_identification.models import (
    CharacterInputEmbedding,
    MultiHeadSelfAttention,
    TransformerConfig,
    scaled_dot_product_attention,
)


def _reference(query, key, value, mask):
    """Compute attention with Python scalar arithmetic and stable softmax."""
    outputs, probabilities = [], []
    for b in range(len(query)):
        batch_outputs, batch_weights = [], []
        for h in range(len(query[b])):
            head_outputs, head_weights = [], []
            for q in query[b][h]:
                scores = [
                    sum(a * c for a, c in zip(q, k)) / math.sqrt(len(q))
                    if mask[b][j] else -math.inf
                    for j, k in enumerate(key[b][h])
                ]
                maximum = max(scores)
                exp = [math.exp(s - maximum) for s in scores]
                weights = [e / sum(exp) for e in exp]
                head_weights.append(weights)
                head_outputs.append([
                    sum(w * v[d] for w, v in zip(weights, value[b][h]))
                    for d in range(len(q))
                ])
            batch_outputs.append(head_outputs)
            batch_weights.append(head_weights)
        outputs.append(batch_outputs)
        probabilities.append(batch_weights)
    return torch.tensor(outputs, dtype=torch.float64), torch.tensor(probabilities, dtype=torch.float64)


def test_independent_scaled_reference() -> None:
    q = torch.tensor([[[[1., 0.], [0., 1.], [-1., 1.]],
                       [[2., -1.], [1., 1.], [0., -2.]]],
                      [[[1., 1.], [-2., 0.], [2., 1.]],
                        [[0., 2.], [1., -1.], [2., 0.]]]], dtype=torch.float64)
    k = q.flip(-2)
    v = q * 2 + 1
    mask = torch.tensor([[True, False, True], [False, True, True]])
    expected, weights = _reference(q.tolist(), k.tolist(), v.tolist(), mask.tolist())
    actual, actual_weights = scaled_dot_product_attention(q, k, v, mask, return_weights=True)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_weights, weights, rtol=1e-12, atol=1e-12)
    assert torch.count_nonzero(actual_weights.masked_select(~mask[:, None, None, :])) == 0
    torch.testing.assert_close(actual_weights.sum(-1), torch.ones_like(actual_weights.sum(-1)))


@pytest.mark.parametrize("dimension", [1, 3])
def test_uniform_attention_and_single_valid_key(dimension: int) -> None:
    q = torch.zeros(2, 2, 3, dimension, dtype=torch.float64)
    v = torch.arange(q.numel(), dtype=q.dtype).reshape_as(q)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    out, weights = scaled_dot_product_attention(q, q, v, mask, return_weights=True)
    torch.testing.assert_close(weights[0, 0, 0], torch.tensor([0.5, 0., 0.5], dtype=q.dtype))
    torch.testing.assert_close(out[0], ((v[0, :, 0] + v[0, :, 2]) / 2)[:, None].expand(-1, 3, -1))
    torch.testing.assert_close(out[1], v[1, :, 1:2].expand(-1, 3, -1))
    assert torch.equal(weights[1, :, :, 1], torch.ones_like(weights[1, :, :, 1]))


def test_length_one() -> None:
    q = torch.tensor([[[[2., -3.]]]])
    out, weights = scaled_dot_product_attention(q, q, q, torch.ones(1, 1, dtype=torch.bool),
                                                return_weights=True)
    assert torch.equal(out, q)
    assert weights.item() == 1


@pytest.mark.parametrize("dimension", [1, 2])
def test_known_nonuniform_scores(dimension: int) -> None:
    q = torch.zeros(1, 1, 2, dimension, dtype=torch.float64)
    q[..., 0] = 1
    k = q.clone()
    k[0, 0, 1, 0] = -1
    v = torch.zeros_like(q)
    v[0, 0, 1, 0] = 2
    out, weights = scaled_dot_product_attention(
        q, k, v, torch.tensor([[True, True]]), return_weights=True
    )
    first = 1 / (1 + math.exp(-2 / math.sqrt(dimension)))
    torch.testing.assert_close(weights[0, 0, 0], torch.tensor([first, 1 - first], dtype=q.dtype))
    assert out[0, 0, 0, 0].item() == pytest.approx(2 * (1 - first))


def test_nonfinite_inputs_are_not_silently_sanitized() -> None:
    q = torch.tensor([[[[float("nan")]]]])
    k = torch.ones_like(q)
    out = scaled_dot_product_attention(q, k, k, torch.tensor([[True]]))
    assert torch.isnan(out).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pytorch_reference_and_gradients(dtype) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        tensors = [torch.randn(2, 3, 4, 5, dtype=dtype, requires_grad=True) for _ in range(3)]
    q, k, v = tensors
    mask = torch.tensor([[True, True, False, True], [False, True, True, False]])
    actual = scaled_dot_product_attention(q, k, v, mask)
    reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :],
                                               dropout_p=0.0, is_causal=False)
    torch.testing.assert_close(actual, reference)
    actual_grads = torch.autograd.grad(actual.square().sum(), tensors)
    reference_grads = torch.autograd.grad(reference.square().sum(), tensors)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad)
        assert torch.isfinite(actual_grad).all()


def test_gradcheck_and_masked_gradients() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        tensors = tuple(torch.randn(1, 2, 3, 2, dtype=torch.float64, requires_grad=True)
                        for _ in range(3))
    mask = torch.tensor([[True, False, True]])
    assert torch.autograd.gradcheck(lambda q, k, v: scaled_dot_product_attention(q, k, v, mask),
                                    tensors)
    out = scaled_dot_product_attention(*tensors, mask)
    q_grad, k_grad, v_grad = torch.autograd.grad(out.sum(), tensors)
    for grad in (q_grad, k_grad, v_grad):
        assert grad.shape == tensors[0].shape and torch.isfinite(grad).all()
    assert torch.count_nonzero(k_grad[:, :, 1]) == 0
    assert torch.count_nonzero(v_grad[:, :, 1]) == 0
    assert torch.count_nonzero(q_grad) > 0
    assert torch.count_nonzero(k_grad) > 0
    assert torch.count_nonzero(v_grad) > 0


def test_padding_invariance_with_nonzero_values() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        q, k, v = (torch.randn(2, 2, 3, 4, dtype=torch.float64) for _ in range(3))
        extra = [torch.randn(2, 2, 2, 4, dtype=torch.float64) + 10 for _ in range(3)]
    mask = torch.tensor([[True, True, False], [True, False, True]])
    saved_mask = mask.clone()
    baseline = scaled_dot_product_attention(q, k, v, mask)
    extended = [torch.cat((t, e), dim=2) for t, e in zip((q, k, v), extra)]
    extended_mask = torch.cat((mask, torch.zeros(2, 2, dtype=torch.bool)), dim=1)
    result = scaled_dot_product_attention(*extended, extended_mask)
    torch.testing.assert_close(result[:, :, :3], baseline, atol=1e-12, rtol=1e-12)
    changed_k, changed_v = k.clone(), v.clone()
    changed_k.masked_fill_(~mask[:, None, :, None], 123.0)
    changed_v.masked_fill_(~mask[:, None, :, None], -456.0)
    changed = scaled_dot_product_attention(q, changed_k, changed_v, mask)
    torch.testing.assert_close(changed, baseline, atol=1e-12, rtol=1e-12)
    assert torch.equal(mask, saved_mask)


def test_dropout_matches_pytorch_without_renormalization() -> None:
    q = torch.tensor([[[[1., 0.], [0., 1.], [1., 1.]]]])
    v = torch.eye(3).unsqueeze(0).unsqueeze(0)[..., :2]
    mask = torch.tensor([[True, False, True]])
    _, weights = scaled_dot_product_attention(q, q, v, mask, return_weights=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        dropped = F.dropout(weights, p=0.5, training=True)
        torch.random.default_generator.manual_seed(17)
        output, returned = scaled_dot_product_attention(q, q, v, mask, dropout_p=0.5,
                                                         training=True, return_weights=True)
    torch.testing.assert_close(output, dropped @ v)
    torch.testing.assert_close(returned, weights)
    assert torch.count_nonzero(dropped[..., 1]) == 0
    assert ((dropped == 0) | torch.isclose(dropped, weights * 2)).all()
    assert not torch.allclose(dropped.sum(-1), torch.ones_like(dropped.sum(-1)))


@pytest.mark.parametrize("p,training", [(0., True), (0., False), (0.8, False)])
def test_dropout_disabled(p: float, training: bool) -> None:
    q = torch.tensor([[[[1., 0.], [0., 1.]]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    torch.testing.assert_close(
        scaled_dot_product_attention(q, q, q, mask, dropout_p=p, training=training),
        scaled_dot_product_attention(q, q, q, mask),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_dtype_and_finite_gradients(dtype) -> None:
    q = torch.tensor([[[[300., 300.], [300., -300.]]]], dtype=dtype, requires_grad=True)
    k = q.detach().clone().requires_grad_()
    v = torch.tensor([[[[1., 2.], [3., 4.]]]], dtype=dtype, requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out, weights = scaled_dot_product_attention(q, k, v, mask, return_weights=True)
    assert out.dtype == dtype
    assert weights.dtype == (torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype)
    assert torch.isfinite(out).all() and torch.isfinite(weights).all()
    out.sum().backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


@pytest.fixture
def inputs():
    q = torch.ones(2, 2, 3, 4)
    return q, q.clone(), q.clone(), torch.ones(2, 3, dtype=torch.bool)


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("bad,error", [
    (None, TypeError), ([], TypeError), (torch.ones(2, 2, 3), ValueError),
    (torch.empty(2, 0, 3, 4), ValueError), (torch.ones(2, 2, 3, 4, dtype=torch.long), TypeError),
    (torch.ones(2, 2, 3, 4, dtype=torch.bool), TypeError),
    (torch.ones(2, 2, 3, 5), ValueError),
    (torch.ones(2, 2, 3, 4, dtype=torch.float64), TypeError),
    (torch.empty(2, 2, 3, 4, device="meta"), ValueError),
])
def test_invalid_qkv(inputs, index, bad, error) -> None:
    args = list(inputs)
    args[index] = bad
    with pytest.raises(error):
        scaled_dot_product_attention(*args)


@pytest.mark.parametrize("mask,error", [
    (None, TypeError), (torch.ones(2, 3), TypeError),
    (torch.ones(2, 3, dtype=torch.long), TypeError),
    (torch.ones(2, 1, 3, dtype=torch.bool), ValueError),
    (torch.ones(1, 3, dtype=torch.bool), ValueError),
    (torch.zeros(2, 3, dtype=torch.bool), ValueError),
    (torch.tensor([[True, False, True], [False, False, False]]), ValueError),
    (torch.empty(2, 3, dtype=torch.bool, device="meta"), ValueError),
])
def test_invalid_mask(inputs, mask, error) -> None:
    with pytest.raises(error):
        scaled_dot_product_attention(*inputs[:3], mask)


@pytest.mark.parametrize("p,error", [
    (True, TypeError), ("0.1", TypeError), (None, TypeError), (-0.1, ValueError),
    (1., ValueError), (2., ValueError), (float("nan"), ValueError), (float("inf"), ValueError),
])
def test_invalid_dropout(inputs, p, error) -> None:
    with pytest.raises(error, match="dropout_p"):
        scaled_dot_product_attention(*inputs, dropout_p=p)


@pytest.mark.parametrize("field", ["training", "return_weights"])
@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_invalid_control_flags(inputs, field, value) -> None:
    with pytest.raises(TypeError, match=field):
        scaled_dot_product_attention(*inputs, **{field: value})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_attention_and_gradients(inputs) -> None:
    q, k, v = (tensor.cuda().requires_grad_() for tensor in inputs[:3])
    mask = inputs[3].cuda()
    mask[:, 1] = False
    out = scaled_dot_product_attention(q, k, v, mask)
    assert out.device == q.device and torch.isfinite(out).all()
    out.sum().backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None and tensor.grad.device == q.device
        assert torch.isfinite(tensor.grad).all()
    for tensor in (k, v):
        assert torch.count_nonzero(tensor.grad.transpose(1, 2)[~mask]) == 0


# Multi-head self-attention tests

def _mha_config(**changes) -> TransformerConfig:
    values = dict(vocab_size=11, num_classes=3, pad_id=0, max_length=6,
                  d_model=4, num_heads=2, num_layers=1, ff_dim=8, dropout=0.0)
    return TransformerConfig(**(values | changes))


def _projections(module):
    return (module.query_projection, module.key_projection,
            module.value_projection, module.output_projection)


def _linear_reference(rows, projection):
    weights = projection.weight.detach().tolist()
    biases = projection.bias.detach().tolist()
    return [[sum(a * b for a, b in zip(row, weight)) + bias
             for weight, bias in zip(weights, biases)] for row in rows]


def test_mha_controlled_scalar_reference() -> None:
    module = MultiHeadSelfAttention(_mha_config()).double().eval()
    with torch.no_grad():
        for index, layer in enumerate(_projections(module)):
            layer.weight.copy_(torch.eye(4, dtype=torch.float64).roll(index, dims=0))
            layer.bias.copy_(torch.arange(1, 5, dtype=torch.float64) * (index + 1) / 10)
    x = torch.tensor([[[1., 2., -1., 0.], [0., 1., 2., -2.], [3., 1., 0., 2.]]],
                     dtype=torch.float64)
    mask = torch.tensor([[True, False, True]])
    projected = [_linear_reference(x[0].tolist(), layer) for layer in _projections(module)[:3]]
    heads = [
        [[[[row[h * 2 + d] for d in range(2)] for row in rows] for h in range(2)]]
        for rows in projected
    ]
    head_output, expected_weights = _reference(*heads[:3], mask.tolist())
    combined = [[head_output[0, h, t, d].item() for h in range(2) for d in range(2)]
                for t in range(3)]
    expected_output = torch.tensor([_linear_reference(combined, module.output_projection)],
                                   dtype=torch.float64)
    actual, weights = module(x, mask, return_weights=True)
    torch.testing.assert_close(actual, expected_output, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(weights, expected_weights, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("profile", ["tiny", "small", "medium"])
@pytest.mark.parametrize("scope", [(679, 20), (10363, 235)])
def test_mha_parameter_counts_and_initialization(profile, scope) -> None:
    cfg = getattr(TransformerConfig, profile)(*scope)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        first = MultiHeadSelfAttention(cfg)
        torch.random.default_generator.manual_seed(42)
        second = MultiHeadSelfAttention(cfg)
    d = cfg.d_model
    assert sum(p.numel() for p in first.parameters()) == 4 * d * d + 4 * d
    pointers = set()
    for layer, other in zip(_projections(first), _projections(second)):
        assert layer.weight.numel() + layer.bias.numel() == d * d + d
        assert torch.equal(layer.weight, other.weight)
        assert torch.count_nonzero(layer.bias) == 0
        assert layer.weight.abs().max() <= math.sqrt(3 / d)
        pointers.add(layer.weight.data_ptr())
    assert len(pointers) == 4


@pytest.mark.parametrize(("d", "heads", "length"), [(1, 1, 1), (5, 1, 6), (9, 3, 3), (4, 2, 4)])
def test_mha_custom_shapes_and_noncontiguous(d, heads, length) -> None:
    module = MultiHeadSelfAttention(_mha_config(d_model=d, num_heads=heads)).eval()
    x = torch.randn(2, d, length).transpose(1, 2)
    mask = torch.ones(2, length, dtype=torch.bool)
    output, weights = module(x, mask, return_weights=True)
    torch.testing.assert_close(output, module(x.contiguous(), mask))
    assert output.shape == (2, length, d)
    assert weights.shape == (2, heads, length, length)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mha_pytorch_reference_outputs_weights_and_gradients(dtype) -> None:
    cfg = _mha_config()
    module = MultiHeadSelfAttention(cfg).to(dtype=dtype).eval()
    reference = torch.nn.MultiheadAttention(cfg.d_model, cfg.num_heads, dropout=0.0,
                                            bias=True, batch_first=True).to(dtype=dtype).eval()
    layers = _projections(module)
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([layer.weight for layer in layers[:3]]))
        reference.in_proj_bias.copy_(torch.cat([layer.bias for layer in layers[:3]]))
        reference.out_proj.load_state_dict(layers[3].state_dict())
    x = torch.randn(2, 4, cfg.d_model, dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    mask = torch.tensor([[True, False, True, True], [False, True, True, False]])
    actual, weights = module(x, mask, return_weights=True)
    expected, ref_weights = reference(x_ref, x_ref, x_ref, key_padding_mask=~mask,
                                      need_weights=True, average_attn_weights=False)
    tol = 1e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(weights, ref_weights, atol=tol, rtol=tol)
    (actual.square().sum()).backward()
    (expected.square().sum()).backward()
    torch.testing.assert_close(x.grad, x_ref.grad, atol=tol, rtol=tol)
    for layer, w_grad, b_grad in zip(layers[:3], reference.in_proj_weight.grad.chunk(3),
                                     reference.in_proj_bias.grad.chunk(3)):
        torch.testing.assert_close(layer.weight.grad, w_grad, atol=tol, rtol=tol)
        torch.testing.assert_close(layer.bias.grad, b_grad, atol=tol, rtol=tol)
    torch.testing.assert_close(layers[3].weight.grad, reference.out_proj.weight.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(layers[3].bias.grad, reference.out_proj.bias.grad, atol=tol, rtol=tol)


def test_mha_gradcheck_and_padding_invariance() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(81)
        module = MultiHeadSelfAttention(_mha_config()).double().eval()
        x = torch.randn(1, 2, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True]])
    assert torch.autograd.gradcheck(lambda z: module(z, mask), (x,))
    extended = torch.cat((x.detach(), torch.full((1, 2, 4), 17., dtype=x.dtype)), dim=1)
    extended.requires_grad_()
    extended_mask = torch.tensor([[True, True, False, False]])
    result, weights = module(extended, extended_mask, return_weights=True)
    torch.testing.assert_close(result[:, :2], module(x, mask), atol=1e-12, rtol=1e-12)
    assert torch.count_nonzero(weights[..., 2:]) == 0
    result[:, :2].square().sum().backward()
    assert torch.count_nonzero(extended.grad[:, 2:]) == 0
    changed = extended.detach().clone()
    changed[:, 2:] = -38
    torch.testing.assert_close(module(changed, extended_mask)[:, :2], result[:, :2])
    longer = torch.cat((extended.detach(), torch.randn_like(extended)), dim=0)
    mixed_mask = torch.cat((extended_mask, torch.tensor([[True, False, True, False]])))
    torch.testing.assert_close(module(longer, mixed_mask)[:1, :2], result[:, :2])


def test_mha_training_dropout_reference() -> None:
    cfg = _mha_config(dropout=0.5)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(82)
        module = MultiHeadSelfAttention(cfg).train()
        x = torch.randn(1, 3, 4)
    mask = torch.tensor([[True, False, True]])
    q, k, v = [layer(x).reshape(1, 3, 2, 2).transpose(1, 2) for layer in _projections(module)[:3]]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(2)
    weights = scores.masked_fill(~mask[:, None, None, :], -math.inf).softmax(-1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        dropped = F.dropout(weights, p=0.5, training=True)
        expected = module.output_projection((dropped @ v).transpose(1, 2).reshape(1, 3, 4))
        torch.random.default_generator.manual_seed(31)
        actual, returned = module(x, mask, return_weights=True)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(returned, weights)
    module.eval()
    expected_eval = module.output_projection((weights @ v).transpose(1, 2).reshape(1, 3, 4))
    torch.testing.assert_close(module(x, mask), expected_eval)


def test_mha_single_valid_key_with_interleaved_padding() -> None:
    module = MultiHeadSelfAttention(_mha_config()).double().eval()
    x = torch.tensor([[[1., 2., 3., 4.], [4., 3., 2., 1.], [-1., 0., 1., 2.]]],
                     dtype=torch.float64)
    mask = torch.tensor([[False, True, False]])
    output, weights = module(x, mask, return_weights=True)
    expected = module.output_projection(module.value_projection(x[:, 1:2]))
    torch.testing.assert_close(output, expected.expand_as(output))
    assert torch.equal(weights[..., 1], torch.ones_like(weights[..., 1]))
    assert torch.count_nonzero(weights[..., [0, 2]]) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_mha_cpu_dtype_and_gradients(dtype) -> None:
    module = MultiHeadSelfAttention(_mha_config()).to(dtype=dtype).eval()
    x = torch.randn(2, 3, 4, dtype=dtype, requires_grad=True)
    output, weights = module(x, torch.ones(2, 3, dtype=torch.bool), return_weights=True)
    assert output.dtype == dtype
    assert weights.dtype == (torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype)
    output.float().square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_mha_cpu_autocast() -> None:
    module = MultiHeadSelfAttention(_mha_config()).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, weights = module(torch.randn(1, 3, 4), torch.ones(1, 3, dtype=torch.bool),
                                 return_weights=True)
    assert output.dtype == torch.bfloat16
    assert weights.dtype == torch.float32


def test_mha_state_dict_and_embedding_integration() -> None:
    cfg = _mha_config()
    embedding = CharacterInputEmbedding(cfg).eval()
    module = MultiHeadSelfAttention(cfg).eval()
    restored = MultiHeadSelfAttention(cfg).eval()
    assert set(module.state_dict()) == {
        f"{name}_projection.{field}" for name in ("query", "key", "value", "output")
        for field in ("weight", "bias")
    }
    restored.load_state_dict(module.state_dict(), strict=True)
    ids = torch.tensor([[1, 3, 0], [4, 5, 6]])
    mask = ids != 0
    x = embedding(ids, mask)
    output, weights = module(x, mask, return_weights=True)
    other, other_weights = restored(x, mask, return_weights=True)
    torch.testing.assert_close(output, other)
    torch.testing.assert_close(weights, other_weights)
    assert torch.isfinite(output).all()
    output[mask].square().sum().backward()
    grad = embedding.character_embedding.embedding.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[0]) == 0
    padded = torch.tensor([[1, 3, 0, 0, 0]])
    padded_mask = padded != 0
    padded_out = module(embedding(padded, padded_mask), padded_mask)
    torch.testing.assert_close(padded_out[0, :2], output[0, :2])


@pytest.mark.parametrize("x,error", [
    (None, TypeError), (torch.ones(1, 2, 4, dtype=torch.long), TypeError),
    (torch.ones(2, 4), ValueError), (torch.empty(0, 2, 4), ValueError),
    (torch.empty(1, 0, 4), ValueError), (torch.ones(1, 2, 3), ValueError),
    (torch.ones(1, 7, 4), ValueError), (torch.empty(1, 2, 4, device="meta"), ValueError),
])
def test_mha_invalid_input(x, error) -> None:
    with pytest.raises(error):
        MultiHeadSelfAttention(_mha_config())(x, torch.ones(1, 2, dtype=torch.bool))


def test_mha_invalid_config_mask_and_return_flag() -> None:
    with pytest.raises(TypeError, match="config"):
        MultiHeadSelfAttention(None)
    module = MultiHeadSelfAttention(_mha_config())
    x = torch.ones(1, 2, 4)
    with pytest.raises(TypeError, match="return_weights"):
        module(x, torch.ones(1, 2, dtype=torch.bool), return_weights=1)
    for mask, error in [(None, TypeError), (torch.ones(1, 2), TypeError),
                        (torch.ones(2, 2, dtype=torch.bool), ValueError),
                        (torch.zeros(1, 2, dtype=torch.bool), ValueError),
                        (torch.empty(1, 2, dtype=torch.bool, device="meta"), ValueError)]:
        with pytest.raises(error):
            module(x, mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_mha_cuda_forward_backward() -> None:
    module = MultiHeadSelfAttention(_mha_config()).cuda()
    x = torch.randn(2, 3, 4, device="cuda", requires_grad=True)
    mask = torch.tensor([[True, False, True], [True, True, False]], device="cuda")
    output, weights = module(x, mask, return_weights=True)
    assert torch.count_nonzero(weights.masked_select(~mask[:, None, None, :])) == 0
    output.sum().backward()
    assert output.device == x.device and torch.isfinite(output).all()
    assert x.grad is not None and x.grad.device == x.device and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and p.grad.device == x.device and torch.isfinite(p.grad).all()
               for p in module.parameters())
