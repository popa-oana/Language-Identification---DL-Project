"""Numerical and contract tests for explicit scaled dot-product attention."""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from language_identification.models import scaled_dot_product_attention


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
        torch.manual_seed(29)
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
        torch.manual_seed(12)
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
        torch.manual_seed(7)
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
        torch.manual_seed(17)
        dropped = F.dropout(weights, p=0.5, training=True)
        torch.manual_seed(17)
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
    out = scaled_dot_product_attention(q, k, v, mask)
    assert out.device.type == "cuda"
    out.sum().backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
