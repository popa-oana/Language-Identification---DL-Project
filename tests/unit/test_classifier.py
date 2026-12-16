"""Tests for masked mean pooling and the linear classification head."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from language_identification.models import (
    CharacterInputEmbedding,
    ClassificationHead,
    TransformerConfig,
    TransformerEncoderBlock,
    masked_mean_pooling,
)


def config(**changes) -> TransformerConfig:
    """Return a compact configuration for synthetic model tests."""
    values = dict(vocab_size=12, num_classes=3, pad_id=0, max_length=6,
                  d_model=4, num_heads=2, num_layers=2, ff_dim=6, dropout=0.)
    return TransformerConfig(**(values | changes))


def scalar_pool(x, mask):
    """Calculate masked means using Python arithmetic, independently."""
    result = []
    for row, row_mask in zip(x, mask):
        valid = [values for values, keep in zip(row, row_mask) if keep]
        result.append([sum(values[d] for values in valid) / len(valid)
                       for d in range(len(valid[0]))])
    return result


def test_masked_mean_controlled_scalar_reference() -> None:
    x = torch.tensor([
        [[2., 4.], [4., 2.], [6., 9.], [100., -50.]],
        [[-2., 8.], [700., 900.], [6., -4.], [800., 600.]],
    ], dtype=torch.float64)
    mask = torch.tensor([[True, True, True, False], [True, False, True, False]])
    saved_x, saved_mask = x.clone(), mask.clone()
    expected = scalar_pool(x.tolist(), mask.tolist())
    assert expected == [[4., 5.], [2., 2.]]
    torch.testing.assert_close(masked_mean_pooling(x, mask),
                               torch.tensor(expected, dtype=x.dtype), atol=0, rtol=0)
    assert torch.equal(x, saved_x) and torch.equal(mask, saved_mask)


@pytest.mark.parametrize(("batch", "length", "dim"), [(1, 1, 1), (1, 4, 1), (2, 1, 3), (2, 5, 3)])
def test_pooling_shapes_noncontiguous_and_edges(batch, length, dim) -> None:
    values = torch.randn(batch, dim, length).transpose(1, 2)
    mask = torch.ones(batch, length, dtype=torch.bool)
    actual = masked_mean_pooling(values, mask)
    torch.testing.assert_close(actual, values.contiguous().mean(dim=1))
    assert actual.shape == (batch, dim)
    if length == 1:
        torch.testing.assert_close(actual, values[:, 0])


def test_pooling_single_valid_and_interleaved_padding() -> None:
    x = torch.tensor([[[100., -40.], [2., 4.], [60., 70.], [4., 2.], [-3., 9.]]])
    mask = torch.tensor([[False, True, False, True, False]])
    torch.testing.assert_close(masked_mean_pooling(x, mask), torch.tensor([[3., 3.]]))
    one = torch.tensor([[False, False, True, False, False]])
    torch.testing.assert_close(masked_mean_pooling(x, one), x[:, 2])


def test_pooling_padding_invariance_batch_and_input_immutability() -> None:
    first = torch.tensor([[[1., 3.], [-2., 4.], [7., -5.]]], dtype=torch.float64)
    expected = masked_mean_pooling(first, torch.ones(1, 3, dtype=torch.bool))
    padded = torch.cat((first, torch.tensor([[[99., 100.], [-88., -77.]]], dtype=first.dtype)), dim=1)
    mask = torch.tensor([[True, True, True, False, False]])
    x_copy, mask_copy = padded.clone(), mask.clone()
    torch.testing.assert_close(masked_mean_pooling(padded, mask), expected)
    changed = padded.clone()
    changed[:, 3:] = -1e4
    torch.testing.assert_close(masked_mean_pooling(changed, mask), expected)

    other = torch.tensor([[[1., 9.], [3., 7.], [5., 5.], [7., 3.], [9., 1.]]], dtype=first.dtype)
    batch = torch.cat((padded, other), dim=0)
    batch_mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    pooled = masked_mean_pooling(batch, batch_mask)
    torch.testing.assert_close(pooled[0], expected[0])
    torch.testing.assert_close(pooled[1], masked_mean_pooling(other, torch.ones(1, 5, dtype=torch.bool))[0])
    assert torch.equal(padded, x_copy) and torch.equal(mask, mask_copy)

    interleaved = first[:, [0, 0, 1, 2]]
    interleaved_mask = torch.tensor([[True, False, True, True]])
    torch.testing.assert_close(masked_mean_pooling(interleaved, interleaved_mask), expected)


def test_pooling_analytic_gradients_and_gradcheck() -> None:
    x = torch.tensor([
        [[1., 2.], [3., 4.], [20., -10.], [5., 6.]],
        [[-1., 3.], [11., 13.], [21., 23.], [-4., 2.]],
    ], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, False, True], [False, True, True, False]])
    grad_output = torch.tensor([[2., -3.], [5., 7.]], dtype=torch.float64)
    (masked_mean_pooling(x, mask) * grad_output).sum().backward()
    expected = torch.zeros_like(x)
    expected[0, 0] = grad_output[0] / 3
    expected[0, 1] = grad_output[0] / 3
    expected[0, 3] = grad_output[0] / 3
    expected[1, 1] = grad_output[1] / 2
    expected[1, 2] = grad_output[1] / 2
    torch.testing.assert_close(x.grad, expected, atol=0, rtol=0)
    assert torch.count_nonzero(x.grad[~mask]) == 0

    differentiable = torch.randn(2, 3, 2, dtype=torch.float64, requires_grad=True)
    differentiable_mask = torch.tensor([[True, False, True], [False, True, True]])
    assert torch.autograd.gradcheck(lambda z: masked_mean_pooling(z, differentiable_mask),
                                   (differentiable,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_pooling_dtype_forward_backward_and_accumulation(dtype) -> None:
    values = torch.tensor([[[60000.], [60000.], [30000.]]], dtype=dtype, requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    result = masked_mean_pooling(values, mask)
    assert result.dtype == dtype
    expected_mean = values.detach()[:, :2].float().mean(dim=1).to(dtype=dtype)
    torch.testing.assert_close(result, expected_mean, atol=0, rtol=0)
    assert torch.isfinite(result).all()
    if dtype == torch.float16:
        assert torch.isinf(values.detach()[:, :2].sum(dim=1)).all()
    result.float().sum().backward()
    assert torch.isfinite(values.grad).all()
    torch.testing.assert_close(values.grad, torch.tensor([[[0.5], [0.5], [0.]]], dtype=dtype))


def test_pooling_cpu_autocast_uses_float32_accumulation() -> None:
    x = torch.tensor([[[60000.], [60000.], [0.]]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = masked_mean_pooling(x, mask)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, torch.tensor([[60000.]]), atol=0, rtol=0)


def test_classification_head_scalar_logits_and_gradients() -> None:
    head = ClassificationHead(config(d_model=3, num_heads=1, num_classes=2)).double().eval()
    with torch.no_grad():
        head.projection.weight.copy_(torch.tensor([[1., -2., 3.], [-4., 0.5, 2.]], dtype=torch.float64))
        head.projection.bias.copy_(torch.tensor([-0.25, 1.5], dtype=torch.float64))
    x = torch.tensor([[2., -1., 0.5], [-2., 3., 1.]], dtype=torch.float64, requires_grad=True)
    expected = torch.tensor([
        [2 * 1 + (-1) * -2 + .5 * 3 - .25, 2 * -4 + (-1) * .5 + .5 * 2 + 1.5],
        [-2 * 1 + 3 * -2 + 1 * 3 - .25, -2 * -4 + 3 * .5 + 1 * 2 + 1.5],
    ], dtype=x.dtype)
    logits = head(x)
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)
    assert (logits < 0).any() and (logits > 0).any()
    assert not torch.allclose(logits.softmax(dim=-1), logits)

    grad_logits = torch.tensor([[2., -3.], [4., 5.]], dtype=x.dtype)
    (logits * grad_logits).sum().backward()
    torch.testing.assert_close(x.grad, grad_logits @ head.projection.weight)
    torch.testing.assert_close(head.projection.weight.grad, grad_logits.T @ x.detach())
    torch.testing.assert_close(head.projection.bias.grad, grad_logits.sum(dim=0))
    assert torch.autograd.gradcheck(lambda z: head(z), (x.detach().requires_grad_(),))


def test_classification_head_initialization_counts_and_modes() -> None:
    for profile in ("tiny", "small", "medium"):
        for scope in ((679, 20), (10363, 235)):
            cfg = getattr(TransformerConfig, profile)(*scope)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(29)
                first = ClassificationHead(cfg)
                torch.manual_seed(29)
                second = ClassificationHead(cfg)
            assert sum(p.numel() for p in first.parameters()) == cfg.d_model * cfg.num_classes + cfg.num_classes
            assert first.projection.weight.shape == (cfg.num_classes, cfg.d_model)
            assert first.projection.bias.shape == (cfg.num_classes,)
            assert torch.equal(first.projection.weight, second.projection.weight)
            assert torch.equal(first.projection.bias, torch.zeros_like(first.projection.bias))
            assert first.projection.weight.abs().max() <= math.sqrt(6 / (cfg.d_model + cfg.num_classes))
            assert first.projection.weight.data_ptr() != second.projection.weight.data_ptr()
            x = torch.randn(2, cfg.d_model)
            torch.testing.assert_close(first.eval()(x), first.train()(x), atol=0, rtol=0)
    assert sum(p.numel() for p in ClassificationHead(config()).parameters()) == 15
    assert sum(p.numel() for p in ClassificationHead(
        config(d_model=1, num_heads=1, num_classes=1)).parameters()) == 2


def test_classification_head_state_dict_round_trip() -> None:
    cfg = config(num_classes=5)
    original = ClassificationHead(cfg).eval()
    restored = ClassificationHead(cfg).eval()
    state = original.state_dict()
    assert set(state) == {"projection.weight", "projection.bias"}
    assert list(original.buffers()) == []
    restored.load_state_dict(state, strict=True)
    assert all(torch.equal(value, restored.state_dict()[name]) for name, value in state.items())
    x = torch.randn(3, cfg.d_model)
    torch.testing.assert_close(original(x), restored(x))


def test_cross_entropy_matches_stable_scalar_reference() -> None:
    head = ClassificationHead(config(d_model=2, num_classes=3)).double().eval()
    with torch.no_grad():
        head.projection.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [-1., 2.]], dtype=torch.float64))
        head.projection.bias.copy_(torch.tensor([0.5, -1., 2.], dtype=torch.float64))
    x = torch.tensor([[2., -1.], [-3., 4.]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 2], dtype=torch.long)
    logits = head(x)
    losses = []
    for row, label in zip(logits.detach().tolist(), labels.tolist()):
        maximum = max(row)
        logsumexp = maximum + math.log(sum(math.exp(value - maximum) for value in row))
        losses.append(logsumexp - row[label])
    expected_loss = sum(losses) / len(losses)
    loss = nn.CrossEntropyLoss()(logits, labels)
    assert math.isclose(loss.item(), expected_loss, rel_tol=1e-14, abs_tol=1e-14)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_classification_head_dtype_device_and_backward(dtype) -> None:
    head = ClassificationHead(config()).to(dtype=dtype)
    x = torch.randn(2, 4, dtype=dtype, requires_grad=True)
    result = head(x)
    assert result.dtype == dtype and result.shape == (2, 3) and torch.isfinite(result).all()
    result.float().square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert head.to(dtype=torch.float64).projection.weight.dtype == torch.float64


def test_classifier_cpu_autocast() -> None:
    head = ClassificationHead(config()).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = head(torch.randn(2, 4))
    assert result.dtype == torch.bfloat16 and torch.isfinite(result).all()


def test_end_to_end_synthetic_component_integration() -> None:
    cfg = config(dropout=0.)
    embedding = CharacterInputEmbedding(cfg).eval()
    encoder1, encoder2 = TransformerEncoderBlock(cfg).eval(), TransformerEncoderBlock(cfg).eval()
    classifier = ClassificationHead(cfg).eval()
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    mask = ids != cfg.pad_id
    encoded = encoder2(encoder1(embedding(ids, mask), mask), mask)
    pooled = masked_mean_pooling(encoded, mask)
    logits = classifier(pooled)
    labels = torch.tensor([0, 2], dtype=torch.long)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    assert logits.shape == (2, cfg.num_classes) and torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    assert embedding.character_embedding.embedding.weight.grad is not None
    assert torch.count_nonzero(embedding.character_embedding.embedding.weight.grad[cfg.pad_id]) == 0
    for module in (encoder1, encoder2, classifier):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())

    short_ids = torch.tensor([[1, 2, 3]])
    short_mask = torch.ones_like(short_ids, dtype=torch.bool)
    longer_ids = torch.tensor([[1, 2, 3, 0, 0, 0]])
    longer_mask = longer_ids != cfg.pad_id
    with torch.no_grad():
        short = classifier(masked_mean_pooling(
            encoder2(encoder1(embedding(short_ids, short_mask), short_mask), short_mask), short_mask))
        longer = classifier(masked_mean_pooling(
            encoder2(encoder1(embedding(longer_ids, longer_mask), longer_mask), longer_mask), longer_mask))
    torch.testing.assert_close(short, longer, atol=1e-6, rtol=1e-5)
    batch_ids = torch.tensor([[1, 2, 3, 0, 0, 0], [6, 7, 8, 9, 10, 11]])
    batch_mask = batch_ids != cfg.pad_id
    with torch.no_grad():
        batch_encoded = encoder2(encoder1(embedding(batch_ids, batch_mask), batch_mask), batch_mask)
        batch_logits = classifier(masked_mean_pooling(batch_encoded, batch_mask))
    torch.testing.assert_close(short, batch_logits[:1], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("x,error", [
    (None, TypeError), ([], TypeError), (torch.ones(2, 4), ValueError),
    (torch.empty(0, 3, 4), ValueError), (torch.empty(2, 0, 4), ValueError),
    (torch.empty(2, 3, 0), ValueError), (torch.ones(2, 3, 4, dtype=torch.long), TypeError),
    (torch.ones(2, 3, 4, dtype=torch.bool), TypeError),
])
def test_invalid_pooling_inputs(x, error) -> None:
    with pytest.raises(error):
        masked_mean_pooling(x, torch.ones(2, 3, dtype=torch.bool))


@pytest.mark.parametrize("mask,error", [
    (None, TypeError), ([], TypeError), (torch.ones(2, 3), TypeError),
    (torch.ones(2, 3, dtype=torch.long), TypeError),
    (torch.ones(2, 1, 3, dtype=torch.bool), ValueError),
    (torch.ones(1, 3, dtype=torch.bool), ValueError),
    (torch.tensor([[True, True, True], [False, False, False]]), ValueError),
    (torch.empty(2, 3, dtype=torch.bool, device="meta"), ValueError),
])
def test_invalid_pooling_masks(mask, error) -> None:
    with pytest.raises(error):
        masked_mean_pooling(torch.ones(2, 3, 4), mask)


@pytest.mark.parametrize("cls", [ClassificationHead])
def test_invalid_classifier_config(cls) -> None:
    with pytest.raises(TypeError, match="config"):
        cls(None)


@pytest.mark.parametrize("x,error", [
    (None, TypeError), ([], TypeError), (torch.ones(2), ValueError),
    (torch.empty(0, 4), ValueError), (torch.empty(2, 0), ValueError),
    (torch.ones(2, 3), ValueError), (torch.ones(2, 4, dtype=torch.long), TypeError),
    (torch.ones(2, 4, dtype=torch.bool), TypeError),
    (torch.empty(2, 4, device="meta"), ValueError),
])
def test_invalid_classifier_inputs(x, error) -> None:
    with pytest.raises(error):
        ClassificationHead(config())(x)


def test_lazy_exports_and_config_import_without_torch() -> None:
    import language_identification.models as models

    assert all(getattr(models, name) is not None for name in models.__all__)
    assert models.masked_mean_pooling is masked_mean_pooling
    assert models.ClassificationHead is ClassificationHead
    with pytest.raises(AttributeError):
        getattr(models, "CharacterTransformerClassifier")
    result = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); "
         "from language_identification.models import TransformerConfig; "
         "assert 'torch' not in sys.modules", str(Path(__file__).resolve().parents[2] / "src")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("operation", ["pooling", "classifier"])
def test_cuda_forward_backward(operation) -> None:
    if operation == "pooling":
        x = torch.randn(2, 4, 3, device="cuda", requires_grad=True)
        mask = torch.tensor([[True, False, True, True], [False, True, True, False]], device="cuda")
        result = masked_mean_pooling(x, mask)
    else:
        module = ClassificationHead(config()).cuda()
        x = torch.randn(2, 4, device="cuda", requires_grad=True)
        result = module(x)
    result.square().sum().backward()
    assert result.device.type == "cuda" and torch.isfinite(x.grad).all()
