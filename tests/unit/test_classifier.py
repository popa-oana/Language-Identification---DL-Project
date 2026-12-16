"""Tests for masked mean pooling and the linear classification head."""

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
    CharacterInputEmbedding,
    CharacterTransformerClassifier,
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

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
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
                torch.random.default_generator.manual_seed(29)
                first = ClassificationHead(cfg)
                torch.random.default_generator.manual_seed(29)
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


def test_pooling_rejects_all_padding_batch() -> None:
    values = torch.ones(2, 3, 4)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one"):
        masked_mean_pooling(values, mask)


def test_classification_head_singleton_forward_backward() -> None:
    with torch.random.fork_rng(devices=[]):
        head = ClassificationHead(config(d_model=1, num_heads=1, num_classes=1)).double()
    with torch.no_grad():
        head.projection.weight.fill_(2.0)
        head.projection.bias.fill_(-0.5)
    x = torch.tensor([[-2.0], [3.0]], dtype=torch.float64, requires_grad=True)
    logits = head(x)
    assert logits.shape == (2, 1)
    torch.testing.assert_close(logits, torch.tensor([[-4.5], [5.5]], dtype=x.dtype), atol=0, rtol=0)
    upstream = torch.tensor([[3.0], [-2.0]], dtype=x.dtype)
    (logits * upstream).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[6.0], [-4.0]], dtype=x.dtype), atol=0, rtol=0)
    torch.testing.assert_close(head.projection.weight.grad, torch.tensor([[-12.0]], dtype=x.dtype), atol=0, rtol=0)
    torch.testing.assert_close(head.projection.bias.grad, torch.tensor([1.0], dtype=x.dtype), atol=0, rtol=0)


def test_classification_head_rejects_mismatched_dtype_outside_autocast() -> None:
    with torch.random.fork_rng(devices=[]):
        head = ClassificationHead(config()).float()
    with torch.autocast("cpu", enabled=False), pytest.raises(RuntimeError):
        head(torch.ones(2, 4, dtype=torch.float64))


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
    assert models.CharacterTransformerClassifier is CharacterTransformerClassifier
    with pytest.raises(AttributeError):
        getattr(models, "UnknownTransformerComponent")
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
        with torch.no_grad():
            module.projection.weight.fill_(0.25)
            module.projection.bias.fill_(0.5)
        x = torch.ones(2, 4, device="cuda", requires_grad=True)
        result = module(x)
    result.square().sum().backward()
    assert result.device.type == "cuda" and x.grad is not None
    assert x.grad.device == x.device and torch.isfinite(x.grad).all()
    if operation == "pooling":
        assert torch.count_nonzero(x.grad[~mask]) == 0
    else:
        for parameter in (module.projection.weight, module.projection.bias):
            assert parameter.grad is not None and parameter.grad.device == x.device
            assert parameter.grad.shape == parameter.shape
            assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(module.projection.weight.grad) > 0


PROFILES = [
    ("tiny", 679, 20, 43_456, 33_472, 1_300, 78_228),
    ("small", 679, 20, 86_912, 264_960, 2_580, 354_452),
    ("medium", 679, 20, 173_824, 2_108_416, 5_140, 2_287_380),
    ("tiny", 10_363, 235, 663_232, 33_472, 15_275, 711_979),
    ("small", 10_363, 235, 1_326_464, 264_960, 30_315, 1_621_739),
    ("medium", 10_363, 235, 2_652_928, 2_108_416, 60_395, 4_821_739),
]


@pytest.mark.parametrize(("profile", "vocab", "classes", "embedding_count", "stack_count",
                          "head_count", "total_count"), PROFILES)
def test_complete_model_parameters_and_backward(
    profile, vocab, classes, embedding_count, stack_count, head_count, total_count
) -> None:
    cfg = getattr(TransformerConfig, profile)(vocab, classes)
    model = CharacterTransformerClassifier(cfg).eval()
    count = lambda module: sum(p.numel() for p in module.parameters())
    d, f = cfg.d_model, cfg.ff_dim
    block_count = 4 * d**2 + 2 * d * f + 9 * d + f
    assert len(model.encoder_blocks) == cfg.num_layers
    assert count(model.input_embedding) == embedding_count == vocab * d
    assert all(count(block) == block_count for block in model.encoder_blocks)
    assert count(model.encoder_blocks) == stack_count == cfg.num_layers * block_count
    assert count(model.classification_head) == head_count == classes * (d + 1)
    assert count(model) == total_count == embedding_count + stack_count + head_count
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == total_count
    buffers = list(model.buffers())
    assert len(buffers) == 1 and buffers[0].shape == (1, cfg.max_length, d)
    assert not buffers[0].requires_grad
    pointers = [{p.data_ptr() for p in block.parameters()} for block in model.encoder_blocks]
    assert sum(map(len, pointers)) == len(set().union(*pointers))
    ids = torch.tensor([[2, 1, 3, 0], [4, 5, 0, 0]])
    mask = ids != cfg.pad_id
    labels = torch.tensor([0, classes - 1], dtype=torch.long)
    logits = model(ids, mask)
    assert logits.shape == (2, classes) and torch.isfinite(logits).all()
    loss = nn.CrossEntropyLoss()(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    weights = model.input_embedding.character_embedding.embedding.weight
    assert torch.count_nonzero(weights.grad[cfg.pad_id]) == 0
    assert torch.count_nonzero(weights[cfg.pad_id]) == 0


def test_complete_model_composition_and_execution_order() -> None:
    cfg = config(d_model=7, num_heads=1, ff_dim=9, num_layers=3)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(81)
        model = CharacterTransformerClassifier(cfg).double().eval()
    ids = torch.tensor([[2, 1, 0, 3], [4, 5, 6, 0]])
    mask = ids != cfg.pad_id
    events = []
    handles = []
    for index, block in enumerate(model.encoder_blocks):
        def capture(module, args, index=index):
            events.append(index)
            assert args[1] is mask
        handles.append(block.register_forward_pre_hook(capture))
    try:
        actual = model(ids, mask)
    finally:
        for handle in handles:
            handle.remove()
    assert events == [0, 1, 2]
    x = model.input_embedding(ids, mask)
    for block in model.encoder_blocks:
        x = block(x, mask)
    pooled = torch.stack([x[row, mask[row]].mean(dim=0) for row in range(ids.shape[0])])
    expected = F.linear(pooled, model.classification_head.projection.weight,
                        model.classification_head.projection.bias)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    print(f"composition max_abs={float((actual - expected).detach().abs().max()):.9g}")
    wrong = model.input_embedding(ids, mask)
    for block in reversed(model.encoder_blocks):
        wrong = block(wrong, mask)
    assert not torch.allclose(actual, model.classification_head(masked_mean_pooling(wrong, mask)))


@pytest.mark.parametrize(("d", "heads", "ff", "layers", "classes", "length"), [
    (1, 1, 1, 1, 1, 1), (3, 1, 7, 1, 2, 6), (9, 3, 4, 3, 5, 4),
])
def test_custom_model_configurations(d, heads, ff, layers, classes, length) -> None:
    cfg = config(d_model=d, num_heads=heads, ff_dim=ff, num_layers=layers,
                 num_classes=classes, pad_id=7)
    model = CharacterTransformerClassifier(cfg).eval()
    ids = torch.full((2, length), 7, dtype=torch.long)
    ids[:, 0] = 1  # UNK is a valid token.
    if length > 2:
        ids[1, 2] = 2
    mask = ids != cfg.pad_id
    logits = model(ids, mask)
    assert logits.shape == (2, classes) and torch.isfinite(logits).all()
    logits.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.count_nonzero(model.input_embedding.character_embedding.embedding.weight.grad[7]) == 0


@pytest.mark.parametrize(("profile", "vocab", "classes", "embedding_count", "stack_count",
                          "head_count", "total_count"), PROFILES)
def test_model_padding_invariance_at_max_length(
    profile, vocab, classes, embedding_count, stack_count, head_count, total_count
) -> None:
    cfg = getattr(TransformerConfig, profile)(vocab, classes, max_length=512)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = CharacterTransformerClassifier(cfg).eval()
    short_ids = torch.tensor([[2, 1, 3]])
    padded_ids = F.pad(short_ids, (0, 509), value=cfg.pad_id)
    batch_ids = torch.tensor([[2, 1, 3, 0, 0, 0, 0], [4, 5, 6, 7, 8, 9, 10]])
    pad_checks = []
    def check_padding(module, args, output):
        mask = args[1]
        assert torch.count_nonzero(output[~mask]) == 0
        pad_checks.append(True)
    handles = [module.register_forward_hook(check_padding)
               for module in (model.input_embedding, *model.encoder_blocks)]
    try:
        with torch.no_grad():
            short = model(short_ids, short_ids != cfg.pad_id)
            padded = model(padded_ids, padded_ids != cfg.pad_id)
            batched = model(batch_ids, batch_ids != cfg.pad_id)[:1]
    finally:
        for handle in handles:
            handle.remove()
    assert len(pad_checks) == 3 * (1 + cfg.num_layers)
    torch.testing.assert_close(short, padded, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(short, batched, atol=2e-6, rtol=2e-5)
    print(f"{profile} V={vocab}: right={float((short-padded).abs().max()):.9g}, "
          f"batch={float((short-batched).abs().max()):.9g}")


def test_compact_model_mixed_lengths_at_512_tokens() -> None:
    cfg = config(max_length=512, d_model=8, num_heads=2, num_layers=1, ff_dim=12)
    short_ids = torch.tensor([[2, 1, 3]], dtype=torch.long)
    padded = F.pad(short_ids, (0, 509), value=cfg.pad_id)
    long_ids = (torch.arange(512, dtype=torch.long) % (cfg.vocab_size - 1) + 1).unsqueeze(0)
    ids = torch.cat((padded, long_ids), dim=0)
    mask = ids != cfg.pad_id
    assert ids.shape == mask.shape == (2, 512)
    assert mask.sum(dim=1).tolist() == [3, 512]
    assert mask.dtype == torch.bool and ids.dtype == torch.long
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(512)
        model = CharacterTransformerClassifier(cfg).eval()
    with torch.inference_mode():
        logits = model(ids, mask)
        short_logits = model(short_ids, short_ids != cfg.pad_id)
        long_logits = model(long_ids, long_ids != cfg.pad_id)
    assert logits.shape == (2, cfg.num_classes) and torch.isfinite(logits).all()
    torch.testing.assert_close(logits[:1], short_logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(logits[1:], long_logits, atol=2e-6, rtol=2e-5)


def test_model_training_evaluation_and_reproducibility() -> None:
    cfg = config(d_model=8, num_heads=2, ff_dim=13, dropout=0.5)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        first = CharacterTransformerClassifier(cfg)
        torch.random.default_generator.manual_seed(19)
        second = CharacterTransformerClassifier(cfg)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    ids = torch.tensor([[2, 3, 1, 0], [4, 5, 6, 7]])
    mask = ids != cfg.pad_id
    before = {name: p.detach().clone() for name, p in first.named_parameters()}
    first.train()
    assert all(module.training for module in first.modules())
    rng_before = torch.random.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(32)
        train_a = first(ids, mask)
        torch.random.default_generator.manual_seed(32)
        train_b = first(ids, mask)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    torch.testing.assert_close(train_a, train_b, atol=0, rtol=0)
    first.eval()
    assert all(not module.training for module in first.modules())
    with torch.no_grad():
        torch.testing.assert_close(first(ids, mask), first(ids, mask), atol=0, rtol=0)
    assert all(torch.equal(p, before[name]) for name, p in first.named_parameters())
    with torch.random.fork_rng(devices=[]):
        no_dropout = CharacterTransformerClassifier(config(dropout=0.))
    with torch.no_grad():
        torch.testing.assert_close(no_dropout.train()(ids, mask), no_dropout.eval()(ids, mask), atol=0, rtol=0)


def test_complete_model_state_dict_and_json_config() -> None:
    cfg = config()
    model = CharacterTransformerClassifier(cfg).eval()
    state = model.state_dict()
    assert "input_embedding.character_embedding.embedding.weight" in state
    assert all(any(name.startswith(f"encoder_blocks.{i}.") for name in state)
               for i in range(cfg.num_layers))
    assert set(name for name in state if name.startswith("classification_head.")) == {
        "classification_head.projection.weight", "classification_head.projection.bias"
    }
    assert not any("positional_encoding" in name or "weights" in name for name in state)
    assert set(state) == set(dict(model.named_parameters()))
    restored = CharacterTransformerClassifier(TransformerConfig.from_json(cfg.to_json())).eval()
    restored.load_state_dict(state, strict=True)
    assert all(torch.equal(p, restored.state_dict()[name]) for name, p in state.items())
    assert torch.equal(model.input_embedding.positional_encoding.positional_encoding,
                       restored.input_embedding.positional_encoding.positional_encoding)
    pointers = [{p.data_ptr() for p in block.parameters()} for block in restored.encoder_blocks]
    assert sum(map(len, pointers)) == len(set().union(*pointers))
    ids = torch.tensor([[2, 1, 0], [3, 0, 4]])
    mask = ids != cfg.pad_id
    with torch.no_grad():
        torch.testing.assert_close(model(ids, mask), restored(ids, mask), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_complete_model_cpu_dtype_backward(dtype) -> None:
    model = CharacterTransformerClassifier(config()).to(dtype=dtype).eval()
    ids = torch.tensor([[2, 1, 0], [3, 4, 5]], dtype=torch.long)
    mask = ids != 0
    logits = model(ids, mask)
    assert logits.dtype == dtype and torch.isfinite(logits).all()
    nn.CrossEntropyLoss()(logits, torch.tensor([0, 2])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert ids.dtype == torch.long and mask.dtype == torch.bool


def test_complete_model_cpu_autocast() -> None:
    model = CharacterTransformerClassifier(config()).eval()
    ids = torch.tensor([[2, 1, 0], [3, 4, 5]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(ids, ids != 0)
        loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 2]))
    assert logits.dtype == torch.bfloat16 and loss.dtype == torch.float32
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_complete_model_invalid_config() -> None:
    with pytest.raises(TypeError, match="config"):
        CharacterTransformerClassifier(None)


@pytest.mark.parametrize(("ids", "mask", "error"), [
    (None, None, TypeError),
    (torch.ones(2, dtype=torch.long), None, ValueError),
    (torch.empty(0, 2, dtype=torch.long), None, ValueError),
    (torch.empty(1, 0, dtype=torch.long), None, ValueError),
    (torch.ones(1, 2), None, TypeError),
    (torch.tensor([[-1, 2]]), None, ValueError),
    (torch.tensor([[12, 2]]), None, ValueError),
    (torch.ones(1, 7, dtype=torch.long), None, ValueError),
    (torch.tensor([[2, 0]]), None, TypeError),
    (torch.tensor([[2, 0]]), torch.tensor([[1, 0]]), TypeError),
    (torch.tensor([[2, 0]]), torch.ones(1, 3, dtype=torch.bool), ValueError),
    (torch.tensor([[2, 0]]), torch.ones(1, 2, dtype=torch.bool, device="meta"), ValueError),
    (torch.ones(1, 2, dtype=torch.long, device="meta"), None, ValueError),
    (torch.tensor([[2, 0]]), torch.tensor([[True, True]]), ValueError),
    (torch.tensor([[0, 0]]), torch.tensor([[False, False]]), ValueError),
    (torch.tensor([[2, 0], [0, 0]]), torch.tensor([[True, False], [False, False]]), ValueError),
])
def test_complete_model_invalid_inputs(ids, mask, error) -> None:
    with pytest.raises(error):
        CharacterTransformerClassifier(config())(ids, mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_complete_model_cuda_backward() -> None:
    model = CharacterTransformerClassifier(config()).cuda()
    ids = torch.tensor([[2, 1, 0], [3, 4, 5]], device="cuda")
    logits = model(ids, ids != 0)
    assert logits.device == ids.device and torch.isfinite(logits).all()
    loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 2], device="cuda"))
    loss.backward()
    assert loss.device == ids.device and torch.isfinite(loss)
    assert all(p.grad is not None and p.grad.device == ids.device and torch.isfinite(p.grad).all()
               for p in model.parameters())
    for parameter in model.classification_head.parameters():
        assert parameter.grad.shape == parameter.shape
    assert torch.count_nonzero(model.classification_head.projection.bias.grad) > 0
    embedding_gradient = model.input_embedding.character_embedding.embedding.weight.grad
    assert torch.count_nonzero(embedding_gradient[model.config.pad_id]) == 0
