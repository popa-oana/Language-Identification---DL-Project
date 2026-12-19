"""Synthetic-only tests for ONNX E05 preparation and evaluation helpers."""
import numpy as np
import pytest

from language_identification.evaluation.comparison import EvaluationRecord
from language_identification.evaluation.onnx_e05 import (
    CLASSES, benchmark_batches, checked_logits, difference, encode_batch, evaluate_records,
    export_fp32, make_session, onnx_predict, quantize_variant, synthetic_cases, torch_predict, validate_inputs,
)
from language_identification.preprocessing.vocabulary import CharacterVocabulary


@pytest.fixture
def vocabulary():
    return CharacterVocabulary.from_texts(["abcdefghijk", "Caf\u00e9", "\u4e2d\u6587"])


def test_unicode_preprocessing(vocabulary):
    ids, mask = encode_batch(["  Cafe\u0301\t", "\U0001f600", "a" * 511 + "\U0001f600" + "b"], vocabulary)
    assert ids.shape == (3, 512)
    assert ids[0, :4].tolist() == [vocabulary.get_id(c) for c in "Caf\u00e9"]
    assert ids[1, 0] == vocabulary.UNK_ID
    assert ids[2, -1] == vocabulary.UNK_ID
    assert mask.sum(axis=1).tolist() == [4, 1, 512]
    validate_inputs(ids, mask, len(vocabulary))
    with pytest.raises(ValueError):
        encode_batch([" \t "], vocabulary)


@pytest.mark.parametrize("ids,mask", [
    (np.array([[1]], dtype=np.int32), np.array([[True]])),
    (np.array([[1]], dtype=np.int64), np.array([[1]])),
    (np.array([1], dtype=np.int64), np.array([True])),
    (np.array([[0]], dtype=np.int64), np.array([[False]])),
    (np.array([[0, 1]], dtype=np.int64), np.array([[True, True]])),
    (np.array([[99]], dtype=np.int64), np.array([[True]])),
    (np.array([[-1]], dtype=np.int64), np.array([[True]])),
    (np.ones((1, 513), dtype=np.int64), np.ones((1, 513), dtype=bool)),
    (np.ones((0, 2), dtype=np.int64), np.ones((0, 2), dtype=bool)),
])
def test_invalid_contract(ids, mask):
    with pytest.raises(ValueError):
        validate_inputs(ids, mask, 20)


def test_synthetic_cases_are_valid_and_deterministic(vocabulary):
    cases, relations = synthetic_cases(vocabulary)
    again, _ = synthetic_cases(vocabulary)
    assert len(cases) == 20 and len(relations) == 7
    for name, (ids, mask) in cases.items():
        validate_inputs(ids, mask, len(vocabulary))
        assert np.array_equal(ids, again[name][0])
    assert np.array_equal(cases["mixed"][0], cases["permuted"][0][[1, 2, 0]])
    assert np.array_equal(cases["pad_16"][0][0], cases["mixed"][0][0])


def test_numeric_difference_and_stable_tie():
    a = np.array([[1, 1, 0, 0, 0, 0]], dtype=np.float32)
    b = a.copy()
    b[0, 1] = 2
    same = difference(a, a)
    assert same["allclose"] and same["top1_agreement_count"] == 1
    row = difference(a, b)
    assert row["max_abs"] == 1 and not row["allclose"] and row["top1_agreement_count"] == 0
    assert row["top5_set_agreement_count"] == 1
    with pytest.raises(ValueError):
        difference(a, np.full_like(a, np.nan))


def test_metrics_and_latency_with_fake_predictors(vocabulary):
    rows = (EvaluationRecord("train:000001", 0, False, "ab"),
            EvaluationRecord("train:000002", 1, False, "abc"))
    def predict(ids, mask):
        x = np.zeros((len(ids), CLASSES), dtype=np.float32)
        x[:, 0] = 1
        return x
    result = evaluate_records(rows, vocabulary, {"mock": predict}, batch_size=1)
    assert result["metrics"]["mock"]["accuracy"] == .5
    assert result["metrics"]["mock"]["macro_f1"] == pytest.approx((2/3)/CLASSES)
    assert result["predictions"]["mock"] == [0, 0]
    timing = benchmark_batches([encode_batch(["ab", "abc"], vocabulary)], {"mock": predict}, warmups=1, repeats=2)
    assert timing["samples_per_model"] == 4
    assert timing["models"]["mock"]["examples_per_second"] > 0
    with pytest.raises(ValueError):
        evaluate_records([rows[0], rows[0]], vocabulary, {"mock": predict})
    with pytest.raises(ValueError):
        checked_logits(np.zeros((1, CLASSES), dtype=np.float64), 1)


def test_export_quantization_with_synthetic_weights(tmp_path, vocabulary):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import torch
    from language_identification.models.classifier import CharacterTransformerClassifier
    from language_identification.models.config import TransformerConfig
    torch.manual_seed(42)
    config = TransformerConfig(vocab_size=len(vocabulary), num_classes=CLASSES, pad_id=0, max_length=512,
                               d_model=8, num_heads=2, num_layers=1, ff_dim=16, dropout=0.1)
    model = CharacterTransformerClassifier(config).eval()
    path = tmp_path / "fp32.onnx"
    export_fp32(model, path)
    ids, mask = encode_batch(["abc", "\u4e2d\u6587\U0001f600"], vocabulary)
    actual = onnx_predict(make_session(path), ids, mask, len(vocabulary))
    assert difference(torch_predict(model, ids, mask, len(vocabulary)), actual)["allclose"]
    for variant, expected in (("linear", 0), ("linear_embedding", 1)):
        target = tmp_path / f"{variant}.onnx"
        result = quantize_variant(path, target, variant)
        assert len(result["actual_integer_matmuls"]) == 7
        assert len(result["actual_quantized_gathers"]) == expected
        assert onnx_predict(make_session(target), ids, mask, len(vocabulary)).shape == (2, CLASSES)
