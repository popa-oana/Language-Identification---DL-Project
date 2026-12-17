"""Tests for fixed-label classification metrics and the majority baseline."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from language_identification.evaluation import (
    compute_classification_metrics,
    compute_classification_metrics_from_confusion_matrix,
    compute_confusion_matrix,
    compute_majority_baseline,
)
from language_identification.preprocessing import LanguageLabelEncoder


def test_manual_multiclass_metrics_include_absent_classes():
    true = [0, 0, 0, 1, 1, 2]
    predicted = [0, 1, 0, 1, 2, 1]
    matrix = compute_confusion_matrix(true, predicted, 4)
    np.testing.assert_array_equal(matrix, [[2, 1, 0, 0], [0, 1, 1, 0],
                                          [0, 1, 0, 0], [0, 0, 0, 0]])
    assert matrix.dtype == np.int64
    result = compute_classification_metrics(true, predicted, 4)
    assert result == compute_classification_metrics_from_confusion_matrix(matrix)
    assert result.total_support == 6
    assert result.accuracy == 0.5
    assert result.macro_precision == pytest.approx(1 / 3)
    assert result.macro_recall == pytest.approx(7 / 24)
    assert result.macro_f1 == pytest.approx(0.3)
    assert result.weighted_f1 == pytest.approx(8 / 15)
    assert [(p.true_positives, p.false_positives, p.false_negatives, p.support)
            for p in result.per_class] == [(2, 0, 1, 3), (1, 2, 1, 2), (0, 1, 1, 1), (0, 0, 0, 0)]
    assert [p.precision for p in result.per_class] == pytest.approx([1, 1 / 3, 0, 0])
    assert [p.recall for p in result.per_class] == pytest.approx([2 / 3, 1 / 2, 0, 0])
    assert [p.f1 for p in result.per_class] == pytest.approx([0.8, 0.4, 0, 0])
    harmonic_of_macros = 2 * result.macro_precision * result.macro_recall / (
        result.macro_precision + result.macro_recall
    )
    assert result.macro_f1 != pytest.approx(harmonic_of_macros)


@pytest.mark.parametrize(("true", "predicted", "classes", "accuracy", "macro_f1"), [
    ([0, 1], [0, 1], 2, 1, 1),
    ([0, 1], [1, 0], 2, 0, 0),
    ([1], [1], 3, 1, 1 / 3),
    ([0, 0, 0, 0, 1], [0, 0, 0, 1, 1], 2, 4 / 5, (6 / 7 + 2 / 3) / 2),
    ([2, 2], [0, 0], 3, 0, 0),
])
def test_manual_edge_cases(true, predicted, classes, accuracy, macro_f1):
    result = compute_classification_metrics(true, predicted, classes)
    assert result.accuracy == pytest.approx(accuracy)
    assert result.macro_f1 == pytest.approx(macro_f1)
    assert len(result.per_class) == classes
    assert sum(p.support for p in result.per_class) == len(true)


@pytest.mark.parametrize(("classes", "size", "seed"), [
    (1, 1, 0), (2, 17, 42), (5, 3, 0), (7, 101, 42), (4, 89, 2026),
])
def test_matches_independent_sklearn_reference(classes, size, seed):
    rng = np.random.default_rng(seed)
    true = rng.integers(0, classes, size=size)
    predicted = rng.integers(0, classes, size=size)
    labels = list(range(classes))
    result = compute_classification_metrics(true, predicted, classes)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="A single label was found.*", category=UserWarning)
        reference = confusion_matrix(true, predicted, labels=labels)
    np.testing.assert_array_equal(result.confusion_matrix, reference)
    assert result.accuracy == pytest.approx(accuracy_score(true, predicted))
    assert result.macro_precision == pytest.approx(
        precision_score(true, predicted, labels=labels, average="macro", zero_division=0))
    assert result.macro_recall == pytest.approx(
        recall_score(true, predicted, labels=labels, average="macro", zero_division=0))
    assert result.macro_f1 == pytest.approx(
        f1_score(true, predicted, labels=labels, average="macro", zero_division=0))
    assert result.weighted_f1 == pytest.approx(
        f1_score(true, predicted, labels=labels, average="weighted", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        true, predicted, labels=labels, average=None, zero_division=0)
    for i, item in enumerate(result.per_class):
        assert item.class_id == i
        assert (item.precision, item.recall, item.f1) == pytest.approx((precision[i], recall[i], f1[i]))
        assert item.support == support[i]


def test_incremental_counts_equal_global_metrics_and_batch_mean_is_wrong():
    true, predicted = [0, 0, 1, 1, 1], [0, 0, 0, 0, 1]
    batches = [compute_confusion_matrix(true[:2], predicted[:2], 2),
               compute_confusion_matrix(true[2:], predicted[2:], 2)]
    aggregate = sum(batches, start=np.zeros((2, 2), dtype=np.int64))
    np.testing.assert_array_equal(aggregate, compute_confusion_matrix(true, predicted, 2))
    global_result = compute_classification_metrics_from_confusion_matrix(aggregate)
    assert global_result == compute_classification_metrics(true, predicted, 2)
    batch_mean = sum(compute_classification_metrics_from_confusion_matrix(b).macro_f1 for b in batches) / 2
    assert global_result.macro_f1 != pytest.approx(batch_mean)
    assert global_result.macro_f1 != pytest.approx(
        (2 * compute_classification_metrics_from_confusion_matrix(batches[0]).macro_f1
         + 3 * compute_classification_metrics_from_confusion_matrix(batches[1]).macro_f1) / 5)


@pytest.mark.parametrize("kind", ["list", "tuple", "numpy", "torch", "range"])
def test_supported_integer_representations(kind):
    values = {"list": [0, 1], "tuple": (0, 1), "numpy": np.array([0, 1], dtype=np.uint32),
              "torch": torch.tensor([0, 1], dtype=torch.int64), "range": range(2)}[kind]
    np.testing.assert_array_equal(compute_confusion_matrix(values, values, 2), [[1, 0], [0, 1]])


@pytest.mark.parametrize("values", [
    [True, 1], [np.bool_(False)], [0.0], [0.5], [float("nan")], [float("inf")],
    [-1], [2], [[0]], "01", b"01", None, np.array([0.0]), np.array([True]),
    np.array([[0]]), np.array([0], dtype=object), torch.tensor([0.0]),
    torch.tensor([True]), torch.tensor([[0]]), torch.tensor(0),
])
def test_invalid_label_inputs_are_rejected(values):
    with pytest.raises((ValueError, TypeError)):
        compute_confusion_matrix(values, [0], 2)
    with pytest.raises((ValueError, TypeError)):
        compute_confusion_matrix([0], values, 2)


@pytest.mark.parametrize("classes", [0, -1, True, 2.0, "2", None])
def test_invalid_class_counts(classes):
    with pytest.raises((TypeError, ValueError)):
        compute_confusion_matrix([], [], classes)


def test_empty_and_mismatched_labels():
    np.testing.assert_array_equal(compute_confusion_matrix([], [], 3), np.zeros((3, 3), dtype=np.int64))
    with pytest.raises(ValueError, match="same length"):
        compute_confusion_matrix([0], [], 2)
    with pytest.raises(ValueError, match="at least one"):
        compute_classification_metrics([], [], 2)
    with pytest.raises(ValueError, match="at least one"):
        compute_classification_metrics_from_confusion_matrix([[0, 0], [0, 0]])


@pytest.mark.parametrize("matrix", [
    [], [[]], [[1, 2]], [[1], [2]], [[-1]], [[True]], [[1.0]], [[0.5]],
    [[float("nan")]], [[float("inf")]], [1], [[[1]]], "1",
    np.array([1]), np.zeros((2, 3), dtype=int), np.array([[True]]),
    np.array([[1.0]]), torch.tensor([[1.0]]), torch.tensor([1]),
    [[2**63]], [[2**62, 2**62], [0, 0]],
])
def test_invalid_confusion_matrices(matrix):
    with pytest.raises((TypeError, ValueError)):
        compute_classification_metrics_from_confusion_matrix(matrix)


def test_results_are_immutable_and_detached_from_inputs_and_json():
    matrix = np.array([[2, 1], [0, 3]], dtype=np.int64)
    result = compute_classification_metrics_from_confusion_matrix(matrix)
    matrix[0, 0] = 100
    assert result.confusion_matrix == ((2, 1), (0, 3))
    with pytest.raises(FrozenInstanceError):
        result.accuracy = 0
    with pytest.raises(FrozenInstanceError):
        result.per_class[0].support = 0
    payload = result.to_dict()
    payload["confusion_matrix"][0][0] = 999
    assert result.confusion_matrix[0][0] == 2
    assert json.loads(json.dumps(result.to_dict()))["total_support"] == 6
    assert compute_classification_metrics_from_confusion_matrix(torch.tensor([[2, 1], [0, 3]])) == result


def test_majority_is_fitted_only_on_training_and_evaluated_with_shared_metrics():
    encoder = LanguageLabelEncoder.from_labels(["fra", "eng", "nan"])
    baseline = compute_majority_baseline([1, 1, 1, 0], encoder)
    assert (baseline.class_id, baseline.language_code, baseline.num_classes) == (1, "fra", 3)
    assert baseline.predict(3) == (1, 1, 1)
    assert baseline.evaluate([0, 0, 0]) == compute_classification_metrics([0, 0, 0], [1, 1, 1], 3)
    assert baseline.evaluate([2, 2]).accuracy == 0
    assert baseline.class_id == 1
    assert baseline.predict(0) == ()


def test_majority_ties_use_language_codes_and_check_mapping():
    class ReverseEncoder(LanguageLabelEncoder):
        def get_label(self, class_id):
            return self.id_to_label[2 - class_id]

        def get_id(self, label):
            return 2 - self.id_to_label.index(label)

    encoder = ReverseEncoder.from_labels(["eng", "fra", "nan"])
    baseline = compute_majority_baseline([0, 2, 0, 2], encoder)
    assert (baseline.class_id, baseline.language_code) == (2, "eng")

    class BrokenEncoder(LanguageLabelEncoder):
        def get_id(self, label):
            return 0

    with pytest.raises(ValueError, match="bidirectional"):
        compute_majority_baseline([0], BrokenEncoder.from_labels(["eng", "fra"]))


@pytest.mark.parametrize("labels", [[], [-1], [2], [True], [1.5]])
def test_majority_rejects_invalid_training_labels(labels):
    with pytest.raises((TypeError, ValueError)):
        compute_majority_baseline(labels, LanguageLabelEncoder.from_labels(["eng", "fra"]))


def test_majority_rejects_invalid_encoder_and_evaluation():
    with pytest.raises(TypeError):
        compute_majority_baseline([0], None)
    baseline = compute_majority_baseline([0], LanguageLabelEncoder.from_labels(["eng"]))
    for count in (-1, True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            baseline.predict(count)
    with pytest.raises(ValueError):
        baseline.evaluate([])
    with pytest.raises(ValueError):
        baseline.evaluate([1])


def test_metrics_import_does_not_import_torch():
    source = Path(__file__).resolve().parents[2] / "src"
    script = ("import sys; sys.path.insert(0, sys.argv[1]); "
              "from language_identification.evaluation import compute_classification_metrics; "
              "assert compute_classification_metrics([0], [0], 1).accuracy == 1; "
              "assert 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(source)], check=True, timeout=30)
