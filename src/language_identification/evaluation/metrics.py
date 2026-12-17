"""Model-independent, fixed-label multiclass classification metrics."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np

from language_identification.preprocessing.labels import LanguageLabelEncoder


def _num_classes(value: int) -> int:
    if type(value) is not int:
        raise TypeError("num_classes must be an integer, not a boolean or other type.")
    if value < 1:
        raise ValueError("num_classes must be positive.")
    return value


def _values(value: object, *, ndim: int, name: str) -> list:
    """Read integer arrays without coercing booleans or floating-point values.

    PyTorch is only consulted if already imported by the caller. This keeps
    NumPy and Python metric users independent of the model runtime.
    """
    if isinstance(value, np.ndarray):
        if value.ndim != ndim or value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a {ndim}D integer array.")
        return value.tolist()
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        if value.ndim != ndim or value.layout != torch.strided or value.device.type == "meta":
            raise ValueError(f"{name} must be a {ndim}D strided integer tensor.")
        try:
            torch.iinfo(value.dtype)
        except TypeError as exc:
            raise TypeError(f"{name} must contain integer identifiers or counts.") from exc
        return value.detach().cpu().tolist()
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a Python sequence, NumPy array, or PyTorch tensor.")
    return list(value)


def _integer(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must contain integers, excluding booleans.")
    return int(value)


def _label_ids(value: object, *, num_classes: int, name: str) -> list[int]:
    result = []
    for item in _values(value, ndim=1, name=name):
        label = _integer(item, name=name)
        if not 0 <= label < num_classes:
            raise ValueError(f"{name} contains a class ID outside [0, {num_classes}).")
        result.append(label)
    return result


def compute_confusion_matrix(
    y_true: object, y_pred: object, num_classes: int
) -> np.ndarray:
    """Count true rows and predicted columns in an int64 [C, C] array.

    Empty inputs produce a zero matrix for incremental accumulation. Inputs
    must be one-dimensional integer sequences, arrays, or tensors.
    """
    count = _num_classes(num_classes)
    true = _label_ids(y_true, num_classes=count, name="y_true")
    predicted = _label_ids(y_pred, num_classes=count, name="y_pred")
    if len(true) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length.")
    matrix = np.zeros((count, count), dtype=np.int64)
    if true:
        np.add.at(matrix, (true, predicted), 1)
    return matrix


def _validated_matrix(value: object) -> tuple[tuple[int, ...], ...]:
    rows = _values(value, ndim=2, name="confusion_matrix")
    if not rows:
        raise ValueError("confusion_matrix must be a nonempty square matrix.")
    count = len(rows)
    matrix = []
    for row in rows:
        values = _values(row, ndim=1, name="confusion_matrix row")
        if len(values) != count:
            raise ValueError("confusion_matrix must be square.")
        integers = tuple(_integer(item, name="confusion_matrix") for item in values)
        if any(item < 0 for item in integers):
            raise ValueError("confusion_matrix counts must be nonnegative.")
        matrix.append(integers)
    if sum(map(sum, matrix)) > np.iinfo(np.int64).max:
        raise ValueError("confusion_matrix total exceeds the int64 count range.")
    return tuple(matrix)


@dataclass(frozen=True, slots=True)
class PerClassMetrics:
    """Counts and scores for one class in the fixed label mapping."""

    class_id: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Immutable scores and counts for the complete fixed set of classes.

    The matrix and per-class entries are tuples, independent of input arrays.
    """

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    total_support: int
    per_class: tuple[PerClassMetrics, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict:
        """Return a detached, JSON-compatible representation."""
        return {
            "accuracy": self.accuracy, "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall, "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1, "total_support": self.total_support,
            "per_class": [asdict(item) for item in self.per_class],
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
        }


def _divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def compute_classification_metrics_from_confusion_matrix(
    confusion_matrix: object,
) -> ClassificationMetrics:
    """Compute global metrics from aggregated counts, with zero_division=0.

    All classes, including those with zero support, enter the macro means.
    A completely empty partition has no defined aggregate scores and raises.
    """
    matrix = _validated_matrix(confusion_matrix)
    count = len(matrix)
    supports = [sum(row) for row in matrix]
    total = sum(supports)
    if not total:
        raise ValueError("Classification metrics require at least one observation.")
    predicted_counts = [sum(row[column] for row in matrix) for column in range(count)]
    per_class = []
    for index in range(count):
        tp = matrix[index][index]
        fp = predicted_counts[index] - tp
        fn = supports[index] - tp
        per_class.append(PerClassMetrics(
            class_id=index, true_positives=tp, false_positives=fp, false_negatives=fn,
            precision=_divide(tp, tp + fp), recall=_divide(tp, tp + fn),
            f1=_divide(2 * tp, 2 * tp + fp + fn), support=supports[index],
        ))
    return ClassificationMetrics(
        accuracy=sum(item.true_positives for item in per_class) / total,
        macro_precision=math.fsum(item.precision for item in per_class) / count,
        macro_recall=math.fsum(item.recall for item in per_class) / count,
        macro_f1=math.fsum(item.f1 for item in per_class) / count,
        weighted_f1=math.fsum(item.f1 * item.support for item in per_class) / total,
        total_support=total, per_class=tuple(per_class), confusion_matrix=matrix,
    )


def compute_classification_metrics(
    y_true: object, y_pred: object, num_classes: int
) -> ClassificationMetrics:
    """Compute partition metrics using the same formulas as incremental counts."""
    return compute_classification_metrics_from_confusion_matrix(
        compute_confusion_matrix(y_true, y_pred, num_classes)
    )


@dataclass(frozen=True, slots=True)
class MajorityBaseline:
    """A constant classifier fitted using only the supplied training labels."""

    class_id: int
    language_code: str
    num_classes: int

    def predict(self, count: int) -> tuple[int, ...]:
        """Return one fixed class ID per observation."""
        if type(count) is not int:
            raise TypeError("count must be an integer.")
        if count < 0:
            raise ValueError("count must be nonnegative.")
        return (self.class_id,) * count

    def evaluate(self, y_true: object) -> ClassificationMetrics:
        """Score the fixed classifier on a separate partition."""
        true = _label_ids(y_true, num_classes=self.num_classes, name="y_true")
        return compute_classification_metrics(true, self.predict(len(true)), self.num_classes)


def compute_majority_baseline(
    training_labels: object, label_encoder: LanguageLabelEncoder
) -> MajorityBaseline:
    """Fit the majority class on effective training IDs, breaking ties by code."""
    if not isinstance(label_encoder, LanguageLabelEncoder):
        raise TypeError("label_encoder must be a LanguageLabelEncoder.")
    count = label_encoder.num_classes
    codes = tuple(label_encoder.get_label(index) for index in range(count))
    if len(set(codes)) != count or any(
        label_encoder.get_id(code) != index for index, code in enumerate(codes)
    ):
        raise ValueError("label_encoder must provide a consistent bidirectional mapping.")
    true = _label_ids(training_labels, num_classes=count, name="training_labels")
    if not true:
        raise ValueError("The majority baseline requires nonempty training labels.")
    frequencies = [0] * count
    for label in true:
        frequencies[label] += 1
    maximum = max(frequencies)
    selected = min((i for i, frequency in enumerate(frequencies) if frequency == maximum),
                   key=lambda index: codes[index])
    return MajorityBaseline(selected, codes[selected], count)
