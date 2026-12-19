"""Align paired predictions and summarize fixed-label classification results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from language_identification.evaluation.metrics import ClassificationMetrics, compute_classification_metrics


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """One source record with a shared input and its fixed label and overlap flag."""

    sample_id: str
    true_label_id: int
    overlaps_official_training: bool
    text: str


@dataclass(frozen=True, slots=True)
class LabelPrediction:
    """A prediction associated with a source ID and the original true label."""

    sample_id: str
    true_label_id: int
    predicted_label_id: int


@dataclass(frozen=True, slots=True)
class PairedPrediction:
    """Aligned predictions and input lengths in source order."""

    sample_id: str
    true_label_id: int
    transformer_label_id: int
    fasttext_label_id: int
    overlaps_official_training: bool
    normalized_length: int
    effective_length: int


def align_predictions(records: Sequence[EvaluationRecord], transformer: Sequence[LabelPrediction],
                      fasttext: Sequence[LabelPrediction], num_classes: int) -> tuple[PairedPrediction, ...]:
    """Validate complete membership and restore source order before scoring."""
    from language_identification.evaluation.inputs import prepare_input

    if type(num_classes) is not int or num_classes < 1 or not records:
        raise ValueError("A positive class count and nonempty records are required.")

    def label(value: int) -> None:
        if type(value) is not int or not 0 <= value < num_classes:
            raise ValueError("Label ID is outside the fixed class range.")

    expected = {}
    for row in records:
        if not isinstance(row.sample_id, str) or not row.sample_id or row.sample_id in expected:
            raise ValueError("Source IDs must be nonempty and unique.")
        if type(row.overlaps_official_training) is not bool:
            raise ValueError("Overlap flags must be Boolean.")
        label(row.true_label_id)
        expected[row.sample_id] = row

    def index(rows: Sequence[LabelPrediction]) -> dict[str, int]:
        result = {}
        for row in rows:
            if row.sample_id not in expected or row.sample_id in result:
                raise ValueError("Unknown or duplicate prediction ID.")
            label(row.true_label_id)
            label(row.predicted_label_id)
            if row.true_label_id != expected[row.sample_id].true_label_id:
                raise ValueError("Prediction true label does not match the source.")
            result[row.sample_id] = row.predicted_label_id
        if result.keys() != expected.keys():
            raise ValueError("Missing predictions.")
        return result

    a, b = index(transformer), index(fasttext)
    paired = []
    for row in records:
        prepared = prepare_input(row.text)
        paired.append(PairedPrediction(row.sample_id, row.true_label_id, a[row.sample_id], b[row.sample_id],
                                       row.overlaps_official_training, prepared.normalized_length,
                                       prepared.effective_length))
    return tuple(paired)


def scope_rows(rows: Sequence[PairedPrediction], scope: str) -> tuple[PairedPrediction, ...]:
    """Derive the non-overlap view from the same paired predictions."""
    if scope not in ("official", "non_overlap"):
        raise ValueError("Unknown evaluation scope.")
    result = tuple(r for r in rows if scope == "official" or not r.overlaps_official_training)
    if not result:
        raise ValueError("Evaluation scope must be nonempty.")
    return result


def score_pairs(rows: Sequence[PairedPrediction], num_classes: int) -> tuple[ClassificationMetrics, ClassificationMetrics]:
    """Calculate both models' scores over the same ordered observations."""
    true = [r.true_label_id for r in rows]
    return (compute_classification_metrics(true, [r.transformer_label_id for r in rows], num_classes),
            compute_classification_metrics(true, [r.fasttext_label_id for r in rows], num_classes))


def top_confusions(metrics: ClassificationMetrics, labels: Sequence[str], *, unordered: bool = False,
                   limit: int = 20) -> list[dict]:
    """Rank nonzero off-diagonal counts with deterministic language-code ties."""
    matrix = metrics.confusion_matrix
    if len(labels) != len(matrix) or len(set(labels)) != len(labels) or type(limit) is not int or limit < 1:
        raise ValueError("Invalid labels or limit.")
    pairs = []
    for i, first in enumerate(labels):
        for j, second in enumerate(labels):
            if i == j or (unordered and first >= second):
                continue
            count = matrix[i][j] + (matrix[j][i] if unordered else 0)
            if count:
                pairs.append({"first_language": first, "second_language": second, "count": count})
    return sorted(pairs, key=lambda x: (-x["count"], x["first_language"], x["second_language"]))[:limit]
