"""Classification metrics and prediction collection."""

from language_identification.evaluation.metrics import (
    ClassificationMetrics,
    MajorityBaseline,
    PerClassMetrics,
    compute_classification_metrics,
    compute_classification_metrics_from_confusion_matrix,
    compute_confusion_matrix,
    compute_majority_baseline,
)

__all__ = [
    "ClassificationMetrics",
    "MajorityBaseline",
    "PerClassMetrics",
    "compute_classification_metrics",
    "compute_classification_metrics_from_confusion_matrix",
    "compute_confusion_matrix",
    "compute_majority_baseline",
    "PredictionRecord",
    "collect_predictions",
]


def __getattr__(name: str) -> object:
    """Load PyTorch prediction components only when requested."""
    if name in {"PredictionRecord", "collect_predictions"}:
        from language_identification.evaluation import prediction

        return getattr(prediction, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
