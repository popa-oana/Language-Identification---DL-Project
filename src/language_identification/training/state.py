"""Compact, validated epoch history and training progress."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import ClassVar, Self

from language_identification.evaluation.metrics import ClassificationMetrics
from language_identification.training.config import TrainingConfig
from language_identification.training.early_stopping import (
    EarlyStoppingState, _count, _score, update_early_stopping,
)
from language_identification.training.engine import EpochTrainingResult, EpochValidationResult
from language_identification.training.experiments import _fields, _json_text, _parse_json


def _nonnegative(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return float(value)


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """Aggregate statistics only. Per-class counts remain in the epoch result."""

    loss: float
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    samples: int
    batches: int
    duration_seconds: float

    def __post_init__(self) -> None:
        for name in ("loss", "duration_seconds"):
            object.__setattr__(self, name, _nonnegative(getattr(self, name), name))
        for name in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
            object.__setattr__(self, name, _score(getattr(self, name), name))
        _count(self.samples, "samples", 1)
        _count(self.batches, "batches", 1)
        if self.batches > self.samples:
            raise ValueError("Batch count cannot exceed sample count.")

    @classmethod
    def from_result(cls, result: EpochTrainingResult | EpochValidationResult) -> Self:
        metrics: ClassificationMetrics = result.metrics
        if metrics.total_support != result.num_samples:
            raise ValueError("Metric support must match the epoch sample count.")
        return cls(result.mean_loss, metrics.accuracy, metrics.macro_precision, metrics.macro_recall,
                   metrics.macro_f1, metrics.weighted_f1, result.num_samples, result.num_batches,
                   result.duration_seconds)


@dataclass(frozen=True, slots=True)
class EpochRecord:
    """One completed training and validation pass."""

    epoch: int
    global_step: int
    optimizer_updates: int
    learning_rate: float
    training: EpochMetrics
    validation: EpochMetrics
    selected_best: bool
    early_stopping: EarlyStoppingState

    def __post_init__(self) -> None:
        for name in ("epoch", "global_step", "optimizer_updates"):
            _count(getattr(self, name), name, 1)
        if _nonnegative(self.learning_rate, "learning_rate") == 0:
            raise ValueError("learning_rate must be positive.")
        if type(self.training) is not EpochMetrics or type(self.validation) is not EpochMetrics:
            raise TypeError("Epoch metrics must be EpochMetrics.")
        if type(self.selected_best) is not bool or type(self.early_stopping) is not EarlyStoppingState:
            raise TypeError("Invalid epoch selection state.")
        if self.optimizer_updates != self.training.batches:
            raise ValueError("The engine performs one optimizer update per training batch.")


@dataclass(frozen=True, slots=True)
class TrainingHistory:
    """An immutable sequence of completed epoch records."""

    records: tuple[EpochRecord, ...] = ()

    def __post_init__(self) -> None:
        if type(self.records) is not tuple or any(type(r) is not EpochRecord for r in self.records):
            raise TypeError("History must be a tuple of epoch records.")


@dataclass(frozen=True, slots=True)
class TrainingState:
    """Progress derived from validated history and the unchanged training protocol."""

    experiment_id: str
    config: TrainingConfig
    history: TrainingHistory = TrainingHistory()
    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if type(self.experiment_id) is not str or not self.experiment_id:
            raise ValueError("experiment_id must be a nonempty string.")
        if type(self.config) is not TrainingConfig or type(self.history) is not TrainingHistory:
            raise TypeError("Invalid training configuration or history.")
        early = EarlyStoppingState.initial(self.config)
        step = 0
        for epoch, record in enumerate(self.history.records, 1):
            early = update_early_stopping(early, epoch=epoch, validation_macro_f1=record.validation.macro_f1,
                                          config=self.config)
            step += record.optimizer_updates
            if (record.epoch != epoch or record.global_step != step or record.early_stopping != early
                    or record.selected_best != (early.best_epoch == epoch)
                    or record.learning_rate != self.config.optimizer.learning_rate):
                raise ValueError("Inconsistent epoch history, global step, or early stopping state.")

    @property
    def completed_epochs(self) -> int:
        return len(self.history.records)

    @property
    def next_epoch(self) -> int:
        return self.completed_epochs + 1

    @property
    def global_step(self) -> int:
        return self.history.records[-1].global_step if self.history.records else 0

    @property
    def early_stopping(self) -> EarlyStoppingState:
        return (self.history.records[-1].early_stopping if self.history.records
                else EarlyStoppingState.initial(self.config))

    @property
    def best_epoch(self) -> int | None:
        return self.early_stopping.best_epoch

    @property
    def best_metric(self) -> float | None:
        return self.early_stopping.best_metric

    @property
    def status(self) -> str:
        if self.early_stopping.should_stop:
            return "early_stopping"
        return "max_epochs" if self.completed_epochs == self.config.max_epochs else "running"

    @property
    def stop_reason(self) -> str | None:
        return {"early_stopping": "patience reached", "max_epochs": "maximum epochs reached",
                "running": None}[self.status]

    def append(self, training: EpochTrainingResult, validation: EpochValidationResult,
               *, learning_rate: float) -> Self:
        """Return a new state after both passes have completed successfully."""
        epoch = self.next_epoch
        early = update_early_stopping(self.early_stopping, epoch=epoch,
                                      validation_macro_f1=validation.metrics.macro_f1, config=self.config)
        record = EpochRecord(epoch, training.global_step, training.optimizer_updates, learning_rate,
                             EpochMetrics.from_result(training), EpochMetrics.from_result(validation),
                             early.best_epoch == epoch, early)
        return type(self)(self.experiment_id, self.config, TrainingHistory((*self.history.records, record)))

    def to_json(self) -> str:
        return _json_text({"schema_version": self.SCHEMA_VERSION, "experiment_id": self.experiment_id,
                           "config": self.config.to_dict(), "records": [asdict(r) for r in self.history.records]})

    @classmethod
    def from_json(cls, text: str) -> Self:
        data = _fields(_parse_json(text), {"schema_version", "experiment_id", "config", "records"},
                       context="training state")
        if type(data["schema_version"]) is not int or data["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported training state schema.")
        config = TrainingConfig.from_dict(data["config"])
        if type(data["records"]) is not list:
            raise ValueError("Training records must be a list.")
        records = []
        for raw in data["records"]:
            r = _fields(raw, {"epoch", "global_step", "optimizer_updates", "learning_rate", "training",
                              "validation", "selected_best", "early_stopping"}, context="epoch record")
            early = EarlyStoppingState.from_json(_json_text({"schema_version": 1, **r["early_stopping"]}),
                                                 config=config)
            records.append(EpochRecord(r["epoch"], r["global_step"], r["optimizer_updates"], r["learning_rate"],
                                       EpochMetrics(**r["training"]), EpochMetrics(**r["validation"]),
                                       r["selected_best"], early))
        return cls(data["experiment_id"], config, TrainingHistory(tuple(records)))
