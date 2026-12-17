"""Early stopping on validation macro-F1 at completed epoch boundaries."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import ClassVar, Self

from language_identification.training.config import TrainingConfig
from language_identification.training.experiments import _fields, _json_text, _parse_json


def _score(value: object, name: str) -> float:
    if type(value) not in (float, int):
        raise TypeError(f"{name} must be a real number.")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1].")
    return value


def _count(value: object, name: str, minimum: int = 0) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


@dataclass(frozen=True, slots=True)
class EarlyStoppingState:
    """Track the actual best and the last significant improvement separately."""

    patience: int
    min_delta: float
    best_metric: float | None = None
    best_epoch: int | None = None
    reference_metric: float | None = None
    epochs_without_improvement: int = 0
    last_epoch: int = 0
    should_stop: bool = False
    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        _count(self.patience, "patience", 1)
        if type(self.min_delta) not in (float, int) or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative.")
        object.__setattr__(self, "min_delta", float(self.min_delta))
        _count(self.last_epoch, "last_epoch")
        _count(self.epochs_without_improvement, "epochs_without_improvement")
        if type(self.should_stop) is not bool:
            raise TypeError("should_stop must be boolean.")
        if self.last_epoch == 0:
            if (self.best_metric, self.best_epoch, self.reference_metric) != (None, None, None):
                raise ValueError("An initial state cannot have a best score.")
            if self.epochs_without_improvement or self.should_stop:
                raise ValueError("An initial state cannot have stopped or waited.")
            return
        _count(self.best_epoch, "best_epoch", 1)
        best = _score(self.best_metric, "best_metric")
        reference = _score(self.reference_metric, "reference_metric")
        if self.best_epoch > self.last_epoch or reference > best:
            raise ValueError("Inconsistent best epoch or reference metric.")
        if self.epochs_without_improvement > min(self.patience, self.last_epoch - 1):
            raise ValueError("Invalid patience counter.")
        significant_epoch = self.last_epoch - self.epochs_without_improvement
        if (self.best_epoch < significant_epoch
                or (best == reference and self.best_epoch != significant_epoch)
                or (best > reference and self.best_epoch <= significant_epoch)):
            raise ValueError("Best epoch is inconsistent with the significant reference and patience.")
        if self.should_stop != (self.epochs_without_improvement == self.patience):
            raise ValueError("Stop decision does not match patience.")
        if best > reference + self.min_delta:
            raise ValueError("The significant reference is out of date.")

    @classmethod
    def initial(cls, config: TrainingConfig) -> Self:
        """Create an empty state using the effective training configuration."""
        if type(config) is not TrainingConfig:
            raise TypeError("config must be a TrainingConfig.")
        return cls(config.early_stopping_patience, config.min_delta)

    def to_json(self) -> str:
        return _json_text({"schema_version": self.SCHEMA_VERSION, **asdict(self)})

    @classmethod
    def from_json(cls, text: str, *, config: TrainingConfig) -> Self:
        data = _fields(_parse_json(text), {"schema_version", *cls.__dataclass_fields__} - {"SCHEMA_VERSION"},
                       context="early stopping")
        if type(data["schema_version"]) is not int or data["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported early stopping schema.")
        state = cls(**{key: value for key, value in data.items() if key != "schema_version"})
        state.validate_config(config)
        return state

    def validate_config(self, config: TrainingConfig) -> None:
        if type(config) is not TrainingConfig:
            raise TypeError("config must be a TrainingConfig.")
        if (self.patience, self.min_delta) != (config.early_stopping_patience, config.min_delta):
            raise ValueError("Early stopping configuration does not match.")
        if self.last_epoch > config.max_epochs:
            raise ValueError("Early stopping state exceeds the configured epoch limit.")


def update_early_stopping(
    state: EarlyStoppingState, *, epoch: int, validation_macro_f1: float, config: TrainingConfig,
) -> EarlyStoppingState:
    """Process one consecutive epoch. Small gains accumulate against the reference.

    Any strict gain selects a new best checkpoint. Only a gain strictly greater
    than min_delta from the last significant reference resets patience.
    """
    if type(state) is not EarlyStoppingState:
        raise TypeError("state must be an EarlyStoppingState.")
    state.validate_config(config)
    _count(epoch, "epoch", 1)
    score = _score(validation_macro_f1, "validation_macro_f1")
    if state.should_stop or epoch != state.last_epoch + 1 or epoch > config.max_epochs:
        raise ValueError("Epoch must be the next permitted epoch of an active run.")
    if state.last_epoch == 0:
        return EarlyStoppingState(state.patience, state.min_delta, score, epoch, score, 0, epoch, False)
    best, best_epoch = (score, epoch) if score > state.best_metric else (state.best_metric, state.best_epoch)
    significant = score > state.reference_metric + state.min_delta
    reference = score if significant else state.reference_metric
    wait = 0 if significant else state.epochs_without_improvement + 1
    return EarlyStoppingState(state.patience, state.min_delta, best, best_epoch, reference,
                              wait, epoch, wait >= state.patience)
