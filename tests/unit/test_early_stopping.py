"""Tests for epoch selection, patience, and compact training state."""

import json
from dataclasses import replace

import pytest

from language_identification.evaluation.metrics import compute_classification_metrics_from_confusion_matrix
from language_identification.training import (
    EarlyStoppingState, EpochTrainingResult, EpochValidationResult, TrainingConfig, TrainingHistory,
    TrainingState, update_early_stopping,
)


def advance(config, scores):
    state = EarlyStoppingState.initial(config)
    for epoch, score in enumerate(scores, 1):
        state = update_early_stopping(state, epoch=epoch, validation_macro_f1=score, config=config)
    return state


def test_initial_and_strict_best_with_ties_and_degradation():
    config = TrainingConfig()
    initial = EarlyStoppingState.initial(config)
    assert (initial.best_metric, initial.best_epoch, initial.reference_metric, initial.last_epoch) == (None, None, None, 0)
    state = advance(config, [0.0, 0.5, 0.5, 0.25, 1.0, 1.0, 0.9, 0.8])
    assert (state.best_metric, state.best_epoch, state.reference_metric) == (1.0, 5, 1.0)
    assert state.epochs_without_improvement == 3 and state.should_stop
    with pytest.raises(ValueError, match="next permitted"):
        update_early_stopping(state, epoch=9, validation_macro_f1=1.0, config=config)


def test_patience_one_and_reset():
    config = TrainingConfig(early_stopping_patience=1)
    state = advance(config, [0.0, 0.25, 0.5, 0.5])
    assert state.should_stop and state.last_epoch == 4 and state.best_epoch == 3


def test_small_gains_select_best_but_accumulate_against_reference():
    config = TrainingConfig(min_delta=0.125, early_stopping_patience=3)
    state = advance(config, [0.25, 0.3125, 0.375])
    assert (state.best_epoch, state.best_metric, state.reference_metric) == (3, 0.375, 0.25)
    assert state.epochs_without_improvement == 2 and not state.should_stop
    state = update_early_stopping(state, epoch=4, validation_macro_f1=0.4375, config=config)
    assert state.reference_metric == 0.4375 and state.epochs_without_improvement == 0
    state = update_early_stopping(state, epoch=5, validation_macro_f1=0.5, config=config)
    assert state.best_epoch == 5 and state.reference_metric == 0.4375
    assert state.epochs_without_improvement == 1


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf"), -float("inf"), True, "0.5"])
def test_invalid_scores(score):
    with pytest.raises((TypeError, ValueError)):
        advance(TrainingConfig(), [score])


@pytest.mark.parametrize("epoch", [0, -1, 2, True, 1.0])
def test_invalid_first_epoch(epoch):
    config = TrainingConfig()
    with pytest.raises((TypeError, ValueError)):
        update_early_stopping(EarlyStoppingState.initial(config), epoch=epoch, validation_macro_f1=0.5, config=config)


def test_duplicate_skipped_and_out_of_budget_epochs():
    config = TrainingConfig(max_epochs=2)
    state = advance(config, [0.5])
    for epoch in (1, 3):
        with pytest.raises(ValueError):
            update_early_stopping(state, epoch=epoch, validation_macro_f1=0.5, config=config)
    state = advance(config, [0.5, 0.6])
    with pytest.raises(ValueError):
        update_early_stopping(state, epoch=3, validation_macro_f1=0.7, config=config)


def test_early_state_json_and_configuration_validation():
    config = TrainingConfig(min_delta=0.125)
    for state in (EarlyStoppingState.initial(config), advance(config, [0.5, 0.5625])):
        assert EarlyStoppingState.from_json(state.to_json(), config=config) == state
        assert state.to_json() == state.to_json()
        with pytest.raises(ValueError, match="configuration"):
            EarlyStoppingState.from_json(state.to_json(), config=TrainingConfig())
    raw = json.loads(state.to_json())
    raw["should_stop"] = True
    with pytest.raises(ValueError):
        EarlyStoppingState.from_json(json.dumps(raw), config=config)
    with pytest.raises(ValueError):
        EarlyStoppingState.from_json('{"schema_version":1,"schema_version":1}', config=config)
    with pytest.raises(ValueError, match="inconsistent"):
        replace(state, best_epoch=1)


def make_results(step, score_matrix=((2, 0), (0, 2))):
    metrics = compute_classification_metrics_from_confusion_matrix(score_matrix)
    return (EpochTrainingResult(0.5, 4, 2, 2, step, metrics, 0.1),
            EpochValidationResult(0.6, 4, 2, metrics, 0.2))


def test_history_state_replay_and_round_trip():
    config = TrainingConfig(max_epochs=4, early_stopping_patience=2)
    state = TrainingState("synthetic", config)
    for step in (2, 4, 6):
        training, validation = make_results(step)
        state = state.append(training, validation, learning_rate=config.optimizer.learning_rate)
    assert (state.completed_epochs, state.next_epoch, state.global_step, state.best_epoch) == (3, 4, 6, 1)
    assert state.status == "early_stopping" and state.stop_reason == "patience reached"
    assert [r.selected_best for r in state.history.records] == [True, False, False]
    assert TrainingState.from_json(state.to_json()) == state
    with pytest.raises(ValueError):
        state.append(*make_results(8), learning_rate=config.optimizer.learning_rate)


def test_max_epochs_and_history_consistency():
    config = TrainingConfig(max_epochs=1)
    state = TrainingState("synthetic", config).append(*make_results(2), learning_rate=config.optimizer.learning_rate)
    assert state.status == "max_epochs" and state.stop_reason == "maximum epochs reached"
    record = state.history.records[0]
    for bad in (replace(record, epoch=2), replace(record, global_step=3), replace(record, selected_best=False)):
        with pytest.raises(ValueError):
            replace(state, history=TrainingHistory((bad,)))
    with pytest.raises(ValueError):
        replace(state, history=TrainingHistory((record, record)))
    raw = json.loads(state.to_json())
    raw["records"][0]["validation"]["loss"] = float("nan")
    with pytest.raises(ValueError):
        TrainingState.from_json(json.dumps(raw))


@pytest.mark.parametrize(("field", "value"), [("loss", -1.0), ("accuracy", 1.1),
                                               ("duration_seconds", float("inf")), ("samples", 0)])
def test_invalid_epoch_metrics(field, value):
    state = TrainingState("synthetic", TrainingConfig()).append(
        *make_results(2), learning_rate=TrainingConfig().optimizer.learning_rate)
    with pytest.raises((TypeError, ValueError)):
        replace(state.history.records[0].training, **{field: value})
