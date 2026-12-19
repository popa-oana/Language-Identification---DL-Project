"""Synthetic checks for the post-hoc archived-prediction analysis."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def analysis():
    path = Path(__file__).resolve().parents[1] / "scripts/analyze_held_out.py"
    spec = importlib.util.spec_from_file_location("analyze_held_out", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_class_scores(analysis):
    counts = analysis.matrix(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 3)
    np.testing.assert_array_equal(counts, [[1, 1, 0], [0, 2, 0], [0, 0, 0]])
    aggregate, per = analysis.scores(counts)
    assert aggregate["accuracy"] == .75
    assert aggregate["macro_f1"] == pytest.approx((2/3 + 4/5)/3)
    np.testing.assert_array_equal(per["false_negatives"], [1, 0, 0])
    np.testing.assert_array_equal(per["false_positives"], [0, 1, 0])
    assert per["recall"][2] == per["precision"][2] == per["f1"][2] == 0


def test_paired_outcomes_are_exhaustive_and_reconcile_accuracy(analysis):
    true = np.array([0, 0, 0, 0, 0, 1])
    a = np.array([0, 0, 1, 1, 1, 1]); b = np.array([0, 1, 0, 1, 2, 0])
    outcomes = analysis.outcome_counts(true, a, b)
    assert {key: int(value.sum()) for key, value in outcomes.items()} == {
        "both_correct": 1, "transformer_only": 2, "fasttext_only": 1,
        "both_wrong_same_label": 1, "both_wrong_different_labels": 1,
    }
    np.testing.assert_array_equal(sum(x.astype(int) for x in outcomes.values()), np.ones(len(true)))
    assert outcomes["transformer_only"].sum() - outcomes["fasttext_only"].sum() == (true == a).sum() - (true == b).sum()


def test_delta_rows_preserve_true_support(analysis):
    true = np.array([0, 0, 1, 1, 2]); a = np.array([0, 1, 0, 1, 1]); b = np.array([0, 2, 0, 2, 2])
    delta = analysis.matrix(true, a, 3) - analysis.matrix(true, b, 3)
    np.testing.assert_array_equal(delta.sum(axis=1), [0, 0, 0])
    assert delta.trace() == (true == a).sum() - (true == b).sum()
