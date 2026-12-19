"""Synthetic checks for the E04 archived-prediction audit."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def analysis():
    path = Path(__file__).resolve().parents[1] / "scripts/analyze_text_length.py"
    spec = importlib.util.spec_from_file_location("analyze_text_length", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scores_include_predictions_to_unsupported_classes(analysis):
    scores, classes = analysis.scores(np.array([0, 0, 1, 1]), np.array([0, 2, 1, 1]),
                                      np.array([10, 10, 10, 10]), 3)
    assert scores["accuracy"] == .75
    assert scores["macro_f1_supported"] == pytest.approx((2 / 3 + 1) / 2)
    assert scores["macro_f1_all_labels"] == pytest.approx((2 / 3 + 1) / 3)
    assert classes[2] == {"class_id": 2, "support": 0, "tp": 0, "fp": 1, "fn": 0,
                          "precision": 0, "recall": 0, "f1": 0}


@pytest.mark.parametrize("truth,pred,lengths", [([], [], []), ([0], [3], [1]), ([-1], [0], [1]), ([0], [], [1])])
def test_invalid_scores_rejected(analysis, truth, pred, lengths):
    with pytest.raises(ValueError):
        analysis.scores(np.array(truth, dtype=int), np.array(pred, dtype=int), np.array(lengths), 3)


def test_paired_counts(analysis):
    true = np.array([0, 0, 0, 0])
    assert analysis.correctness(true, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])) == (1, 1, 1, 1)
    with pytest.raises(ValueError):
        analysis.correctness(true, np.array([0]), np.array([0]))


def test_inventory_rejects_modified_and_duplicate_entries(analysis):
    data = b"example"
    entry = {"path": "a.csv", "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    analysis.verify_inventory({"a.csv": data}, {"artifacts": [entry]})
    with pytest.raises(ValueError):
        analysis.verify_inventory({"a.csv": b"changed"}, {"artifacts": [entry]})
    with pytest.raises(ValueError):
        analysis.verify_inventory({"a.csv": data}, {"artifacts": [entry, entry]})


def test_duplicate_keys_and_metric_mismatch_rejected(analysis):
    with pytest.raises(ValueError):
        analysis.index_rows([{"a": "x"}, {"a": "x"}], ("a",))
    with pytest.raises(ValueError):
        analysis.check_fields({"accuracy": .5}, {"accuracy": ".6"}, "synthetic")
