"""Synthetic unit checks for independent CPU-WASM evidence aggregation."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_onnx_e06 import aggregate, metrics, same


def test_stable_ties_and_numerical_drift():
    a = np.zeros((2, 235)); b = a.copy(); b[0, 1] = 0.1
    result = metrics(a, b)
    assert result["samples"] == 2
    assert result["top1_agreement_count"] == 1
    assert result["top5_set_agreement_count"] == 2
    assert result["max_abs"] == 0.1
    assert not result["allclose"]


def test_aggregation_and_discrepancy_detection():
    a = np.zeros((1, 235)); b = a.copy(); b[0, 0] = 1e-6
    x = metrics(a, b); y = metrics(a, a)
    assert aggregate([x, y])["allclose_cases"] == 2
    assert aggregate([x, y])["samples"] == 2
    assert aggregate([x, y])["max_abs"] == 1e-6
    same(x, x)
    with pytest.raises(ValueError):
        same(x, {**x, "top1_agreement_count": 0})


def test_reject_invalid_logits():
    with pytest.raises(ValueError):
        metrics(np.zeros((1, 10)), np.zeros((1, 10)))
    with pytest.raises(ValueError):
        metrics(np.zeros((1, 235)), np.full((1, 235), np.nan))
