"""Synthetic-only regression tests for E05 validation orchestration."""

import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_onnx_e05_validation import composition_logits, extract_development, paired_comparison
from audit_onnx_e05_validation import scores


def test_paired_correctness_and_deltas():
    keys = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
    a = dict.fromkeys(keys, 0.5)
    b = dict.fromkeys(keys, 0.75)
    row = paired_comparison([0, 1, 2, 3], [0, 2, 2, 1], [0, 1, 1, 2], a, b)
    assert row["agreement"] == 0.25
    assert row["disagreements"] == 3
    assert tuple(row[k] for k in ("both_correct", "candidate_only_correct", "reference_only_correct", "both_wrong")) == (1, 1, 1, 1)
    assert all(row[f"{k}_delta_pp"] == 25 for k in keys)
    with pytest.raises(ValueError):
        paired_comparison([0], [0, 1], [0], a, b)


def test_composition_preserves_width():
    ids = np.array([[1, 2, 0], [3, 0, 0]], dtype=np.int64)
    mask = ids != 0
    def predictor(x, m):
        assert x.shape[1] == 3
        assert np.array_equal(m, x != 0)
        result = np.zeros((len(x), 235), dtype=np.float32)
        result[:, 0] = len(x)
        return result
    output = composition_logits([(ids, mask)], {"fake": predictor})
    assert output["mixed_fake"][:, 0].tolist() == [2, 2]
    assert output["singleton_fake"][:, 0].tolist() == [1, 1]


def test_only_development_members_extracted(tmp_path):
    archive = tmp_path / "wili.zip"
    files = {"x_train.txt": b"Abc\n", "y_train.txt": b"eng\n"}
    with zipfile.ZipFile(archive, "w") as z:
        for name, value in files.items():
            z.writestr("wili/" + name, value)
        z.writestr("wili/x_test.txt", b"not for evaluation")
        z.writestr("wili/y_test.txt", b"eng")
    freeze = {"dataset": {"verified_training_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                          "source_file_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}}
    target = tmp_path / "development"
    target.mkdir()
    extract_development(archive, target, freeze)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == files
    freeze["dataset"]["verified_training_archive_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="archive fingerprint"):
        extract_development(archive, target, freeze)


def test_independent_metric_reconstruction():
    matrix, metrics, precision, recall, f1 = scores(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]), 4)
    assert matrix.tolist() == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    assert metrics["accuracy"] == 0.75
    assert precision.tolist() == [1, .5, 1, 0]
    assert recall.tolist() == [.5, 1, 1, 0]
    assert np.allclose(f1, [2/3, 2/3, 1, 0])
    assert metrics["macro_f1"] == pytest.approx((2/3 + 2/3 + 1)/4)
    with pytest.raises(ValueError):
        scores(np.array([0]), np.array([4]), 4)
