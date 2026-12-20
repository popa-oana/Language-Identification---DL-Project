import importlib.util
from collections import Counter
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "audit_diacritic_robustness",
    Path(__file__).resolve().parents[1] / "scripts/audit_diacritic_robustness.py",
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_supported_macro_includes_outside_predictions_as_errors():
    rows = [
        {"true_label_id": "0", "pred": "0"},
        {"true_label_id": "0", "pred": "1"},
        {"true_label_id": "1", "pred": "2"},
    ]
    accuracy, macro, all_macro, per_class = audit.scores(rows, "pred", Counter({0: 2, 1: 1}))
    assert accuracy == pytest.approx(1 / 3)
    assert macro == pytest.approx(1 / 3)
    assert all_macro == pytest.approx((2 / 3) / 235)
    assert per_class[0] == pytest.approx((1, 0.5, 2 / 3))
    assert per_class[1] == (0, 0, 0)


def test_pairing_uses_same_rows_and_reports_unchanged_disagreements():
    rows = [
        dict(true_label_id="0", modified="True", transformer_original="0",
             transformer_stripped="1", fasttext_original="0", fasttext_stripped="0"),
        dict(true_label_id="0", modified="False", transformer_original="0",
             transformer_stripped="0", fasttext_original="1", fasttext_stripped="1"),
        dict(true_label_id="1", modified="True", transformer_original="0",
             transformer_stripped="1", fasttext_original="1", fasttext_stripped="1"),
    ]
    _, _, paired, unchanged = audit.calculate(rows, ["a", "b"])
    assert unchanged == {"transformer": 0, "fasttext": 0}
    row = next(r for r in paired if r["scope"] == "changed_only" and r["model"] == "transformer")
    assert row["samples"] == 2
    assert row["original_only"] == row["stripped_only"] == 1
    assert row["accuracy_delta_pp"] == 0


def test_inventory_rejects_mismatch_and_duplicate():
    data = b"example"
    entry = dict(path="file.csv", size_bytes=len(data), sha256=audit.digest(data))
    audit.verify_inventory([entry], ["file.csv"], lambda _: data)
    with pytest.raises(ValueError, match="Integrity mismatch"):
        audit.verify_inventory([entry], ["file.csv"], lambda _: b"changed")
    with pytest.raises(ValueError, match="duplicate"):
        audit.verify_inventory([entry, entry], ["file.csv"], lambda _: data)
