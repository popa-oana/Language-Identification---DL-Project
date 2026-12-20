import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_diacritic_errors import compare_confusions
from evaluate_onnx_held_out import summarize


def test_confusion_introduced_resolved_persistent():
    rows = [
        dict(true_label_id="0", transformer_original="1", transformer_stripped="2",
             fasttext_original="0", fasttext_stripped="1"),
        dict(true_label_id="0", transformer_original="1", transformer_stripped="1",
             fasttext_original="1", fasttext_stripped="0"),
    ]
    got = compare_confusions(rows, ("a", "b", "c"), "synthetic")
    row = next(r for r in got if r["model"] == "transformer" and r["predicted_language"] == "b")
    assert (row["original_count"], row["stripped_count"], row["persistent_count"],
            row["resolved_count"], row["introduced_count"]) == (2, 1, 1, 1, 0)
    row = next(r for r in got if r["model"] == "fasttext")
    assert row["delta_count"] == 0
    assert row["introduced_count"] == row["resolved_count"] == 1


def test_onnx_fixed_label_metrics_and_top5_pairing():
    labels = [str(i) for i in range(235)]
    truth = np.array([0, 1, 2])
    top = np.array([[[0,1,2,3,4], [1,0,2,3,4]],
                    [[3,1,2,0,4], [1,2,3,0,4]],
                    [[2,0,1,3,4], [2,0,1,3,5]]])
    global_rows, per_language, differences, paired = summarize(truth, top, labels)
    assert len(per_language) == 470 and len(differences) == 235
    assert paired["both_correct"] == 1
    assert paired["fp32_only_correct"] == paired["int8_b_only_correct"] == 1
    assert paired["top1_agreement_count"] == 1
    assert paired["top5_set_agreement_count"] == 2
    assert paired["accuracy_delta_pp"] == 0
    assert all(r["accuracy"] == pytest.approx(2/3) for r in global_rows)
    top[0,0,4] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(truth, top, labels)
