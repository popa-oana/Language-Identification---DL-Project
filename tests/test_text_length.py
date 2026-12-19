"""Synthetic E04 checks; no WiLI-2018 records or frozen weights are loaded."""
import csv
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from language_identification.evaluation.comparison import EvaluationRecord
from language_identification.evaluation.text_length import (
    CHAR_LENGTHS, WORD_LENGTHS, PROTOCOL, build_sources, condition_rows, dominant_scripts,
    exact_predictions, paired_accuracy_change, summarize,
)
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.vocabulary import CharacterVocabulary

LABELS = ("eng", "nan", "zho")
SCRIPTS = {"eng": "Latin", "nan": "Latin", "zho": "Han"}
ROOT = Path(__file__).resolve().parents[1]


def record(i, label, text):
    return EvaluationRecord(f"train:{i:06d}", label, False, text)


def test_configuration_matches_protocol():
    assert json.loads((ROOT / "configs/text_length_e04.json").read_text(encoding="utf-8-sig")) == PROTOCOL


def test_dominant_scripts_ties_and_nan(tmp_path):
    p = tmp_path / "scripts.csv"
    p.write_text("label,script,letter_frequency\neng,Latin,10\neng,Han,1\nnan,Latin,3\nnan,Greek,3\nzho,Han,5\n")
    assert dominant_scripts(p, LABELS) == {"eng": "Latin", "nan": "Greek", "zho": "Han"}
    with p.open("a") as f:
        f.write("zho,Han,1\n")
    with pytest.raises(ValueError):
        dominant_scripts(p, LABELS)


def test_cohort_exclusions_and_exact_nested_prefixes():
    rows = (record(1, 0, "  " + "\t".join(["e\u0301abcd"] * 50) + "  "),
            record(2, 0, "a " * 49), record(3, 0, "abcdefghijk " * 50),
            record(4, 2, "漢" * 200), record(5, 1, "x" * 199),
            record(6, 1, "a" * 414 + " b" * 49))
    sources = build_sources(rows, LABELS, SCRIPTS)
    assert [r.word_status for r in sources] == ["eligible", "fewer_than_50_units", "first_50_exceed_budget",
                                                "script_not_eligible", "fewer_than_50_units", "eligible"]
    assert [r.character_status for r in sources] == ["eligible", "fewer_than_200_code_points", "eligible",
                                                     "eligible", "fewer_than_200_code_points", "eligible"]
    words = [sources[0].prefix("words", k).prefix for k in WORD_LENGTHS]
    assert words[0] == "éabcd" and all(b.startswith(a) for a,b in zip(words, words[1:]))
    assert len(words[-1].split(" ")) == 50
    assert len(sources[-1].prefix("words", 50).prefix) == 512
    chars = [sources[3].prefix("characters", k).prefix for k in CHAR_LENGTHS]
    assert list(map(len, chars)) == list(CHAR_LENGTHS)
    assert sources[3].prefix("characters", "full_budget").prefix == chars[-1]
    with pytest.raises(ValueError):
        sources[4].prefix("characters", 10)
    with pytest.raises(ValueError):
        sources[0].prefix("words", 2)


@pytest.mark.parametrize("bad", [record(1, 0, "   "), record(1, 0, "a\x00" * 200),
                                      replace(record(1, 0, "a" * 200), sample_id="test:000001"),
                                      record(1, 3, "a" * 200), replace(record(1, 0, "a" * 200), overlaps_official_training=True)])
def test_invalid_sources_fail(bad):
    with pytest.raises(ValueError):
        build_sources([bad], LABELS, SCRIPTS)


def test_duplicate_ids_rejected():
    r = record(1, 0, "a" * 200)
    with pytest.raises(ValueError):
        build_sources([r,r], LABELS, SCRIPTS)


def test_shared_exact_prefix_trailing_space_reserved_and_ties():
    encoder = LanguageLabelEncoder(("eng", "nan"))
    text = "__label__a " + "a" * 210
    # 10-point prefix ends in 'a'; 25-point prefix from second record ends in a space.
    source2 = "a" * 24 + " " + "b" * 200
    cohort = build_sources([record(1, 0, text), record(2, 1, source2)], encoder.id_to_label,
                           {"eng": "Latin", "nan": "Latin"})
    vocab = CharacterVocabulary.from_texts([text, source2])
    class Transformer(torch.nn.Module):
        def forward(self, ids, mask):
            assert mask.sum(dim=1).tolist() == [25, 25]
            assert ids[1, 24].item() == vocab.get_id(" ")
            return torch.zeros((2, 2))
    class Native:
        def get_labels(self):
            return ["__label__nan", "__label__eng"]
        def predict(self, batch, k, threshold):
            assert batch[0].startswith("\\__label__a ")
            assert batch[1] == "a" * 24 + " "
            assert k == 2 and threshold == 0
            return [["__label__nan", "__label__eng"] for _ in batch], [[.5,.5] for _ in batch]
    assert exact_predictions(Transformer(), Native(), cohort, "characters", 25, vocab, encoder) == ((0,0),(0,0))


def test_metrics_include_unsupported_predictions_and_matched_changes():
    sources = build_sources([record(1, 0, "a"*200), record(2, 0, "a"*200)], LABELS, SCRIPTS)
    rows = condition_rows(sources, "characters", 10, [0,2], [0,0], 3)
    ref = condition_rows(sources, "characters", "full_budget", [0,0], [1,0], 3)
    scores, classes = summarize(rows, 3)
    assert scores[0]["accuracy"] == .5 and scores[0]["macro_f1_supported"] == pytest.approx(2/3)
    assert scores[0]["macro_f1_all_labels"] == pytest.approx(2/9)
    assert scores[1]["macro_f1_supported"] == 1 and scores[1]["macro_f1_all_labels"] == pytest.approx(1/3)
    assert classes[2]["fp"] == 1 and classes[2]["support"] == 0
    assert paired_accuracy_change(rows, ref[::-1], "transformer") == {"both_correct":1, "condition_only_correct":0,
                                                                        "reference_only_correct":1, "both_wrong":0}
    with pytest.raises(ValueError):
        paired_accuracy_change(rows, ref[:-1], "fasttext")
    with pytest.raises(ValueError):
        condition_rows(sources, "characters", 10, [0], [0,0], 3)


def test_synthetic_end_to_end_exports(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("e04_runner", ROOT / "scripts/evaluate_text_length.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    encoder = LanguageLabelEncoder(LABELS)
    sources = build_sources([record(1,0,"abcde " * 50), record(2,1,"abcde " * 50), record(3,2,"漢" * 200)], LABELS, SCRIPTS)
    runner.cohort_audit(tmp_path, sources, LABELS)
    summary = json.loads((tmp_path / "cohort_summary.json").read_text())
    assert summary["words"]["eligible_samples"] == 2 and summary["characters"]["eligible_classes"] == 3
    monkeypatch.setattr(runner, "exact_predictions", lambda a,b,cohort,*args,**kw:
                        (tuple(x.true_label_id for x in cohort), tuple(0 for x in cohort)))
    runner.run_predictions(tmp_path, sources, None, None, None, encoder)
    with (tmp_path / "paired_predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6*2 + 6*3
    assert "text" not in rows[0] and "normalized" not in rows[0]
    for mode in ("words", "characters"):
        ids = [{r["sample_id"] for r in rows if r["mode"] == mode and r["condition"] == str(k)} for k in runner.CONDITIONS[mode]]
        assert all(x == ids[0] for x in ids)
    runner.inventory(tmp_path, {"synthetic": True})
    for r in json.loads((tmp_path / "run_manifest.json").read_text())["artifacts"]:
        assert runner.sha256_file(tmp_path/r["path"]) == r["sha256"]
