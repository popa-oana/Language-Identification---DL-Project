"""Synthetic checks for the frozen held-out evaluator and its reporting contract."""

import csv
import hashlib
import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest
import torch

from language_identification.evaluation.adapters import fasttext_predictions, transformer_predictions
from language_identification.evaluation.bootstrap import paired_bootstrap
from language_identification.evaluation.comparison import (
    EvaluationRecord, LabelPrediction, align_predictions, scope_rows, score_pairs, top_confusions,
)
from language_identification.evaluation.held_out import official_records, verify_archive
from language_identification.evaluation.reporting import write_reports
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.vocabulary import CharacterVocabulary


@pytest.fixture
def records():
    return (EvaluationRecord("test:000001", 0, False, "  e\u0301\ttext "),
            EvaluationRecord("test:000002", 1, True, "__label__eng </s> \\token"),
            EvaluationRecord("test:000003", 1, False, "a" * 511 + " b"))


def predictions(rows, ids):
    return tuple(LabelPrediction(r.sample_id, r.true_label_id, p) for r, p in zip(rows, ids, strict=True))


def test_alignment_scopes_and_metrics(records):
    a = predictions(records, [0, 0, 1])
    b = predictions(records, [1, 1, 1])
    pairs = align_predictions(records, a[::-1], b, 3)
    assert [r.sample_id for r in pairs] == [r.sample_id for r in records]
    assert (pairs[0].normalized_length, pairs[-1].effective_length) == (6, 512)
    assert len(scope_rows(pairs, "official")) == 3
    assert len(scope_rows(pairs, "non_overlap")) == 2
    x, y = score_pairs(pairs, 3)
    assert x.accuracy == y.accuracy == 2 / 3
    assert x.confusion_matrix == ((1, 0, 0), (1, 1, 0), (0, 0, 0))
    assert x.macro_f1 == pytest.approx((2 / 3 + 2 / 3) / 3)
    assert x.per_class[2].support == x.per_class[2].f1 == 0
    assert top_confusions(x, ["aaa", "bbb", "ccc"]) == [{"first_language": "bbb", "second_language": "aaa", "count": 1}]
    assert top_confusions(x, ["aaa", "bbb", "ccc"], unordered=True)[0]["count"] == 1


@pytest.mark.parametrize("problem", ["missing", "duplicate", "unknown", "label", "range", "flag", "source_duplicate"])
def test_alignment_rejects_invalid_records(records, problem):
    p = predictions(records, [0, 1, 1])
    source, bad = records, p
    if problem == "missing": bad = p[:-1]
    if problem == "duplicate": bad = p + (p[0],)
    if problem == "unknown": bad = (replace(p[0], sample_id="other"), *p[1:])
    if problem == "label": bad = (replace(p[0], true_label_id=1), *p[1:])
    if problem == "range": bad = (replace(p[0], predicted_label_id=3), *p[1:])
    if problem == "flag": source = (replace(records[0], overlaps_official_training=1), *records[1:])
    if problem == "source_duplicate": source = records + (records[0],)
    with pytest.raises(ValueError):
        align_predictions(source, bad, p, 3)


def test_bootstrap_paired_reproducibility_and_symmetry(records):
    a, b = predictions(records, [0, 0, 1]), predictions(records, [1, 1, 1])
    pairs = align_predictions(records, a, b, 3)
    result = paired_bootstrap(pairs, 3, "official", replicates=100)
    assert result == paired_bootstrap(pairs, 3, "official", replicates=100)
    reverse = paired_bootstrap(align_predictions(records, b, a, 3), 3, "official", replicates=100)
    np.testing.assert_allclose(reverse["differences_pp"], -np.asarray(result["differences_pp"]))
    for metric in ("accuracy", "macro_f1"):
        assert reverse["metrics"][metric]["lower_pp"] == pytest.approx(-result["metrics"][metric]["upper_pp"])
    identical = paired_bootstrap(align_predictions(records, a, a, 3), 3, "non_overlap", replicates=20)
    assert not np.any(identical["differences_pp"])
    assert identical["seed_sequence"] == [2026, 1]
    for item in identical["metrics"].values():
        assert item["lower_pp"] == item["upper_pp"] == 0


def test_adapters_use_shared_prefix_and_fixed_ties(records):
    encoder = LanguageLabelEncoder(("eng", "fra"))
    vocab = CharacterVocabulary.from_texts(["abc é text __label__ </s> \\token"])
    class Model(torch.nn.Module):
        def forward(self, ids, mask):
            assert ids.shape == mask.shape and mask.dtype == torch.bool
            assert mask[-1].sum() == 512
            return torch.zeros((len(ids), 2))
    class Native:
        def get_labels(self): return ["__label__fra", "__label__eng"]
        def predict(self, batch, k, threshold):
            assert k == 2 and threshold == 0
            assert batch[0] == "é text"
            assert batch[1] == "\\__label__eng \\</s> \\\\token"
            assert batch[2].endswith(" ")
            return [["__label__fra", "__label__eng"] for _ in batch], [[.5, .5] for _ in batch]
    a = transformer_predictions(Model(), records, vocab, 2)
    b = fasttext_predictions(Native(), records, encoder)
    assert [r.predicted_label_id for r in a] == [0, 0, 0]
    assert a == b


def test_reporting_and_refusal_to_overwrite(tmp_path, records):
    p = predictions(records, [0, 1, 0])
    pairs = align_predictions(records, p, p, 3)
    out = tmp_path / "run"
    out.mkdir()
    write_reports(out, pairs, ["aaa", "bbb", "ccc"], {"test": True}, replicates=5)
    manifest = json.loads((out / "run_manifest.json").read_text())
    for item in manifest["artifacts"]:
        data = (out / item["path"]).read_bytes()
        assert len(data) == item["size_bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"]
    with (out / "paired_predictions.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 3
    assert json.loads((out / "non_overlap/summary.json").read_text())["samples"] == 2
    with pytest.raises(ValueError):
        write_reports(out, pairs, ["aaa", "bbb", "ccc"], {}, replicates=1)


def test_archive_and_official_access_guard(tmp_path):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("model.bin", b"verified")
    ref = {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "member_path": "model.bin",
           "size_bytes": 8, "sha256": hashlib.sha256(b"verified").hexdigest()}
    verify_archive(archive, ref, tmp_path / "copy.bin")
    assert (tmp_path / "copy.bin").read_bytes() == b"verified"
    with pytest.raises(ValueError):
        verify_archive(archive, dict(ref, sha256="0" * 64))
    with pytest.raises(PermissionError):
        official_records(tmp_path / "absent", tmp_path, LanguageLabelEncoder(("eng",)))
