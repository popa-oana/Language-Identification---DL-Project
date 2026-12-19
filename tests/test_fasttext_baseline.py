"""Synthetic checks for the Stage 6.12 development-only baseline."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from language_identification.baselines.fasttext import (
    DevelopmentRecord, FastTextConfig, decode_label, encode_label, load_backend,
    load_candidates, predict_ids, prepare_subset, validation_metrics, write_corpus,
)
from language_identification.baselines.fasttext_runner import (
    PROJECT_ROOT, effective_arguments, extract_training_files, fingerprint, native_smoke_check,
    prepare_development, write_integrity_manifest,
)
from language_identification.data.manifests import (
    ManifestError, ManifestKind, load_manifest, select_development_subsets,
)
from language_identification.data.wili import load_wili_partition
from language_identification.evaluation.inputs import escape_fasttext_prefix, prepare_input
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash


ENCODER = LanguageLabelEncoder(("eng", "nan", "zh-yue"))
CONFIG = FastTextConfig(64, 0.3, 25, 1, 2, 5, 200_000, "softmax", 1, 42)


@pytest.mark.parametrize("text,prefix,length", [
    (" e\u0301\t漢字\n🙂  ", "é 漢字 🙂", 6),
    ("🙂" * 513, "🙂" * 512, 513),
    ("a" * 511 + " b", "a" * 511 + " ", 513),
    ("e\u0301" * 513, "é" * 512, 513),
    ("İ ß 漢字", "İ ß 漢字", 6),
])
def test_normalization_and_codepoint_budget(text, prefix, length):
    result = prepare_input(text)
    assert result.prefix == prefix
    assert result.normalized_length == length
    assert result.effective_length == len(prefix)


@pytest.mark.parametrize("value", ["", "\t\n \u00a0", "\ud800", "a" * 513 + "\udfff"])
def test_invalid_or_empty_input(value):
    with pytest.raises(ValueError):
        prepare_input(value)


@pytest.mark.parametrize("prefix,expected", [
    ("__label__eng </s> \\word", "\\__label__eng \\</s> \\\\word"),
    ("literal__label__eng </s>x", "literal__label__eng </s>x"),
    ("\\__label__eng", "\\\\__label__eng"),
    ("a ", "a "),
    ("漢字 😊 é", "漢字 😊 é"),
])
def test_reserved_tokens_are_escaped_reversibly(prefix, expected):
    serialized = escape_fasttext_prefix(prefix)
    assert serialized == expected
    assert " ".join(token[1:] if token.startswith("\\") else token for token in serialized.split(" ")) == prefix


@pytest.mark.parametrize("prefix", ["a\x00__label__eng", "a\nlabel", "a\tlabel", "", "a" * 513])
def test_unsupported_transport_fails_closed(prefix):
    with pytest.raises(ValueError):
        escape_fasttext_prefix(prefix)


@pytest.mark.parametrize("code", ENCODER.id_to_label)
def test_label_conversion(code):
    assert decode_label(encode_label(code, ENCODER), ENCODER) == ENCODER.get_id(code)


@pytest.mark.parametrize("label", ["eng", "__label__missing", "__label__", "__label__eng extra"])
def test_invalid_native_labels(label):
    with pytest.raises((ValueError, KeyError)):
        decode_label(label, ENCODER)


@pytest.mark.parametrize("field,value", [("dim", 0), ("lr", float("nan")), ("lr", True), ("lr", 0),
    ("epoch", 1.5), ("wordNgrams", 0), ("minn", 6), ("maxn", 0), ("bucket", 0),
    ("loss", "ns"), ("thread", True), ("seed", -1), ("seed", 2**31)])
def test_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        replace(CONFIG, **{field: value})


def test_declared_configurations():
    configs = load_candidates(PROJECT_ROOT / "configs/fasttext_candidates.json")
    assert configs["ft_base"] == CONFIG
    assert configs["ft_word_bigram"] == replace(CONFIG, wordNgrams=2)
    assert configs["ft_larger_bucket"] == replace(CONFIG, bucket=500_000)
    assert CONFIG.arguments()["pretrainedVectors"] == ""
    assert CONFIG.arguments()["autotuneValidationFile"] == ""


def test_invalid_candidate_json(tmp_path):
    path = tmp_path / "candidates.json"
    path.write_text('{"a": {}, "a": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_candidates(path)


def _development_fixture(root: Path):
    texts = ["English", "漢字", "Other", "中文", "Validation"]
    labels = ["eng", "nan", "eng", "zh-yue", "nan"]
    (root / "x_train.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    (root / "y_train.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    path = root / "manifest.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "label", "normalized_hash", "partition"))
        for i in reversed(range(len(texts))):
            writer.writerow((f"train:{i+1:06d}", labels[i], compute_normalized_hash(texts[i]), "validation" if i in (0, 4) else "train"))
    return path, load_wili_partition(root, "train")


def test_development_alignment_without_test_files(tmp_path):
    path, source = _development_fixture(tmp_path)
    training, validation = select_development_subsets(load_manifest(path, ManifestKind.FULL_TRAIN_VALIDATION), source)
    rows = prepare_subset(training, ENCODER)
    assert [row.sample_id for row in rows] == ["train:000002", "train:000003", "train:000004"]
    assert [row.true_label_id for row in rows] == [1, 0, 2]
    assert [row.sample_id for row in prepare_subset(validation, ENCODER)] == ["train:000001", "train:000005"]
    assert not (tmp_path / "x_test.txt").exists()


@pytest.mark.parametrize("mutation", ["label", "missing", "hash"])
def test_manifest_mismatch(tmp_path, mutation):
    path, source = _development_fixture(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if mutation == "label":
        lines[1] = lines[1].replace(",nan,", ",eng,")
    elif mutation == "missing":
        lines.pop()
    else:
        fields = lines[1].split(",")
        fields[2] = "0" * 64
        lines[1] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = load_manifest(path, ManifestKind.FULL_TRAIN_VALIDATION)
    if mutation == "hash":
        _, validation = select_development_subsets(manifest, source)
        with pytest.raises(ValueError, match="hash mismatch"):
            prepare_subset(validation, ENCODER)
    else:
        with pytest.raises(ManifestError):
            select_development_subsets(manifest, source)


def test_corpus_exact_bytes_and_no_overwrite(tmp_path):
    row = DevelopmentRecord("train:000001", 1, prepare_input("é __label__eng </s> \\字"))
    path = tmp_path / "corpus.txt"
    expected = "__label__nan é \\__label__eng \\</s> \\\\字\n".encode("utf-8")
    assert write_corpus(path, [row], ENCODER) == hashlib.sha256(expected).hexdigest()
    assert path.read_bytes() == expected
    with pytest.raises(FileExistsError):
        write_corpus(path, [row], ENCODER)


class SyntheticModel:
    def get_labels(self):
        return ["__label__zh-yue", "__label__nan", "__label__eng"]

    def predict(self, batch, *, k, threshold):
        assert isinstance(batch, list) and k == 3 and threshold == 0
        return [self.get_labels() for _ in batch], [[0.4, 0.1, 0.4] for _ in batch]


def test_complete_scores_ties_and_metrics():
    rows = [DevelopmentRecord(f"train:{i:06d}", label, prepare_input("example")) for i, label in enumerate([0, 1, 1], 1)]
    predictions = predict_ids(SyntheticModel(), rows, ENCODER, batch_size=2)
    assert predictions == (0, 0, 0)
    metrics = validation_metrics(rows, predictions, ENCODER)
    assert metrics.accuracy == pytest.approx(1/3)
    assert metrics.macro_f1 == pytest.approx(1/6)
    assert metrics.confusion_matrix == ((1, 0, 0), (2, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="Duplicate"):
        validation_metrics([rows[0], rows[0]], [0, 0], ENCODER)


def test_archive_extracts_only_training(tmp_path):
    archive = tmp_path / "wili.zip"
    with ZipFile(archive, "w") as stream:
        for name in ("x_train.txt", "y_train.txt", "x_test.txt", "y_test.txt"):
            stream.writestr(name, name)
    destination = tmp_path / "source"
    destination.mkdir()
    extract_training_files(archive, destination)
    assert {p.name for p in destination.iterdir()} == {"x_train.txt", "y_train.txt"}
    assert (destination / "x_train.txt").read_text() == "x_train.txt"


def test_verified_development_pipeline_synthetic(tmp_path, monkeypatch):
    from language_identification.baselines import fasttext_runner

    project = tmp_path / "project"
    data = tmp_path / "source"
    data.mkdir()
    manifest = project / "data/splits/train_validation_manifest.csv"
    manifest.parent.mkdir(parents=True)
    # Both synthetic partitions must include every retained label for this test.
    texts = ["English", "Other", "漢字", "中文", "Lang A", "Lang B"]
    labels = ["eng", "eng", "nan", "nan", "zh-yue", "zh-yue"]
    (data / "x_train.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    (data / "y_train.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "label", "normalized_hash", "partition"))
        for i, (text, label) in enumerate(zip(texts, labels, strict=True)):
            writer.writerow((f"train:{i+1:06d}", label, compute_normalized_hash(text), "train" if i % 2 == 0 else "validation"))
    preprocessing = project / "results/preprocessing"
    config = preprocessing / "metadata/experiment_config.json"
    encoder = preprocessing / "full/label_encoder.json"
    config.parent.mkdir(parents=True)
    encoder.parent.mkdir()
    ENCODER.save(encoder)
    config.write_text(json.dumps({"dataset": {
        "archive_md5": "0" * 32,
        "manifest_checksums": {"data/splits/train_validation_manifest.csv": {"sha256": fingerprint(manifest), "size_bytes": manifest.stat().st_size}},
        "source_file_sha256": {name: fingerprint(data / name) for name in ("x_train.txt", "y_train.txt")},
    }}), encoding="utf-8")
    (preprocessing / "export_manifest.json").write_text(json.dumps({"artifacts": [
        {"path": p.relative_to(preprocessing).as_posix(), "sha256": fingerprint(p), "size_bytes": p.stat().st_size}
        for p in (config, encoder)
    ]}), encoding="utf-8")
    monkeypatch.setattr(fasttext_runner, "EXPECTED_COUNTS", (3, 3, 3))
    prepared = prepare_development(data, project)
    assert [row.sample_id for row in prepared.training] == ["train:000001", "train:000003", "train:000005"]
    assert [row.sample_id for row in prepared.validation] == ["train:000002", "train:000004", "train:000006"]
    assert prepared.provenance["official_test_used"] is False
    (data / "x_train.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        prepare_development(data, project)


def test_incomplete_native_scores_rejected():
    class IncompleteModel(SyntheticModel):
        def predict(self, batch, **kwargs):
            return [["__label__eng"]], [[1.0]]

    with pytest.raises(ValueError, match="Incomplete"):
        predict_ids(IncompleteModel(), [DevelopmentRecord("train:000001", 0, prepare_input("text"))], ENCODER)


def test_effective_arguments_are_checked():
    from types import SimpleNamespace

    native = SimpleNamespace(**CONFIG.arguments())
    model = SimpleNamespace(f=SimpleNamespace(getArgs=lambda: native))
    assert effective_arguments(model, CONFIG)["seed"] == 42
    native.seed = 0
    with pytest.raises(ValueError, match="seed"):
        effective_arguments(model, CONFIG)


def test_integrity_inventory(tmp_path):
    path = tmp_path / "run.log"
    path.write_bytes(b"complete\n")
    write_integrity_manifest(tmp_path, exit_code=0)
    manifest = json.loads((tmp_path / "integrity_manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["artifacts"][0]["relative_path"] == "run.log"
    assert manifest["artifacts"][0]["sha256"] == fingerprint(path)
    assert manifest["artifacts"][0]["size_bytes"] == len(path.read_bytes())


def test_native_save_load_and_reserved_tokens():
    pytest.importorskip("fasttext", reason="Optional native FastText binding is not installed")
    native_smoke_check(load_backend())
