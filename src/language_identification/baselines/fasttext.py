"""Configuration, corpus preparation and fixed-label FastText predictions."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from importlib import metadata
from pathlib import Path
from typing import Any

from language_identification.data.manifests import DatasetSubset
from language_identification.evaluation.inputs import (
    LABEL_PREFIX, PreparedInput, escape_fasttext_prefix, prepare_input,
)
from language_identification.evaluation.metrics import (
    ClassificationMetrics, compute_classification_metrics,
)
from language_identification.preprocessing.labels import LanguageLabelEncoder
from language_identification.preprocessing.normalization import compute_normalized_hash


FASTTEXT_VERSION = "0.9.3"


@dataclass(frozen=True, slots=True)
class FastTextConfig:
    """Explicit supervised arguments; no pretrained vectors or autotuning."""

    dim: int
    lr: float
    epoch: int
    wordNgrams: int
    minn: int
    maxn: int
    bucket: int
    loss: str
    thread: int
    seed: int

    def __post_init__(self) -> None:
        for name in ("dim", "epoch", "wordNgrams", "minn", "maxn", "bucket", "thread"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"{name} must be a positive signed 32-bit integer.")
        if self.minn > self.maxn:
            raise ValueError("minn must not exceed maxn.")
        if type(self.lr) not in (int, float) or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive.")
        if self.loss not in ("softmax", "hs"):
            raise ValueError("Supported single-label losses are softmax and hs.")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**31 - 1:
            raise ValueError("seed must be a nonnegative signed 32-bit integer.")

    def arguments(self) -> dict[str, Any]:
        """Return the complete explicitly controlled native training arguments."""
        return {
            **{field.name: getattr(self, field.name) for field in fields(self)},
            "minCount": 1, "minCountLabel": 1, "ws": 5, "neg": 5,
            "lrUpdateRate": 100, "t": 1e-4, "label": LABEL_PREFIX,
            "verbose": 2, "pretrainedVectors": "", "autotuneValidationFile": "",
        }


def load_candidates(path: Path) -> dict[str, FastTextConfig]:
    """Read a nonempty, named candidate set with exact configuration fields."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate configuration key: {key!r}.")
            result[key] = value
        return result

    payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Expected a nonempty candidate mapping.")
    candidates = {}
    expected = {field.name for field in fields(FastTextConfig)}
    for name, config in payload.items():
        if not name or not all(c in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
            raise ValueError(f"Invalid candidate name: {name!r}.")
        if not isinstance(config, dict) or set(config) != expected:
            raise ValueError(f"Invalid configuration fields for {name}.")
        candidates[name] = FastTextConfig(**config)
    return candidates


def load_backend() -> Any:
    """Import only the documented upstream binding; do not silently substitute."""
    try:
        version = metadata.version("fasttext")
        import fasttext
    except (ImportError, metadata.PackageNotFoundError) as exc:
        raise RuntimeError(f"Install and validate fasttext=={FASTTEXT_VERSION} first.") from exc
    if version != FASTTEXT_VERSION:
        raise RuntimeError(f"Expected fasttext {FASTTEXT_VERSION}, found {version}.")
    return fasttext


def encode_label(code: str, encoder: LanguageLabelEncoder) -> str:
    """Serialize a known WiLI language code as exactly one FastText label."""
    encoder.get_id(code)
    return LABEL_PREFIX + code


def decode_label(label: str, encoder: LanguageLabelEncoder) -> int:
    """Map a native label into the immutable shared class order."""
    if not isinstance(label, str) or not label.startswith(LABEL_PREFIX):
        raise ValueError(f"Invalid FastText label: {label!r}.")
    return encoder.get_id(label[len(LABEL_PREFIX):])


@dataclass(frozen=True, slots=True)
class DevelopmentRecord:
    """An ID-linked normalized prefix with its true label ID."""

    sample_id: str
    true_label_id: int
    text: PreparedInput


def prepare_subset(subset: DatasetSubset, encoder: LanguageLabelEncoder) -> tuple[DevelopmentRecord, ...]:
    """Check every original normalized hash and prepare the fixed input budget."""
    records = []
    for item in subset.samples:
        sample = item.sample
        if compute_normalized_hash(sample.text) != item.normalized_hash:
            raise ValueError(f"Normalized hash mismatch: {sample.sample_id}.")
        try:
            text = prepare_input(sample.text)
            escape_fasttext_prefix(text.prefix)
            label_id = encoder.get_id(sample.label)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Invalid input for {sample.sample_id}: {exc}") from exc
        records.append(DevelopmentRecord(sample.sample_id, label_id, text))
    return tuple(records)


def write_corpus(path: Path, records: Sequence[DevelopmentRecord], encoder: LanguageLabelEncoder) -> str:
    """Write new UTF-8/LF labeled lines in record order and return their SHA-256."""
    if not records:
        raise ValueError("Cannot write an empty corpus.")
    digest = hashlib.sha256()
    with path.open("xb") as stream:
        for record in records:
            label = encode_label(encoder.get_label(record.true_label_id), encoder)
            line = f"{label} {escape_fasttext_prefix(record.text.prefix)}\n".encode("utf-8")
            stream.write(line)
            digest.update(line)
    return digest.hexdigest()


def validate_model_labels(model: Any, encoder: LanguageLabelEncoder) -> None:
    """Require every fixed label exactly once in the trained native model."""
    ids = [decode_label(label, encoder) for label in model.get_labels()]
    if sorted(ids) != list(range(encoder.num_classes)):
        raise ValueError("FastText model label membership does not match the saved encoder.")


def predict_ids(model: Any, records: Sequence[DevelopmentRecord], encoder: LanguageLabelEncoder,
                *, batch_size: int = 128) -> tuple[int, ...]:
    """Resolve exact score ties by lowest shared ID using complete native scores.

    The list prediction API also avoids the scalar NumPy copy=False path.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive.")
    validate_model_labels(model, encoder)
    predictions = []
    for start in range(0, len(records), batch_size):
        batch = [escape_fasttext_prefix(row.text.prefix) for row in records[start:start + batch_size]]
        labels, scores = model.predict(batch, k=encoder.num_classes, threshold=0.0)
        if len(labels) != len(batch) or len(scores) != len(batch):
            raise ValueError("FastText prediction count mismatch.")
        for row_labels, row_scores in zip(labels, scores, strict=True):
            ids = [decode_label(label, encoder) for label in row_labels]
            if sorted(ids) != list(range(encoder.num_classes)) or len(row_scores) != len(ids):
                raise ValueError("Incomplete or invalid FastText class scores.")
            values = [float(score) for score in row_scores]
            if any(not math.isfinite(value) for value in values):
                raise ValueError("Nonfinite FastText score.")
            predictions.append(min(zip(values, ids, strict=True), key=lambda x: (-x[0], x[1]))[1])
    return tuple(predictions)


def validation_metrics(records: Sequence[DevelopmentRecord], predictions: Sequence[int],
                       encoder: LanguageLabelEncoder) -> ClassificationMetrics:
    """Evaluate top-1 validation predictions in the fixed class space."""
    if len({record.sample_id for record in records}) != len(records):
        raise ValueError("Duplicate validation sample IDs.")
    return compute_classification_metrics([row.true_label_id for row in records], predictions, encoder.num_classes)
