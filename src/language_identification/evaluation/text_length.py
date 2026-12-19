"""Validation-only paired prefix cohorts and exact-prefix prediction for E04."""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from language_identification.evaluation.comparison import EvaluationRecord
from language_identification.evaluation.inputs import MAX_CODE_POINTS, PreparedInput, escape_fasttext_prefix
from language_identification.evaluation.metrics import compute_classification_metrics
from language_identification.preprocessing.normalization import normalize_text

WORD_LENGTHS = (1, 3, 5, 10, 20, 50)
CHAR_LENGTHS = (10, 25, 50, 100, 200)
WORD_SCRIPTS = frozenset({"Latin", "Cyrillic", "Greek"})
PROTOCOL = {
    "schema_version": 1, "experiment": "E04", "scope": "validation",
    "word_lengths": list(WORD_LENGTHS), "character_lengths": list(CHAR_LENGTHS),
    "word_dominant_scripts": sorted(WORD_SCRIPTS), "max_code_points": MAX_CODE_POINTS,
    "character_reference": "full_budget", "word_reference": "50",
    "batch_size": 32, "device": "cpu", "precision": "fp32", "threads": 1,
}


def dominant_scripts(path: Path, labels: Sequence[str]) -> dict[str, str]:
    """Use observed official-training letter counts, not held-out predictions."""
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            code, script, count = row["label"], row["script"], int(row["letter_frequency"])
            if code not in labels or not script or count < 0 or script in counts[code]:
                raise ValueError("Invalid or duplicate EDA script entry.")
            counts[code][script] = count
    if set(counts) != set(labels) or any(max(c.values()) <= 0 for c in counts.values()):
        raise ValueError("EDA script coverage must match the complete label mapping.")
    return {code: min(counts[code], key=lambda s: (-counts[code][s], s)) for code in labels}


@dataclass(frozen=True, slots=True)
class Source:
    sample_id: str
    true_label_id: int
    script: str
    normalized: str
    word_status: str
    character_status: str

    @property
    def word_count(self) -> int:
        return len(self.normalized.split(" "))

    def prefix(self, mode: str, length: int | str) -> PreparedInput:
        """Do not normalize again: a character prefix may end in a space."""
        if mode == "words" and self.word_status == "eligible" and type(length) is int and length in WORD_LENGTHS:
            text = " ".join(self.normalized.split(" ")[:length])
        elif mode == "characters" and self.character_status == "eligible":
            if length == "full_budget":
                text = self.normalized[:MAX_CODE_POINTS]
            elif type(length) is int and length in CHAR_LENGTHS:
                text = self.normalized[:length]
            else:
                raise ValueError("Invalid character condition.")
        else:
            raise ValueError("Invalid condition or ineligible sample.")
        escape_fasttext_prefix(text)  # Reject unsupported transport before inference.
        return PreparedInput(text, len(self.normalized))


def build_sources(records: Sequence[EvaluationRecord], labels: Sequence[str], scripts: dict[str, str]) -> tuple[Source, ...]:
    """Choose both fixed cohorts using only normalized source content and EDA scripts."""
    if not labels or len(set(labels)) != len(labels) or set(scripts) != set(labels):
        raise ValueError("Invalid label or script mapping.")
    result, seen = [], set()
    for row in records:
        if (not row.sample_id.startswith("train:") or row.sample_id in seen
                or row.overlaps_official_training is not False
                or type(row.true_label_id) is not int or not 0 <= row.true_label_id < len(labels)):
            raise ValueError("Expected unique development-source IDs and valid labels.")
        seen.add(row.sample_id)
        text = normalize_text(row.text)
        text.encode("utf-8", errors="strict")
        if not text:
            raise ValueError("Empty normalized validation source.")
        script = scripts[labels[row.true_label_id]]
        words = text.split(" ")
        if script not in WORD_SCRIPTS:
            word_status = "script_not_eligible"
        elif len(words) < WORD_LENGTHS[-1]:
            word_status = "fewer_than_50_units"
        elif len(" ".join(words[:WORD_LENGTHS[-1]])) > MAX_CODE_POINTS:
            word_status = "first_50_exceed_budget"
        else:
            word_status = "eligible"
        char_status = "eligible" if len(text) >= CHAR_LENGTHS[-1] else "fewer_than_200_code_points"
        source = Source(row.sample_id, row.true_label_id, script, text, word_status, char_status)
        # Fail before any prediction for any unsupported transport, never drop rows silently.
        for mode, conditions, status in (("words", WORD_LENGTHS, word_status),
                                         ("characters", (*CHAR_LENGTHS, "full_budget"), char_status)):
            if status == "eligible":
                for condition in conditions:
                    source.prefix(mode, condition)
        result.append(source)
    if not result:
        raise ValueError("Validation source is empty.")
    return tuple(result)


def exact_predictions(model, fasttext_model, cohort: Sequence[Source], mode: str, condition: int | str,
                      vocabulary, encoder, *, batch_size: int = 32):
    """Predict exactly the same prebuilt code-point prefix with both frozen models."""
    import torch
    from language_identification.baselines.fasttext import DevelopmentRecord, predict_ids
    from language_identification.data.collation import collate_token_sequences

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Transformer must run on CPU in FP32.")
    prepared = [DevelopmentRecord(r.sample_id, r.true_label_id, r.prefix(mode, condition)) for r in cohort]
    transformer = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(prepared), batch_size):
            batch = prepared[offset:offset + batch_size]
            ids = [[vocabulary.get_id(c) for c in row.text.prefix] for row in batch]
            padded = collate_token_sequences(ids, vocab_size=len(vocabulary), max_length=MAX_CODE_POINTS)
            logits = model(torch.tensor(padded.input_ids, dtype=torch.long),
                           torch.tensor(padded.attention_mask, dtype=torch.bool))
            if logits.shape != (len(batch), encoder.num_classes) or not torch.isfinite(logits).all():
                raise ValueError("Invalid Transformer logits.")
            transformer.extend(logits.argmax(dim=1).tolist())
    fasttext = predict_ids(fasttext_model, prepared, encoder, batch_size=batch_size)
    return tuple(transformer), fasttext


def condition_rows(cohort: Sequence[Source], mode: str, condition: int | str, a: Sequence[int], b: Sequence[int],
                   num_classes: int) -> list[dict]:
    """Audit records with no text; reject invalid prediction counts and IDs."""
    if not cohort or len(a) != len(cohort) or len(b) != len(cohort):
        raise ValueError("Incomplete paired predictions.")
    result = []
    for row, t, f in zip(cohort, a, b, strict=True):
        if any(type(x) is not int or not 0 <= x < num_classes for x in (t, f)):
            raise ValueError("Invalid predicted label.")
        prefix = row.prefix(mode, condition)
        result.append({"mode": mode, "condition": str(condition), "sample_id": row.sample_id,
                       "true_label_id": row.true_label_id, "script": row.script,
                       "effective_code_points": prefix.effective_length,
                       "transformer_label_id": t, "fasttext_label_id": f})
    return result


def summarize(rows: Sequence[dict], num_classes: int) -> tuple[list[dict], list[dict]]:
    """All-label and supported-label macro scores, without restricting output labels."""
    truth = [r["true_label_id"] for r in rows]
    common = {"samples": len(rows), "supported_classes": len(set(truth)),
              "mean_effective_code_points": math.fsum(r["effective_code_points"] for r in rows) / len(rows),
              "min_effective_code_points": min(r["effective_code_points"] for r in rows),
              "max_effective_code_points": max(r["effective_code_points"] for r in rows)}
    aggregate, per_class = [], []
    for model in ("transformer", "fasttext"):
        metrics = compute_classification_metrics(truth, [r[model + "_label_id"] for r in rows], num_classes)
        supported = [m for m in metrics.per_class if m.support]
        scores = {"accuracy": metrics.accuracy}
        for name in ("precision", "recall", "f1"):
            scores["macro_" + name + "_all_labels"] = getattr(metrics, "macro_" + name)
            scores["macro_" + name + "_supported"] = math.fsum(getattr(m, name) for m in supported) / len(supported)
        aggregate.append(dict(common, model=model, **scores))
        per_class.extend(dict(model=model, class_id=m.class_id, support=m.support,
                              tp=m.true_positives, fp=m.false_positives, fn=m.false_negatives,
                              precision=m.precision, recall=m.recall, f1=m.f1) for m in metrics.per_class)
    return aggregate, per_class


def paired_accuracy_change(rows: Sequence[dict], reference: Sequence[dict], model: str) -> dict:
    """Matched counts for a shorter condition against its same-cohort reference."""
    a = {r["sample_id"]: r for r in rows}
    b = {r["sample_id"]: r for r in reference}
    if not a or len(a) != len(rows) or len(b) != len(reference) or a.keys() != b.keys():
        raise ValueError("Conditions must contain the same unique IDs.")
    counts = Counter()
    for key, row in a.items():
        other = b[key]
        if row["true_label_id"] != other["true_label_id"]:
            raise ValueError("True labels changed across conditions.")
        first = row[model + "_label_id"] == row["true_label_id"]
        second = other[model + "_label_id"] == other["true_label_id"]
        counts[first, second] += 1
    return {"both_correct": counts[True, True], "condition_only_correct": counts[True, False],
            "reference_only_correct": counts[False, True], "both_wrong": counts[False, False]}
