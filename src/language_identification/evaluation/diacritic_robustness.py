"""Conservative paired Latin diacritic robustness on validation sources only."""

from __future__ import annotations

import math
import unicodedata as ud
from collections import Counter
from dataclasses import dataclass

from language_identification.evaluation.inputs import PreparedInput, escape_fasttext_prefix, prepare_input
from language_identification.evaluation.metrics import compute_classification_metrics

MIN_CHANGED = 20
CONDITIONS = ("original", "stripped")
MODELS = ("transformer", "fasttext")


def strip_latin_marks(text: str) -> str:
    """Remove Mn marks in a combining sequence headed by a named Latin letter.

    Use canonical NFD only, not compatibility transliteration; preserve other
    scripts, unattached marks, Mc/Me, and letters with no canonical decomposition.
    """
    if not isinstance(text, str):
        raise TypeError("Expected Unicode text.")
    text.encode("utf-8", errors="strict")
    result = []
    latin_base = False
    for point in ud.normalize("NFD", text):
        category = ud.category(point)
        if category.startswith("M"):
            if latin_base and category == "Mn":
                continue
        else:
            latin_base = category.startswith("L") and ud.name(point, "").startswith("LATIN ")
        result.append(point)
    return ud.normalize("NFC", "".join(result))


@dataclass(frozen=True, slots=True)
class Pair:
    sample_id: str
    true_label_id: int
    script: str
    original: PreparedInput
    stripped: PreparedInput

    @property
    def changed(self) -> bool:
        return self.original.prefix != self.stripped.prefix


def build_pairs(records, labels, scripts, *, min_changed=MIN_CHANGED):
    """Select after content-only preflight; never read official sources or predictions."""
    if type(min_changed) is not int or min_changed < 1 or len(set(labels)) != len(labels) or set(labels) != set(scripts):
        raise ValueError("Invalid selection policy or class mapping.")
    pairs, seen = [], set()
    for row in records:
        if (not row.sample_id.startswith("train:") or row.sample_id in seen
                or row.overlaps_official_training is not False or type(row.true_label_id) is not int
                or not 0 <= row.true_label_id < len(labels)):
            raise ValueError("Expected unique validation-source IDs and valid labels.")
        seen.add(row.sample_id)
        original = prepare_input(row.text)
        script = scripts[labels[row.true_label_id]]
        modified = strip_latin_marks(original.prefix) if script == "Latin" else original.prefix
        if not modified or len(modified) > len(original.prefix):
            raise ValueError("Stripped prefix violated the shared input window.")
        pairs.append(Pair(row.sample_id, row.true_label_id, script, original, PreparedInput(modified, len(modified))))
    support = Counter(p.true_label_id for p in pairs)
    changed = Counter(p.true_label_id for p in pairs if p.changed)
    classes = []
    for i, label in enumerate(labels):
        eligible = scripts[label] == "Latin" and changed[i] >= min_changed
        classes.append(dict(class_id=i, language=label, script=scripts[label], validation_support=support[i],
                            modified_prefixes=changed[i], eligible=eligible,
                            reason="eligible" if eligible else "non_latin_dominant" if scripts[label] != "Latin" else "fewer_than_minimum_changed"))
    selected_ids = {row["class_id"] for row in classes if row["eligible"]}
    selected = tuple(p for p in pairs if p.true_label_id in selected_ids)
    if not selected:
        raise ValueError("No eligible validation cohort.")
    for p in selected:
        escape_fasttext_prefix(p.original.prefix)
        escape_fasttext_prefix(p.stripped.prefix)
    return tuple(pairs), selected, classes


def prediction_rows(pairs, predictions, num_classes):
    """Require exact count and valid IDs for each model and condition."""
    keys = {f"{model}_{condition}" for model in MODELS for condition in CONDITIONS}
    if set(predictions) != keys or any(len(predictions[k]) != len(pairs) for k in keys):
        raise ValueError("Incomplete paired predictions.")
    rows = []
    for i, pair in enumerate(pairs):
        values = {k: predictions[k][i] for k in sorted(keys)}
        if any(type(x) is not int or not 0 <= x < num_classes for x in values.values()):
            raise ValueError("Invalid prediction ID.")
        rows.append(dict(sample_id=pair.sample_id, true_label_id=pair.true_label_id, modified=pair.changed,
                         original_points=pair.original.effective_length, stripped_points=pair.stripped.effective_length,
                         **values))
    return rows


def summarize(rows, labels):
    """Matched global/class metrics with the complete classifier label space."""
    if not rows or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty unique paired rows.")
    aggregate, per_language, changes = [], [], []
    for scope, cohort in (("eligible", rows), ("changed_only", [r for r in rows if r["modified"]])):
        if not cohort:
            raise ValueError("Empty changed-only cohort.")
        true = [r["true_label_id"] for r in cohort]
        changed = sum(r["modified"] for r in cohort)
        supported_ids = sorted(set(true))
        for model in MODELS:
            scores = {}
            for condition in CONDITIONS:
                pred = [r[f"{model}_{condition}"] for r in cohort]
                m = compute_classification_metrics(true, pred, len(labels))
                macro = math.fsum(m.per_class[i].f1 for i in supported_ids)/len(supported_ids)
                scores[condition] = (m, macro)
                aggregate.append(dict(scope=scope, model=model, condition=condition, samples=len(cohort),
                                      modified_samples=changed, supported_classes=len(supported_ids), accuracy=m.accuracy,
                                      macro_f1_supported=macro, macro_f1_all_labels=m.macro_f1))
            before, after = scores["original"], scores["stripped"]
            o = [r[f"{model}_original"] == y for r, y in zip(cohort, true, strict=True)]
            s = [r[f"{model}_stripped"] == y for r, y in zip(cohort, true, strict=True)]
            changes.append(dict(scope=scope, model=model, samples=len(cohort), modified_samples=changed,
                                accuracy_delta_pp=100*(after[0].accuracy-before[0].accuracy),
                                macro_f1_delta_pp=100*(after[1]-before[1]),
                                both_correct=sum(a and b for a,b in zip(o,s)), original_only=sum(a and not b for a,b in zip(o,s)),
                                stripped_only=sum(not a and b for a,b in zip(o,s)), both_wrong=sum(not a and not b for a,b in zip(o,s))))
            by_class_changed = Counter(r["true_label_id"] for r in cohort if r["modified"])
            for i in supported_ids:
                a,b=before[0].per_class[i],after[0].per_class[i]
                per_language.append(dict(scope=scope, model=model, class_id=i, language=labels[i], support=a.support,
                                         modified_samples=by_class_changed[i], original_precision=a.precision,
                                         stripped_precision=b.precision, original_recall=a.recall, stripped_recall=b.recall,
                                         recall_delta_pp=100*(b.recall-a.recall), original_f1=a.f1, stripped_f1=b.f1,
                                         f1_delta_pp=100*(b.f1-a.f1)))
    return aggregate, per_language, changes
