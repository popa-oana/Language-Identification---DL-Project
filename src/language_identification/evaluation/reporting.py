"""Write reproducible paired evaluation outputs to a new directory."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from language_identification.evaluation.comparison import scope_rows, score_pairs, top_confusions
from language_identification.evaluation.bootstrap import paired_bootstrap


def write_json(path: Path, value: object) -> None:
    """Write UTF-8 JSON with finite values only."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output: Path, pairs, labels, provenance: dict, *, replicates: int = 2000) -> None:
    """Export paired rows, fixed-class metrics and paired intervals.

    The caller creates a new run directory. Existing files are never replaced.
    """
    if not output.is_dir() or any(output.iterdir()):
        raise ValueError("Reporting requires a new empty directory.")
    fields = ["sample_id", "true_label_id", "true_language", "transformer_label_id", "fasttext_label_id",
              "overlaps_official_training", "normalized_length", "effective_length"]
    write_csv(output / "paired_predictions.csv", [dict(asdict(r), true_language=labels[r.true_label_id]) for r in pairs], fields)
    for scope in ("official", "non_overlap"):
        directory = output / scope
        directory.mkdir()
        rows = scope_rows(pairs, scope)
        metrics = score_pairs(rows, len(labels))
        summary = {"scope": scope, "samples": len(rows), "models": {},
                   "truncated_samples": sum(r.normalized_length > r.effective_length for r in rows),
                   "normalized_code_points": sum(r.normalized_length for r in rows),
                   "effective_code_points": sum(r.effective_length for r in rows)}
        for name, result in zip(("transformer", "fasttext"), metrics, strict=True):
            summary["models"][name] = {k: getattr(result, k) for k in
                                       ("accuracy", "macro_f1", "macro_precision", "macro_recall")}
            per_language = [dict(asdict(item), language=labels[item.class_id]) for item in result.per_class]
            write_csv(directory / f"{name}_per_language.csv", per_language,
                      ["class_id", "language", "true_positives", "false_positives", "false_negatives",
                       "support", "precision", "recall", "f1"])
            write_csv(directory / f"{name}_confusion.csv",
                      [dict(true_language=label, **dict(zip(labels, row, strict=True)))
                       for label, row in zip(labels, result.confusion_matrix, strict=True)], ["true_language", *labels])
            for unordered, kind in ((False, "directed"), (True, "unordered")):
                write_csv(directory / f"{name}_top20_{kind}.csv", top_confusions(result, labels, unordered=unordered),
                          ["first_language", "second_language", "count"])
        write_json(directory / "summary.json", summary)
        differences = []
        for label, a, b in zip(labels, metrics[0].per_class, metrics[1].per_class, strict=True):
            differences.append({"class_id": a.class_id, "language": label, "support": a.support,
                                "precision_difference_pp": (a.precision - b.precision) * 100,
                                "recall_difference_pp": (a.recall - b.recall) * 100,
                                "f1_difference_pp": (a.f1 - b.f1) * 100})
        write_csv(directory / "per_language_differences.csv", differences,
                  ["class_id", "language", "support", "precision_difference_pp", "recall_difference_pp", "f1_difference_pp"])
        boot = paired_bootstrap(rows, len(labels), scope, replicates=replicates)
        differences = boot.pop("differences_pp")
        write_csv(directory / "bootstrap_differences.csv",
                  [{"replicate": i, "accuracy_pp": a, "macro_f1_pp": b} for i, (a, b) in enumerate(differences)],
                  ["replicate", "accuracy_pp", "macro_f1_pp"])
        write_json(directory / "paired_intervals.json", boot)
        write_csv(directory / "paired_differences.csv",
                  [dict(metric=name, **value, replicates=replicates) for name, value in boot["metrics"].items()],
                  ["metric", "transformer", "fasttext", "difference_pp", "lower_pp", "upper_pp", "replicates"])
    files = []
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append({"path": path.relative_to(output).as_posix(), "size_bytes": path.stat().st_size, "sha256": digest})
    write_json(output / "run_manifest.json", {"schema_version": 1, "provenance": provenance, "artifacts": files})
