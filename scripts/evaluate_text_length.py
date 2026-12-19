"""Read-only preflight, cohort audit, or explicitly authorized E04 validation run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from language_identification.evaluation.held_out import (  # noqa: E402
    FREEZE_PATH, development_records, load_freeze, load_transformer, sha256_file,
    verify_archive, verify_native, verify_transformer_archive,
)
from language_identification.evaluation.reporting import write_csv, write_json  # noqa: E402
from language_identification.evaluation.text_length import (  # noqa: E402
    CHAR_LENGTHS, PROTOCOL, WORD_LENGTHS, WORD_SCRIPTS, build_sources, condition_rows,
    dominant_scripts, exact_predictions, paired_accuracy_change, summarize,
)
from language_identification.models.config import TransformerConfig  # noqa: E402
from language_identification.preprocessing.labels import LanguageLabelEncoder  # noqa: E402
from language_identification.preprocessing.vocabulary import CharacterVocabulary  # noqa: E402

CONFIG = ROOT / "configs/text_length_e04.json"
SCRIPT_TABLE = ROOT / "results/eda/tables/language_script_distribution.csv"
SCRIPT_TABLE_SHA256 = "f2acc221069a38e49bbfcb5e3a778fb4e5bf866e444ca4759e2ad575a345d8a3"
CONDITIONS = {"words": WORD_LENGTHS, "characters": (*CHAR_LENGTHS, "full_budget")}


def export_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Empty table: {path.name}.")
    write_csv(path, rows, list(rows[0]))


def inventory(output: Path, provenance: dict) -> None:
    entries = [{"path": p.relative_to(output).as_posix(), "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p)} for p in sorted(output.rglob("*")) if p.is_file()]
    write_json(output / "run_manifest.json", {"schema_version": 1, "provenance": provenance, "artifacts": entries})


def cohort_audit(output: Path, sources, labels) -> None:
    """Export all validation IDs, mutually exclusive reasons, plus class and script support."""
    rows = [{"sample_id": r.sample_id, "true_label_id": r.true_label_id, "language": labels[r.true_label_id],
             "dominant_script": r.script, "normalized_code_points": len(r.normalized), "whitespace_units": r.word_count,
             "first_50_code_points": len(" ".join(r.normalized.split(" ")[:50])) if r.word_count >= 50 else "",
             "word_status": r.word_status, "character_status": r.character_status} for r in sources]
    export_rows(output / "cohort_membership.csv", rows)
    per_class = []
    for i, label in enumerate(labels):
        members = [r for r in rows if r["true_label_id"] == i]
        if not members:
            raise ValueError("Fixed validation is missing a class.")
        counts = {"validation_support": len(members)}
        for mode, field in (("words", "word_status"), ("characters", "character_status")):
            counts.update({f"{mode}_{status}": sum(r[field] == status for r in members)
                           for status in (("eligible", "script_not_eligible", "fewer_than_50_units", "first_50_exceed_budget")
                                          if mode == "words" else ("eligible", "fewer_than_200_code_points"))})
        per_class.append(dict(class_id=i, language=label, script=members[0]["dominant_script"], **counts))
    export_rows(output / "cohort_by_language.csv", per_class)
    per_script = []
    for script in sorted({r["script"] for r in per_class}):
        group = [r for r in per_class if r["script"] == script]
        keys = [k for k in group[0] if k not in ("class_id", "language", "script")]
        per_script.append(dict(script=script, validation_classes=len(group),
                               word_classes=sum(r["words_eligible"] > 0 for r in group),
                               character_classes=sum(r["characters_eligible"] > 0 for r in group),
                               **{k: sum(r[k] for r in group) for k in keys}))
    export_rows(output / "cohort_by_script.csv", per_script)
    summary = {"validation_samples": len(rows), "validation_classes": len(labels)}
    for mode, field in (("words", "word_status"), ("characters", "character_status")):
        eligible = [r for r in rows if r[field] == "eligible"]
        support = len({r["true_label_id"] for r in eligible})
        summary[mode] = {"eligible_samples": len(eligible), "excluded_samples": len(rows) - len(eligible),
                         "excluded_fraction": (len(rows) - len(eligible)) / len(rows),
                         "eligible_classes": support, "excluded_classes": len(labels) - support,
                         "status_counts": dict(sorted(Counter(r[field] for r in rows).items()))}
    write_json(output / "cohort_summary.json", summary)
    if not all(summary[m]["eligible_samples"] for m in CONDITIONS):
        raise ValueError("At least one E04 cohort is empty.")


def run_predictions(output: Path, sources, transformer, fasttext, vocabulary, encoder) -> None:
    all_rows, aggregate, per_language, by_script, differences, model_pairs = [], [], [], [], [], []
    for mode, conditions in CONDITIONS.items():
        field = "word_status" if mode == "words" else "character_status"
        cohort = [r for r in sources if getattr(r, field) == "eligible"]
        condition_data, condition_metrics = {}, {}
        for condition in conditions:
            start = time.perf_counter()
            a, b = exact_predictions(transformer, fasttext, cohort, mode, condition, vocabulary, encoder,
                                     batch_size=PROTOCOL["batch_size"])
            rows = condition_rows(cohort, mode, condition, a, b, encoder.num_classes)
            all_rows.extend(rows)
            scores, classes = summarize(rows, encoder.num_classes)
            condition_data[str(condition)] = rows
            condition_metrics[str(condition)] = scores
            aggregate.extend(dict(mode=mode, condition=str(condition), **r) for r in scores)
            per_language.extend(dict(mode=mode, condition=str(condition), language=encoder.get_label(r["class_id"]), **r)
                                for r in classes)
            for script in sorted({r.script for r in cohort}):
                group = [r for r in rows if r["script"] == script]
                sc, _ = summarize(group, encoder.num_classes)
                by_script.extend(dict(mode=mode, condition=str(condition), dominant_script=script, **r) for r in sc)
            common = {"mode": mode, "condition": str(condition), "samples": len(rows)}
            model_pairs.append(dict(common,
                both_correct=sum(t == f == r["true_label_id"] for r, t, f in zip(rows, a, b, strict=True)),
                transformer_only_correct=sum(t == r["true_label_id"] != f for r,t,f in zip(rows,a,b,strict=True)),
                fasttext_only_correct=sum(f == r["true_label_id"] != t for r,t,f in zip(rows,a,b,strict=True)),
                both_wrong=sum(t != r["true_label_id"] and f != r["true_label_id"] for r,t,f in zip(rows,a,b,strict=True))))
            print(f"{mode}/{condition}: {len(rows)} paired rows in {time.perf_counter()-start:.1f} s", flush=True)
        ref = PROTOCOL["word_reference" if mode == "words" else "character_reference"]
        for condition in map(str, conditions):
            scores = condition_metrics[condition]
            for metric in ("accuracy", "macro_f1_supported", "macro_precision_supported", "macro_recall_supported",
                           "macro_f1_all_labels", "macro_precision_all_labels", "macro_recall_all_labels"):
                differences.append({"mode": mode, "condition": condition, "comparison": "transformer_minus_fasttext",
                                    "metric": metric, "difference_pp": 100 * (scores[0][metric] - scores[1][metric]),
                                    "both_correct": "", "condition_only_correct": "", "reference_only_correct": "", "both_wrong": ""})
                for index, model in enumerate(("transformer", "fasttext")):
                    counts = (paired_accuracy_change(condition_data[condition], condition_data[ref], model)
                              if metric == "accuracy" else {k: "" for k in ("both_correct", "condition_only_correct", "reference_only_correct", "both_wrong")})
                    differences.append(dict(mode=mode, condition=condition, comparison=f"{model}_minus_{ref}_reference",
                                            metric=metric, difference_pp=100 * (scores[index][metric] - condition_metrics[ref][index][metric]),
                                            **counts))
    for name, rows in (("paired_predictions", all_rows), ("aggregate_metrics", aggregate), ("per_language_metrics", per_language),
                       ("per_script_metrics", by_script), ("paired_differences", differences), ("model_paired_correctness", model_pairs)):
        export_rows(output / (name + ".csv"), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("transformer-archive", "fasttext-archive", "wheel"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort-audit", type=Path, help="Prior reviewed cohort-audit output for execution")
    parser.add_argument("--require-native", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-validation", action="store_true")
    mode.add_argument("--execute-validation", action="store_true")
    args = parser.parse_args()
    active = args.inspect_validation or args.execute_validation
    if active and (not args.data_root or not args.output):
        parser.error("Validation mode requires --data-root and a fresh external --output.")
    if args.execute_validation and not args.cohort_audit:
        parser.error("Execution requires the separately reviewed --cohort-audit directory.")
    if args.output and (args.output.exists() or ROOT == args.output.resolve() or ROOT in args.output.resolve().parents):
        parser.error("Output must be a new directory outside the repository.")
    if json.loads(CONFIG.read_text(encoding="utf-8-sig")) != PROTOCOL:
        raise ValueError("E04 configuration differs from the frozen protocol.")
    if sha256_file(SCRIPT_TABLE) != SCRIPT_TABLE_SHA256:
        raise ValueError("The approved EDA script table has changed.")
    freeze = load_freeze(ROOT)
    verify_transformer_archive(args.transformer_archive, freeze)
    verify_archive(args.fasttext_archive, freeze["fasttext"]["artifact"])
    if sha256_file(args.wheel) != freeze["fasttext"]["wheel_sha256"]:
        raise ValueError("Wheel fingerprint mismatch.")
    with ZipFile(args.wheel) as archive:
        members = [n for n in archive.namelist() if n.startswith("fasttext_pybind.") and n.endswith(".so")]
        if len(members) != 1 or hashlib.sha256(archive.read(members[0])).hexdigest() != freeze["fasttext"]["binding_sha256"]:
            raise ValueError("Native extension fingerprint mismatch.")
    native = verify_native(args.wheel, freeze) if args.require_native or args.execute_validation else None
    encoder = LanguageLabelEncoder.load(ROOT / "results/preprocessing/full/label_encoder.json")
    vocabulary = CharacterVocabulary.load(ROOT / "results/preprocessing/full/vocabulary.json")
    config = TransformerConfig.load(ROOT / "results/training/experiments/full/transformer_full_tiny_seed42_run001/model_config.json")
    if encoder.num_classes != 235 or len(vocabulary) != config.vocab_size or config.num_classes != 235 or config.max_length != 512:
        raise ValueError("Frozen mappings do not match model configuration.")
    labels = tuple(encoder.get_label(i) for i in range(encoder.num_classes))
    scripts = dominant_scripts(SCRIPT_TABLE, labels)
    print(json.dumps({"preflight": "passed", "word_script_eligible_classes": sum(s in WORD_SCRIPTS for s in scripts.values()),
                      "native_import_checked": native is not None, "official_source_accessed": False,
                      "validation_source_accessed": active}, indent=2))
    if not active:
        return
    records = development_records(args.data_root, ROOT, encoder)
    sources = build_sources(records, labels, scripts)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    provenance = {"scope": "validation", "protocol": PROTOCOL, "config_sha256": sha256_file(CONFIG),
                  "freeze_sha256": sha256_file(ROOT / FREEZE_PATH), "eda_sha256": SCRIPT_TABLE_SHA256,
                  "model_identities": {"transformer": freeze["transformer"]["approved_reference"]["artifact"],
                                       "fasttext": freeze["fasttext"]["artifact"]},
                  "development_source_sha256": {n: freeze["dataset"]["source_file_sha256"][n] for n in ("x_train.txt", "y_train.txt")},
                  "manifest_sha256": sha256_file(ROOT / "data/splits/train_validation_manifest.csv"),
                  "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                  "logical_cpus": os.cpu_count(), "native": native,
                  "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted((ROOT / "src").rglob("*.py"))},
                  "entrypoint_sha256": sha256_file(Path(__file__)), "official_source_accessed": False}
    try:
        cohort_audit(output, sources, labels)
        if args.execute_validation:
            prior = args.cohort_audit.resolve()
            prior_manifest = json.loads((prior / "run_manifest.json").read_text(encoding="utf-8"))
            if prior_manifest["provenance"]["scope"] != "validation" or prior_manifest["provenance"]["execution"] != "cohort_audit" or prior_manifest["provenance"]["config_sha256"] != provenance["config_sha256"]:
                raise ValueError("Prior audit is not the matching E04 cohort audit.")
            for entry in prior_manifest["artifacts"]:
                if entry["path"] not in ("cohort_membership.csv", "cohort_by_language.csv", "cohort_by_script.csv", "cohort_summary.json"):
                    raise ValueError("Unexpected audit member.")
                if sha256_file(prior / entry["path"]) != entry["sha256"]:
                    raise ValueError("Prior cohort audit checksum mismatch.")
            for p in sorted(output.iterdir()):
                if sha256_file(p) != sha256_file(prior / p.name):
                    raise ValueError("Cohort changed since audit.")
            import numpy as np
            import torch
            import fasttext
            from language_identification.baselines.fasttext import validate_model_labels
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            provenance.update(execution="inference", numpy=np.__version__, torch=torch.__version__,
                              cohort_audit_manifest_sha256=sha256_file(prior / "run_manifest.json"))
            with tempfile.TemporaryDirectory(prefix="e04-models-") as temp:
                checkpoint, binary = Path(temp)/"transformer.pt", Path(temp)/"fasttext.bin"
                verify_archive(args.transformer_archive, freeze["transformer"]["approved_reference"]["artifact"], checkpoint)
                verify_archive(args.fasttext_archive, freeze["fasttext"]["artifact"], binary)
                transformer = load_transformer(checkpoint, freeze, config)
                ft = fasttext.load_model(str(binary))
                validate_model_labels(ft, encoder)
                run_predictions(output, sources, transformer, ft, vocabulary, encoder)
        else:
            provenance["execution"] = "cohort_audit"
        inventory(output, provenance)
    except Exception as exc:
        write_json(output / "failure.json", {"error_type": type(exc).__name__, "error": str(exc), "automatic_retry": False})
        raise
    print(output / "run_manifest.json")


if __name__ == "__main__":
    main()
