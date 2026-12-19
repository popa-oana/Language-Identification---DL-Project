"""Audit and visualize E04 from archived predictions without running either model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA256 = "a099ca4a8bd632e16dc3286b2b52dc86526052bf9a4ff13e6370fd79414391c7"
COHORT_SHA256 = "e631dab148d9efedda3a7eb0d0b4662359010cc77e56f6225cee3b6fd315e768"
CONDITIONS = {"words": ("1", "3", "5", "10", "20", "50"),
              "characters": ("10", "25", "50", "100", "200", "full_budget")}
REFERENCES = {"words": "50", "characters": "full_budget"}
MODELS = ("transformer", "fasttext")
METRICS = ("accuracy", "macro_f1_supported", "macro_precision_supported", "macro_recall_supported",
           "macro_f1_all_labels", "macro_precision_all_labels", "macro_recall_all_labels")
LABEL_COUNT = 235
TOLERANCE = 1e-12
RUN = "validation-e04-run001/"
AUDIT = "approved-cohort-audit/"
AGGREGATES = ("aggregate_metrics.csv", "per_language_metrics.csv", "per_script_metrics.csv",
              "paired_differences.csv", "model_paired_correctness.csv", "cohort_by_language.csv",
              "cohort_by_script.csv", "cohort_summary.json")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(data: bytes):
    return json.loads(data.decode("utf-8-sig"))


def csv_rows(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: str | float, context: str) -> None:
    require(math.isclose(actual, float(expected), rel_tol=0, abs_tol=TOLERANCE),
            f"Metric mismatch: {context}: {actual} != {expected}")


def scores(truth: np.ndarray, predicted: np.ndarray, lengths: np.ndarray, classes: int) -> tuple[dict, list[dict]]:
    """Independent count-based metrics, including predictions outside supported classes."""
    require(len(truth) > 0 and len(truth) == len(predicted) == len(lengths), "Invalid score inputs.")
    require(bool(np.all((truth >= 0) & (truth < classes) & (predicted >= 0) & (predicted < classes))),
            "Class ID out of range.")
    support = np.bincount(truth, minlength=classes)
    predicted_count = np.bincount(predicted, minlength=classes)
    tp = np.bincount(truth[truth == predicted], minlength=classes)
    fp, fn = predicted_count - tp, support - tp
    divide = lambda a, b: np.divide(a, b, out=np.zeros(classes, dtype=float), where=b != 0)
    precision, recall, f1 = divide(tp, predicted_count), divide(tp, support), divide(2 * tp, 2 * tp + fp + fn)
    mask = support > 0
    aggregate = {"samples": len(truth), "supported_classes": int(mask.sum()),
                 "mean_effective_code_points": float(lengths.mean()),
                 "min_effective_code_points": int(lengths.min()), "max_effective_code_points": int(lengths.max()),
                 "accuracy": float(tp.sum() / len(truth))}
    for name, values in (("precision", precision), ("recall", recall), ("f1", f1)):
        aggregate[f"macro_{name}_all_labels"] = float(values.mean())
        aggregate[f"macro_{name}_supported"] = float(values[mask].mean())
    per_class = [{"class_id": i, "support": int(support[i]), "tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i]),
                  "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                 for i in range(classes)]
    return aggregate, per_class


def correctness(truth: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[int, int, int, int]:
    """Count both correct, first only, second only and both wrong."""
    require(len(truth) == len(first) == len(second), "Unmatched paired predictions.")
    a, b = first == truth, second == truth
    return tuple(int(np.count_nonzero(x)) for x in (a & b, a & ~b, ~a & b, ~a & ~b))


def verify_inventory(files: dict[str, bytes], manifest: dict) -> None:
    names = [entry["path"] for entry in manifest["artifacts"]]
    require(len(names) == len(set(names)), "Duplicate inventory entries.")
    for entry in manifest["artifacts"]:
        name = entry["path"]
        require(name in files and len(files[name]) == entry["size_bytes"] and sha(files[name]) == entry["sha256"],
                f"Inventory mismatch: {name}")


def load_archive(path: Path, artifact_dir: Path) -> tuple[dict, dict, dict, dict]:
    """Verify source bytes, frozen identities and the notebook's bridge manifest."""
    require(file_sha(path) == ARCHIVE_SHA256, "E04 archive SHA-256 mismatch.")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and archive.testzip() is None, "Invalid E04 ZIP.")
        expected = {AUDIT + n for n in ("cohort_by_language.csv", "cohort_by_script.csv", "cohort_membership.csv",
                    "cohort_summary.json", "cohort_consistency.json", "run_manifest.json")}
        expected |= {RUN + n for n in (*AGGREGATES, "cohort_membership.csv", "paired_predictions.csv", "run_manifest.json")}
        expected |= {"source-audit/Stage-6.16-E04-Cohort-Audit-001.zip", "validation-e04-run001.log", "execution_metadata.json"}
        require(set(names) == expected, "Unexpected E04 archive members.")
        run = {n.removeprefix(RUN): archive.read(n) for n in names if n.startswith(RUN)}
        audit = {n.removeprefix(AUDIT): archive.read(n) for n in names if n.startswith(AUDIT)}
        nested = archive.read("source-audit/Stage-6.16-E04-Cohort-Audit-001.zip")
        metadata = json_bytes(archive.read("execution_metadata.json"))
    manifest, cohort_manifest = json_bytes(run["run_manifest.json"]), json_bytes(audit["run_manifest.json"])
    verify_inventory(run, manifest)
    verify_inventory(audit, cohort_manifest)
    require(sha(nested) == COHORT_SHA256 == metadata["audit_sha256"], "Source cohort archive mismatch.")
    with zipfile.ZipFile(io.BytesIO(nested)) as archive:
        require(archive.testzip() is None, "Invalid cohort ZIP.")
        for name, data in audit.items():
            require(archive.read("cohort-audit001/" + name) == data, f"Changed cohort artifact: {name}")
    for name in ("cohort_by_language.csv", "cohort_by_script.csv", "cohort_membership.csv", "cohort_summary.json"):
        require(run[name] == audit[name], f"Changed execution cohort: {name}")
    p = manifest["provenance"]
    require(p["scope"] == "validation" and p["execution"] == "inference" and not p["official_source_accessed"]
            and not metadata["training"] and not metadata["official_source_accessed"], "Invalid execution scope.")
    require(cohort_manifest["provenance"]["execution"] == "cohort_audit" and
            cohort_manifest["provenance"]["inference"] is False and
            cohort_manifest["provenance"]["official_source_accessed"] is False, "Invalid cohort scope.")
    require(metadata["transfer_sha256"] == cohort_manifest["provenance"]["transfer_sha256"] and
            metadata["runner_sha256"] == p["entrypoint_sha256"], "Transfer or runner provenance mismatch.")
    bridge_names = {"cohort_by_language.csv", "cohort_by_script.csv", "cohort_membership.csv", "cohort_summary.json"}
    bridge = {"schema_version": 1, "provenance": {"scope": "validation", "execution": "cohort_audit",
              "config_sha256": p["config_sha256"], "source_audit_sha256": COHORT_SHA256},
              "artifacts": [r for r in cohort_manifest["artifacts"] if r["path"] in bridge_names]}
    require(sha((json.dumps(bridge, indent=2) + "\n").encode()) == p["cohort_audit_manifest_sha256"],
            "Notebook cohort bridge mismatch.")
    files = {"configs/text_length_e04.json": "config_sha256",
             "results/fasttext/metadata/held_out_freeze_manifest.json": "freeze_sha256",
             "results/eda/tables/language_script_distribution.csv": "eda_sha256",
             "data/splits/train_validation_manifest.csv": "manifest_sha256",
             "scripts/evaluate_text_length.py": "entrypoint_sha256"}
    for name, key in files.items():
        require(file_sha(ROOT / name) == p[key], f"Local fingerprint mismatch: {name}")
    for name, digest in p["code_sha256"].items():
        require(file_sha(ROOT / name) == digest, f"Local code mismatch: {name}")
    freeze = json_bytes((ROOT / "results/fasttext/metadata/held_out_freeze_manifest.json").read_bytes())
    require(p["protocol"] == json_bytes((ROOT / "configs/text_length_e04.json").read_bytes()), "Protocol mismatch.")
    for model, identity in (("transformer", freeze["transformer"]["approved_reference"]["artifact"]),
                            ("fasttext", freeze["fasttext"]["artifact"])):
        require(p["model_identities"][model] == identity, f"Frozen identity mismatch: {model}")
        artifact = artifact_dir / identity["archive"]
        require(file_sha(artifact) == identity["archive_sha256"], f"Model archive mismatch: {model}")
        with zipfile.ZipFile(artifact) as z, z.open(identity["member_path"]) as member:
            require(z.getinfo(identity["member_path"]).file_size == identity["size_bytes"] and
                    hashlib.file_digest(member, "sha256").hexdigest() == identity["sha256"],
                    f"Frozen model mismatch: {model}")
    wheel = artifact_dir / "fasttext-0.9.3-cp313-cp313-linux_x86_64.whl"
    require(file_sha(wheel) == freeze["fasttext"]["wheel_sha256"] == p["native"]["wheel_sha256"] and
            p["native"]["binding_sha256"] == freeze["fasttext"]["binding_sha256"] and
            p["native"]["fasttext"] == "0.9.3", "FastText build mismatch.")
    with zipfile.ZipFile(wheel) as z:
        bindings = [n for n in z.namelist() if n.startswith("fasttext_pybind.") and n.endswith(".so")]
        require(len(bindings) == 1 and sha(z.read(bindings[0])) == freeze["fasttext"]["binding_sha256"],
                "Native binding mismatch.")
    require(p["development_source_sha256"] == {n: freeze["dataset"]["source_file_sha256"][n]
            for n in ("x_train.txt", "y_train.txt")}, "Development source mismatch.")
    run["cohort_consistency.json"] = audit["cohort_consistency.json"]
    return run, manifest, cohort_manifest, metadata


def index_rows(rows: list[dict], keys: tuple[str, ...]) -> dict:
    result = {tuple(row[k] for k in keys): row for row in rows}
    require(len(result) == len(rows), f"Duplicate table keys: {keys}")
    return result


def check_fields(computed: dict, saved: dict, context: str) -> None:
    for key, value in computed.items():
        close(float(value), saved[key], f"{context}/{key}")


def audit_cohort_tables(run: dict, members: list[dict], labels: list[str], scripts: dict, cohorts: dict) -> None:
    """Reconcile cohort summaries, distributions and ordered-ID fingerprints."""
    summary = json_bytes(run["cohort_summary.json"])
    consistency = json_bytes(run["cohort_consistency.json"])
    require(summary["validation_samples"] == len(members) and summary["validation_classes"] == len(labels),
            "Validation summary mismatch.")
    languages = index_rows(csv_rows(run["cohort_by_language.csv"]), ("language",))
    groups = index_rows(csv_rows(run["cohort_by_script.csv"]), ("script",))
    require(len(languages) == len(labels) and len(groups) == len(set(scripts.values())), "Cohort table coverage mismatch.")
    for mode, field in (("words", "word_status"), ("characters", "character_status")):
        eligible = cohorts[mode]
        statuses = Counter(r[field] for r in members)
        supported = {r["language"] for r in members if r[field] == "eligible"}
        require(summary[mode]["eligible_samples"] == len(eligible) and
                summary[mode]["excluded_samples"] == len(members) - len(eligible) and
                summary[mode]["eligible_classes"] == len(supported) and
                summary[mode]["excluded_classes"] == len(labels) - len(supported) and
                summary[mode]["status_counts"] == dict(statuses), f"Cohort summary mismatch: {mode}")
        close(summary[mode]["excluded_fraction"], (len(members) - len(eligible)) / len(members), mode)
        digest = sha(("\n".join(eligible) + "\n").encode())
        require(consistency[mode]["samples"] == len(eligible) and consistency[mode]["same_ids_for_both_models"] and
                consistency[mode]["sample_ids_sha256_by_condition"] == {c: digest for c in CONDITIONS[mode]},
                f"Cohort fingerprint mismatch: {mode}")
    by_language, by_script = defaultdict(list), defaultdict(list)
    for row in members:
        by_language[row["language"]].append(row)
        by_script[row["dominant_script"]].append(row)
    for i, label in enumerate(labels):
        rows = by_language[label]
        expected = {"class_id": i, "validation_support": len(rows)}
        require(languages[label,]["script"] == scripts[label], "Language script mismatch.")
        for mode, field, statuses in (("words", "word_status", ("eligible", "script_not_eligible", "fewer_than_50_units", "first_50_exceed_budget")),
                                      ("characters", "character_status", ("eligible", "fewer_than_200_code_points"))):
            counts = Counter(r[field] for r in rows)
            expected.update({f"{mode}_{status}": counts[status] for status in statuses})
        check_fields(expected, languages[label,], f"cohort language {label}")
    for script, rows in by_script.items():
        word = Counter(r["word_status"] for r in rows)
        char = Counter(r["character_status"] for r in rows)
        expected = {"validation_classes": len({r["language"] for r in rows}), "validation_support": len(rows),
                    "word_classes": len({r["language"] for r in rows if r["word_status"] == "eligible"}),
                    "character_classes": len({r["language"] for r in rows if r["character_status"] == "eligible"}),
                    "words_eligible": word["eligible"], "words_script_not_eligible": word["script_not_eligible"],
                    "words_fewer_than_50_units": word["fewer_than_50_units"],
                    "words_first_50_exceed_budget": word["first_50_exceed_budget"],
                    "characters_eligible": char["eligible"], "characters_fewer_than_200_code_points": char["fewer_than_200_code_points"]}
        check_fields(expected, groups[script,], f"cohort script {script}")


def audit_predictions(run: dict) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Recalculate every saved metric and paired count using archived IDs only."""
    labels = json_bytes((ROOT / "results/preprocessing/full/label_encoder.json").read_bytes())["id_to_label"]
    require(len(labels) == len(set(labels)) == LABEL_COUNT, "Invalid label mapping.")
    split = csv_rows((ROOT / "data/splits/train_validation_manifest.csv").read_bytes())
    validation = [r for r in split if r["partition"] == "validation"]
    members = csv_rows(run["cohort_membership.csv"])
    require(len(validation) == len(members) == 23276, "Validation membership count mismatch.")
    require(len({r["sample_id"] for r in members}) == len(members), "Duplicate cohort member.")
    script_counts = defaultdict(dict)
    for r in csv_rows((ROOT / "results/eda/tables/language_script_distribution.csv").read_bytes()):
        script_counts[r["label"]][r["script"]] = int(r["letter_frequency"])
    scripts = {label: min(counts, key=lambda s: (-counts[s], s)) for label, counts in script_counts.items()}
    require(set(scripts) == set(labels), "EDA label coverage mismatch.")
    member_by_id = {}
    for row, fixed in zip(members, validation, strict=True):
        label_id = int(row["true_label_id"])
        require(0 <= label_id < LABEL_COUNT and row["sample_id"] == fixed["sample_id"] and
                row["language"] == fixed["label"] == labels[label_id] and
                row["dominant_script"] == scripts[row["language"]], "Fixed split or script mismatch.")
        n, words = int(row["normalized_code_points"]), int(row["whitespace_units"])
        require(n > 0 and words > 0, "Invalid source length.")
        if row["dominant_script"] not in {"Latin", "Cyrillic", "Greek"}:
            word_status = "script_not_eligible"
        elif words < 50:
            word_status = "fewer_than_50_units"
        else:
            first = int(row["first_50_code_points"])
            require(50 <= first <= n, "Invalid first-50 length.")
            word_status = "first_50_exceed_budget" if first > 512 else "eligible"
        char_status = "eligible" if n >= 200 else "fewer_than_200_code_points"
        require(row["word_status"] == word_status and row["character_status"] == char_status,
                "Cohort eligibility mismatch.")
        member_by_id[row["sample_id"]] = row
    cohorts = {mode: [r["sample_id"] for r in members if r[field] == "eligible"] for mode, field in
               (("words", "word_status"), ("characters", "character_status"))}
    for mode, n, c in (("words", 7140, 182), ("characters", 16546, 235)):
        require(len(cohorts[mode]) == n and len({member_by_id[i]["true_label_id"] for i in cohorts[mode]}) == c,
                f"Unexpected {mode} cohort size.")
    audit_cohort_tables(run, members, labels, scripts, cohorts)
    grouped = defaultdict(list)
    for row in csv_rows(run["paired_predictions.csv"]):
        key = (row["mode"], row["condition"])
        require(key[0] in CONDITIONS and key[1] in CONDITIONS[key[0]], "Unknown prediction condition.")
        member = member_by_id.get(row["sample_id"])
        require(member is not None and row["true_label_id"] == member["true_label_id"] and
                row["script"] == member["dominant_script"], "Prediction membership mismatch.")
        length = int(row["effective_code_points"])
        n = int(member["normalized_code_points"])
        require(0 < length <= min(n, 512), "Invalid effective length.")
        if key[0] == "characters":
            require(length == (min(n, 512) if key[1] == "full_budget" else int(key[1])), "Character prefix length mismatch.")
        elif key[1] == "50":
            require(length == int(member["first_50_code_points"]), "Word reference length mismatch.")
        grouped[key].append(row)
    aggregate_saved = index_rows(csv_rows(run["aggregate_metrics.csv"]), ("mode", "condition", "model"))
    language_saved = index_rows(csv_rows(run["per_language_metrics.csv"]), ("mode", "condition", "model", "class_id"))
    script_saved = index_rows(csv_rows(run["per_script_metrics.csv"]), ("mode", "condition", "model", "dominant_script"))
    pair_saved = index_rows(csv_rows(run["model_paired_correctness.csv"]), ("mode", "condition"))
    diff_saved = index_rows(csv_rows(run["paired_differences.csv"]), ("mode", "condition", "comparison", "metric"))
    aggregates, per_class, per_script, arrays = {}, {}, {}, {}
    expected_language = expected_script = 0
    for mode, conditions in CONDITIONS.items():
        prior_lengths = np.zeros(len(cohorts[mode]), dtype=int)
        for condition in conditions:
            key = (mode, condition)
            rows = grouped[key]
            require([r["sample_id"] for r in rows] == cohorts[mode], f"Cohort/order mismatch: {key}")
            truth = np.array([int(r["true_label_id"]) for r in rows], dtype=int)
            lengths = np.array([int(r["effective_code_points"]) for r in rows], dtype=int)
            require(bool(np.all(lengths >= prior_lengths)), f"Non-nested lengths: {key}")
            prior_lengths = lengths
            scripts_in_rows = np.array([r["script"] for r in rows])
            predictions = []
            for model in MODELS:
                pred = np.array([int(r[model + "_label_id"]) for r in rows], dtype=int)
                predictions.append(pred)
                arrays[mode, condition, model] = (truth, pred)
                summary, classes = scores(truth, pred, lengths, LABEL_COUNT)
                aggregates[mode, condition, model] = summary
                check_fields(summary, aggregate_saved[mode, condition, model], str((*key, model)))
                for item in classes:
                    i = item["class_id"]
                    saved = language_saved[mode, condition, model, str(i)]
                    require(saved["language"] == labels[i], "Language mapping mismatch.")
                    check_fields(item, saved, str((*key, model, i)))
                    per_class[mode, condition, model, i] = item
                    expected_language += 1
                for script in sorted(set(scripts_in_rows)):
                    mask = scripts_in_rows == script
                    summary_script, _ = scores(truth[mask], pred[mask], lengths[mask], LABEL_COUNT)
                    check_fields(summary_script, script_saved[mode, condition, model, script], str((*key, model, script)))
                    per_script[mode, condition, model, script] = summary_script
                    expected_script += 1
            counts = correctness(truth, *predictions)
            saved = pair_saved[key]
            for field, value in zip(("both_correct", "transformer_only_correct", "fasttext_only_correct", "both_wrong"), counts, strict=True):
                require(int(saved[field]) == value, f"Model paired count mismatch: {key}/{field}")
            require(int(saved["samples"]) == len(truth), "Paired sample count mismatch.")
    require(len(aggregate_saved) == len(aggregates) and len(language_saved) == expected_language and
            len(script_saved) == expected_script and len(pair_saved) == 12, "Unexpected metric table rows.")
    expected_diffs = 0
    for mode, conditions in CONDITIONS.items():
        ref = REFERENCES[mode]
        for condition in conditions:
            for metric in METRICS:
                pairs = [("transformer_minus_fasttext", aggregates[mode, condition, "transformer"][metric],
                          aggregates[mode, condition, "fasttext"][metric], None)]
                for model in MODELS:
                    truth, pred = arrays[mode, condition, model]
                    ref_truth, ref_pred = arrays[mode, ref, model]
                    require(bool(np.array_equal(truth, ref_truth)), "Changed reference truth.")
                    pairs.append((f"{model}_minus_{ref}_reference", aggregates[mode, condition, model][metric],
                                  aggregates[mode, ref, model][metric], correctness(truth, pred, ref_pred)))
                for comparison, first, second, counts in pairs:
                    row = diff_saved[mode, condition, comparison, metric]
                    close(100 * (first - second), row["difference_pp"], f"{mode}/{condition}/{comparison}/{metric}")
                    fields = ("both_correct", "condition_only_correct", "reference_only_correct", "both_wrong")
                    if counts is not None and metric == "accuracy":
                        require(tuple(int(row[f]) for f in fields) == counts, "Reference paired counts mismatch.")
                    else:
                        require(all(row[f] == "" for f in fields), "Unexpected paired counts.")
                    expected_diffs += 1
    require(len(diff_saved) == expected_diffs, "Unexpected paired difference rows.")
    language_rows, script_rows, outcome_rows = [], [], []
    for mode, conditions in CONDITIONS.items():
        ref = REFERENCES[mode]
        supported = [i for i in range(LABEL_COUNT) if per_class[mode, ref, "transformer", i]["support"]]
        scripts_here = sorted({key[3] for key in per_script if key[0] == mode})
        for condition in conditions:
            wins = Counter()
            for i in supported:
                a = per_class[mode, condition, "transformer", i]["f1"]
                b = per_class[mode, condition, "fasttext", i]["f1"]
                wins["transformer" if a > b + TOLERANCE else "fasttext" if b > a + TOLERANCE else "tie"] += 1
                for model in MODELS:
                    item = per_class[mode, condition, model, i]
                    reference = per_class[mode, ref, model, i]
                    language_rows.append({"mode": mode, "condition": condition, "model": model, "language": labels[i],
                        "support": item["support"], "f1": item["f1"], "reference_f1": reference["f1"],
                        "f1_minus_reference_pp": 100 * (item["f1"] - reference["f1"])})
            outcome_rows.append({"mode": mode, "condition": condition, "supported_languages": len(supported),
                "transformer_higher_f1": wins["transformer"], "fasttext_higher_f1": wins["fasttext"], "ties": wins["tie"]})
            for script in scripts_here:
                for model in MODELS:
                    item, reference = per_script[mode, condition, model, script], per_script[mode, ref, model, script]
                    script_rows.append({"mode": mode, "condition": condition, "model": model, "script": script,
                        "samples": item["samples"], "supported_classes": item["supported_classes"],
                        **{metric + "_minus_reference_pp": 100 * (item[metric] - reference[metric]) for metric in METRICS[:4]}})
    return aggregates, language_rows, script_rows, outcome_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    require(bool(rows), f"Empty table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def figures(out: Path, aggregates: dict, languages: list[dict], scripts: list[dict]) -> None:
    """Export paired metric curves and descriptive language/script distributions."""
    colors = {"transformer": "#176B87", "fasttext": "#B55422"}
    names = {"transformer": "Transformer", "fasttext": "FastText"}
    metric_names = ("Accuracy", "Macro-F1", "Macro precision", "Macro recall")
    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=180, metadata={"Software": "E04 analysis"})
        fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                    "Creator": "E04 analysis"})
        plt.close(fig)

    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.facecolor": "white"}):
        for mode, conditions in CONDITIONS.items():
            fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained", sharex=True)
            for ax, metric, title in zip(axes.flat, METRICS[:4], metric_names, strict=True):
                for model in MODELS:
                    values = [100 * aggregates[mode, c, model][metric] for c in conditions]
                    ax.plot(range(len(conditions)), values, "o-", color=colors[model], label=names[model], linewidth=1.6)
                ax.set(title=title, ylabel="Score (%)", ylim=(0, 100))
                ax.set_xticks(range(len(conditions)), ["≤512" if c == "full_budget" else c for c in conditions])
                ax.grid(alpha=.22)
            axes.flat[0].legend(loc="lower right")
            unit = "Whitespace-delimited units" if mode == "words" else "Unicode code points"
            fig.supxlabel(unit)
            n = aggregates[mode, conditions[0], "transformer"]["samples"]
            fig.suptitle(f"E04 validation sensitivity · {mode} cohort (n = {n:,})")
            save(fig, f"01_{mode}_metrics")

        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
        for ax, (mode, conditions) in zip(axes, CONDITIONS.items(), strict=True):
            for metric, style, label in (("accuracy", "-", "Accuracy"), ("macro_f1_supported", "--", "Macro-F1")):
                delta = [100 * (aggregates[mode, c, "transformer"][metric] - aggregates[mode, c, "fasttext"][metric])
                         for c in conditions]
                ax.plot(range(len(conditions)), delta, marker="o", linestyle=style, label=label)
            ax.axhline(0, color="#555555", linewidth=.8)
            ax.set(title=mode.capitalize(), ylabel="Transformer − FastText (pp)")
            ax.set_xticks(range(len(conditions)), ["≤512" if c == "full_budget" else c for c in conditions])
            ax.grid(alpha=.22)
            ax.legend()
        fig.suptitle("E04 paired model differences")
        save(fig, "02_model_differences")

        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
        for ax, (mode, conditions) in zip(axes, CONDITIONS.items(), strict=True):
            data = [np.array([r["f1_minus_reference_pp"] for r in languages if r["mode"] == mode
                              and r["condition"] == conditions[0] and r["model"] == m]) for m in MODELS]
            ax.boxplot(data, tick_labels=[names[m] for m in MODELS], showfliers=True, patch_artist=True,
                       boxprops={"facecolor": "#DCE9ED"}, medianprops={"color": "#222222"},
                       flierprops={"markersize": 2.5, "alpha": .5})
            ax.axhline(0, color="#555555", linewidth=.8)
            ax.set(title=f"{mode.capitalize()} · shortest prefix", ylabel="F1 minus reference (pp)")
            ax.grid(axis="y", alpha=.22)
        fig.suptitle("Distribution across supported languages")
        save(fig, "03_language_sensitivity")

        selected = [r for r in scripts if r["mode"] == "characters" and r["condition"] == "10"]
        order = sorted({r["script"] for r in selected}, key=lambda s: (-next(r["samples"] for r in selected if r["script"] == s), s))
        fig, ax = plt.subplots(figsize=(8, max(5, len(order) * .28)), layout="constrained")
        y = np.arange(len(order))
        for offset, model in zip((-.17, .17), MODELS, strict=True):
            values = [next(r["macro_f1_supported_minus_reference_pp"] for r in selected
                           if r["script"] == s and r["model"] == model) for s in order]
            ax.barh(y + offset, values, height=.32, color=colors[model], label=names[model])
        ax.set_yticks(y, [f"{s} (n={next(r['samples'] for r in selected if r['script'] == s):,})" for s in order])
        ax.invert_yaxis()
        ax.axvline(0, color="#555555", linewidth=.8)
        ax.set(xlabel="Macro-F1 minus full-budget reference (pp)", title="Character cohort · 10-code-point prefixes")
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
        fig.legend(loc="outside lower center", ncols=2)
        save(fig, "04_script_sensitivity")

        for number, (mode, conditions) in enumerate(CONDITIONS.items(), start=5):
            fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
            ax.axis("off")
            cells = []
            for condition in conditions:
                values = [f"{100 * aggregates[mode, condition, model][metric]:.2f}"
                          for model in MODELS for metric in METRICS[:4]]
                cells.append(["Full budget" if condition == "full_budget" else condition, *values])
            columns = ["Length", "Transformer\nAccuracy", "Transformer\nMacro-F1", "Transformer\nMacro precision", "Transformer\nMacro recall",
                       "FastText\nAccuracy", "FastText\nMacro-F1", "FastText\nMacro precision", "FastText\nMacro recall"]
            table = ax.table(cellText=cells, colLabels=columns, cellLoc="center", loc="center",
                             colWidths=[.12, *([.11] * 8)])
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 2)
            for (row, column), cell in table.get_celld().items():
                cell.set_edgecolor("#D0D7DC")
                cell.set_linewidth(.5)
                if row == 0:
                    cell.set_facecolor("#DCE9ED" if column < 5 else "#F3E2D9")
                    cell.set_text_props(weight="bold")
                elif row % 2 == 0:
                    cell.set_facecolor("#F4F6F7")
            ax.set_title(f"E04 {mode} cohort · scores (%)", fontsize=12, pad=12)
            save(fig, f"{number:02d}_{mode}_results_table")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True, help="Directory with frozen model archives and native wheel")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for aggregate outputs only")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    require(not out.exists(), "Output directory must not already exist.")
    run, manifest, cohort_manifest, metadata = load_archive(args.archive, args.artifact_dir)
    aggregates, languages, scripts, outcomes = audit_predictions(run)
    out.mkdir(parents=True)
    for sub in ("tables", "figures", "metadata"):
        (out / sub).mkdir()
    for name in AGGREGATES:
        (out / "tables" / name).write_bytes(run[name])
    for name, rows in (("language_sensitivity.csv", languages), ("script_sensitivity.csv", scripts),
                       ("language_model_outcomes.csv", outcomes)):
        write_csv(out / "tables" / name, rows)
    figures(out / "figures", aggregates, languages, scripts)
    provenance = {"stage": "6.16", "experiment": "E04", "scope": "validation", "source_archive": {
        "name": args.archive.name, "sha256": ARCHIVE_SHA256, "size_bytes": args.archive.stat().st_size},
        "source_cohort_archive_sha256": COHORT_SHA256, "execution_metadata": metadata,
        "source_run_manifest": manifest, "source_cohort_manifest": cohort_manifest,
        "analysis_script_sha256": file_sha(Path(__file__)), "python": platform.python_version(),
        "numpy": np.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform(),
        "metric_absolute_tolerance": TOLERANCE, "language_f1_tie_tolerance": TOLERANCE,
        "metric_verification": "All saved aggregate, language, script, paired difference and correctness tables recalculated",
        "cohort_verification": "Fixed validation manifest, EDA scripts, eligibility metadata and ordered IDs in all conditions",
        "inference_executed": False, "training_executed": False, "official_source_accessed": False,
        "individual_predictions_exported": False}
    write_json(out / "metadata" / "provenance.json", provenance)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    write_json(out / "export_manifest.json", {"schema_version": 1, "artifact_count": len(files),
        "artifacts": [{"path": p.relative_to(out).as_posix(), "size_bytes": p.stat().st_size, "sha256": file_sha(p)} for p in files]})
    print(f"Verified 12 paired conditions and exported {len(files)} aggregate artifacts to {out}")


if __name__ == "__main__":
    main()
