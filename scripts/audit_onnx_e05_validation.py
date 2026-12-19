"""Independently audit E05 saved validation predictions and export a private ZIP."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("pytorch", "fp32", "linear", "linear_embedding")
SCORES = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scores(truth, predicted, count=235):
    """Independent vectorized reconstruction without the production metric implementation."""
    if truth.shape != predicted.shape or truth.ndim != 1 or len(truth) == 0:
        raise ValueError("Invalid aligned prediction vectors.")
    if any(v.dtype.kind not in "iu" or (v < 0).any() or (v >= count).any() for v in (truth, predicted)):
        raise ValueError("Invalid class IDs.")
    matrix = np.bincount(count * truth.astype(np.int64) + predicted, minlength=count * count).reshape(count, count)
    tp = matrix.diagonal()
    support = matrix.sum(1)
    predicted_count = matrix.sum(0)
    def divide(a, b):
        return np.divide(a, b, out=np.zeros(count, dtype=float), where=b != 0)
    precision = divide(tp, predicted_count)
    recall = divide(tp, support)
    f1 = divide(2 * tp, support + predicted_count)
    return matrix, {"accuracy": tp.sum() / len(truth), "macro_precision": precision.mean(),
                    "macro_recall": recall.mean(), "macro_f1": f1.mean()}, precision, recall, f1


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Numerical discrepancy: {a} versus {b}.")


def audit(run):
    manifest = json.loads((run / "integrity_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["artifacts"]
    files = {r["path"] for r in entries}
    if len(files) != len(entries) or files | {"integrity_manifest.json"} != {p.name for p in run.iterdir()}:
        raise ValueError("Run inventory mismatch.")
    for r in entries:
        p = run / r["path"]
        if p.parent != run or p.stat().st_size != r["size_bytes"] or sha(p) != r["sha256"]:
            raise ValueError(f"Artifact mismatch: {p}.")
    summary = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8"))
    if summary["scope"] != "validation" or summary["official_source_accessed"] or summary["training_executed"]:
        raise ValueError("Invalid evaluation scope.")
    labels = json.loads((ROOT / "results/preprocessing/full/label_encoder.json").read_text(encoding="utf-8"))["id_to_label"]
    with (ROOT / "data/splits/train_validation_manifest.csv").open(encoding="utf-8", newline="") as stream:
        validation = [r for r in csv.DictReader(stream) if r["partition"] == "validation"]
    ids = np.array([r["sample_id"] for r in validation])
    expected_truth = np.array([labels.index(r["label"]) for r in validation])
    if len(ids) != 23276 or len(set(ids)) != 23276 or len(set(expected_truth)) != 235:
        raise ValueError("Frozen validation cardinality mismatch.")
    verified = 0
    with np.load(run / "validation_predictions.npz", allow_pickle=False) as data:
        if not np.array_equal(data["sample_ids"], ids) or not np.array_equal(data["truth"], expected_truth):
            raise ValueError("Prediction alignment mismatch.")
        for size in ("1", "32"):
            with np.load(run / f"batch_{size}_predictions.npz", allow_pickle=False) as part:
                if not np.array_equal(part["sample_ids"], ids) or not np.array_equal(part["truth"], expected_truth):
                    raise ValueError("Partial prediction alignment mismatch.")
                for name in NAMES:
                    predicted = data[f"batch_{size}_{name}"]
                    if not np.array_equal(predicted, part[name]):
                        raise ValueError("Prediction copies differ.")
                    matrix, metrics, precision, recall, f1 = scores(expected_truth, predicted)
                    row = summary["metrics"][size][name]
                    if not np.array_equal(matrix, row["confusion_matrix"]):
                        raise ValueError("Confusion matrix mismatch.")
                    for key in SCORES:
                        close(metrics[key], row[key])
                    for i, lang in enumerate(row["per_class"]):
                        if (lang["class_id"] != i or lang["support"] != matrix[i].sum() or lang["true_positives"] != matrix[i, i]
                                or lang["false_positives"] != matrix[:, i].sum() - matrix[i, i]
                                or lang["false_negatives"] != matrix[i].sum() - matrix[i, i]):
                            raise ValueError("Per-language count mismatch.")
                        for k, expected in (("precision", precision[i]), ("recall", recall[i]), ("f1", f1[i])):
                            close(lang[k], expected)
                    verified += 1
                    comparison = summary["comparisons_vs_fp32"][size][name]
                    close(comparison["agreement"], (predicted == data[f"batch_{size}_fp32"]).mean())
                    ref = data[f"batch_{size}_fp32"] == expected_truth
                    cand = predicted == expected_truth
                    for key, n in (("both_correct", (ref & cand).sum()), ("both_wrong", (~ref & ~cand).sum()),
                                   ("candidate_only_correct", (~ref & cand).sum()), ("reference_only_correct", (ref & ~cand).sum())):
                        if comparison[key] != n:
                            raise ValueError("Paired correctness mismatch.")
                    for key in SCORES:
                        close(comparison[f"{key}_delta_pp"], 100 * (row[key] - summary["metrics"][size]["fp32"][key]))
            for a, b in itertools.combinations(NAMES, 2):
                row = summary["pairwise_comparisons"][size][f"{a}_vs_{b}"]
                close(row["agreement"], (data[f"batch_{size}_{a}"] == data[f"batch_{size}_{b}"]).mean())
        for name in NAMES:
            close(summary["batch_1_vs_32"][name]["agreement"], (data[f"batch_1_{name}"] == data[f"batch_32_{name}"]).mean())
            for key in SCORES:
                close(summary["batch_1_vs_32"][name][f"{key}_delta_pp"],
                      100 * (summary["metrics"]["32"][name][key] - summary["metrics"]["1"][name][key]))
        with (run / "per_language_metrics.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 8 * 235 or len({(r["batch_size"], r["model"], r["language"]) for r in rows}) != len(rows):
            raise ValueError("Per-language CSV cardinality mismatch.")
        for r in rows:
            size, name, i = r["batch_size"], r["model"], int(r["class_id"])
            expected = summary["metrics"][size][name]["per_class"][i]
            if r["language"] != labels[i]:
                raise ValueError("Per-language CSV mapping mismatch.")
            for key in ("precision", "recall", "f1", "support", "true_positives", "false_positives", "false_negatives"):
                close(r[key], expected[key])
            close(r["batch_size_prediction_changes"], ((expected_truth == i) & (data[f"batch_1_{name}"] != data[f"batch_32_{name}"])).sum())
    with np.load(run / "composition_logits.npz", allow_pickle=False) as data:
        if not np.array_equal(data["sample_ids"], np.sort(ids)[:1000]):
            raise ValueError("Controlled cohort mismatch.")
        for name in NAMES:
            a, b = data[f"singleton_{name}"], data[f"mixed_{name}"]
            if a.shape != (1000, 235) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Invalid controlled logits.")
            row = summary["controlled_same_width_batch_composition"][name]
            close(row["max_abs"], np.abs(a.astype(float) - b.astype(float)).max())
            close(row["top1_agreement_count"], (a.argmax(1) == b.argmax(1)).sum())
    for size in ("1", "32"):
        for name in NAMES:
            row = summary["latency"][size]["models"][name]
            times = np.asarray(row["batch_ms"])
            if len(times) != 5 * math.ceil(1000/int(size)) or (times <= 0).any() or not np.isfinite(times).all():
                raise ValueError("Invalid timing samples.")
            close(row["median_batch_ms"], np.median(times))
            close(row["p95_batch_ms"], np.quantile(times, .95))
            close(row["examples_per_second"], 5000 / (sum(times) / 1000))
    # Descriptive Pareto vector: negate minimization axes; no weighted score.
    axes = {}
    for name in ("linear", "linear_embedding"):
        vector = {"negative_bytes": -summary["model_sizes"][f"transformer_{name}"]["size_bytes"],
                  "batch_agreement": summary["batch_1_vs_32"][name]["agreement"],
                  **{f"negative_abs_{k}_batch_delta_pp": -abs(summary["batch_1_vs_32"][name][f"{k}_delta_pp"]) for k in ("accuracy", "macro_f1")}}
        for size in ("1", "32"):
            row = summary["metrics"][size][name]
            timing = summary["latency"][size]["models"][name]
            vector.update({f"bs{size}_{k}": row[k] for k in ("accuracy", "macro_f1")})
            vector.update({f"bs{size}_fp32_agreement": summary["comparisons_vs_fp32"][size][name]["agreement"],
                           f"bs{size}_negative_median_ms": -timing["median_batch_ms"],
                           f"bs{size}_negative_p95_ms": -timing["p95_batch_ms"],
                           f"bs{size}_throughput": timing["examples_per_second"]})
        axes[name] = vector
    dominance = {f"{a}_dominates_{b}": all(axes[a][k] >= axes[b][k] for k in axes[a]) and any(axes[a][k] > axes[b][k] for k in axes[a])
                 for a, b in (("linear", "linear_embedding"), ("linear_embedding", "linear"))}
    return {"audited_conditions": verified, "checked_artifacts": len(entries), "validation_examples": len(ids),
            "classes": len(labels), "manifest_sha256": sha(run / "integrity_manifest.json"),
            "auditor_sha256": sha(Path(__file__)), "per_language_rows_verified": len(rows),
            "independent_metrics_match": True, "pareto_maximization_axes": axes, "dominance": dominance,
            "selected_variant": None, "official_source_accessed": False, "inference_executed_by_auditor": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    sidecar = out.with_suffix(out.suffix + ".sha256")
    if ROOT in out.parents or out.exists() or sidecar.exists() or run in out.parents:
        parser.error("Choose a fresh external audit ZIP.")
    report = audit(run)
    with ZipFile(out, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(run.iterdir()):
            z.write(p, p.name)
        z.writestr("independent_audit.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    with ZipFile(out) as z:
        for p in run.iterdir():
            if hashlib.sha256(z.read(p.name)).hexdigest() != sha(p):
                raise ValueError(f"Archive round-trip mismatch: {p.name}.")
        if z.testzip() is not None:
            raise ValueError("Archive CRC failure.")
    sidecar.write_text(f"{sha(out)}  {out.name}\n", encoding="ascii")
    print(json.dumps(report, indent=2))
    print(f"Audit archive: {out}\nSHA-256: {sha(out)}")


if __name__ == "__main__":
    main()
