"""Generate Phase B tables and figures from consolidated numerical artifacts.

Run with --output-dir outside results/training to reproduce exports. No model,
checkpoint, dataset or training code is loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE = ROOT.parent / "model_architecture/tables/parameter_counts.csv"
PROFILES = ("tiny", "small", "medium")
SEEDS = (42, 123, 2026)
COLORS = ("#176B87", "#B55422", "#67469A", "#32815B")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def verify_inventory(root: Path) -> None:
    """Verify every inventoried file before reading experimental results."""
    manifest = read_json(root / "export_manifest.json")
    for item in manifest["artifacts"]:
        data = (root / item["path"]).read_bytes()
        if len(data) != item["size_bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Inventory mismatch: {item['path']}")


def load_runs(root: Path, architecture: Path) -> dict:
    """Read selected-epoch metrics and validate their preserved sources."""
    architecture_manifest = architecture.parents[1] / "export_manifest.json"
    if architecture_manifest.is_file():
        entry = next(a for a in read_json(architecture_manifest)["artifacts"]
                     if a["path"] == "tables/parameter_counts.csv")
        data = architecture.read_bytes()
        if (len(data), hashlib.sha256(data).hexdigest()) != (entry["size_bytes"], entry["sha256"]):
            raise ValueError("Architecture parameter inventory mismatch.")
    counts = {(r["Scope"].lower(), r["Profile"].lower()): int(r["Trainable"])
              for r in read_csv(architecture)}
    archives = {r["experiment_id"]: r for r in read_csv(root / "tables/experimental_archive_inventory.csv")
                if r["archive_role"] == "complete_experiment"}
    runs = {}
    for path in sorted((root / "experiments").glob("*/*/experiment_summary.json")):
        summary = read_json(path)
        meta = read_json(path.parent / "experiment_metadata.json")
        cfg = meta["configurations"]["training"]
        history = read_csv(path.parent / "training_history.csv")
        epoch = summary["best_epoch"]
        if [int(r["epoch"]) for r in history] != list(range(1, summary["completed_epochs"] + 1)):
            raise ValueError(f"Invalid epoch sequence: {path}")
        best = history[epoch - 1]
        f1 = summary["best_validation_macro_f1"]
        if (abs(float(best["validation_macro_f1"]) - f1) > 0.0000005
                or max(float(r["validation_macro_f1"]) for r in history) > f1 + 0.0000005
                or best["checkpoint_generation"] != summary["best"]["generation"]):
            raise ValueError(f"Selected checkpoint mismatch: {path}")
        ident = summary["experiment_id"]
        archive = read_json(root.parent.parent / archives[ident]["original_export_manifest_path"])
        runs[ident] = dict(experiment_id=ident, scope=summary["scope"], profile=summary["profile"],
                           seed=cfg["seed"], batch_size=cfg["batch_size"],
                           parameters=counts[summary["scope"], summary["profile"]],
                           best_epoch=epoch, completed_epochs=summary["completed_epochs"],
                           validation_accuracy=float(best["validation_accuracy"]),
                           validation_macro_f1=f1, validation_loss=float(best["validation_loss"]),
                           elapsed_seconds=archive["elapsed_seconds"],
                           status=summary["status"], history=history)
    if len(runs) != 9:
        raise ValueError("Expected nine distinct experiments.")
    for row in read_csv(root / "tables/pilot_final_summary.csv"):
        ident = f"transformer_pilot_{row['Profile'].lower()}_seed{row['Seed']}_run{int(row['Run ID']):03d}"
        run = runs[ident]
        for field, column in (("validation_accuracy", "Validation accuracy"),
                              ("validation_macro_f1", "Validation macro-F1"),
                              ("validation_loss", "Validation loss"),
                              ("elapsed_seconds", "Elapsed seconds")):
            if run[field] != float(row[column]):
                raise ValueError(f"Pilot summary mismatch: {ident}, {field}")
    return runs


def find_run(runs: dict, scope: str, profile: str, seed: int, batch: int = 32) -> dict:
    matches = [r for r in runs.values() if (r["scope"], r["profile"], r["seed"], r["batch_size"])
               == (scope, profile, seed, batch)]
    if len(matches) != 1:
        raise ValueError(f"Expected one run: {scope}, {profile}, {seed}, {batch}")
    return matches[0]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table_rows(runs: dict) -> dict[str, list[dict]]:
    pilot = [find_run(runs, "pilot", p, 42) for p in PROFILES]
    pilot.append(find_run(runs, "pilot", "small", 42, 64))
    batch = [pilot[1], pilot[3]]
    full = [find_run(runs, "full", p, 42) for p in PROFILES]
    seeds = [find_run(runs, "full", "tiny", s) for s in SEEDS]
    fields = [k for k in pilot[0] if k != "history"]
    clean = lambda group: [{k: r[k] for k in fields} for r in group]
    stats = []
    for key, factor, unit in (("validation_accuracy", 100, "percentage_points"),
                              ("validation_macro_f1", 100, "percentage_points"),
                              ("validation_loss", 1, "loss_units")):
        values = [r[key] * factor for r in seeds]
        stats.append(dict(metric=key, unit=unit, n=len(values), mean=statistics.mean(values),
                          sample_sd=statistics.stdev(values), minimum=min(values), maximum=max(values),
                          range=max(values) - min(values)))
    return {"pilot_comparison.csv": clean(pilot), "pilot_batch_comparison.csv": clean(batch),
            "full_architecture_comparison.csv": clean(full), "full_tiny_seed_stability.csv": clean(seeds),
            "seed_stability_statistics.csv": stats,
            "training_duration_comparison.csv": [{k: r[k] for k in
                ("experiment_id", "scope", "profile", "seed", "batch_size", "completed_epochs", "elapsed_seconds")}
                for r in pilot + full + seeds[1:]],
            "parameter_performance.csv": [{k: r[k] for k in
                ("experiment_id", "scope", "profile", "seed", "parameters", "validation_macro_f1")}
                for r in full]}


def export_figure(fig, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    titles = {
        "pilot_learning_curves": "Pilot training learning curves",
        "pilot_batch_comparison": "Pilot Small · batch-size comparison",
        "full_architecture_learning_curves": "Full architecture learning curves · seed 42",
        "full_architecture_performance": "Full architecture performance · seed 42",
        "full_parameters_vs_macro_f1": "Full model size and validation performance · seed 42",
        "full_tiny_seed_learning_curves": "Full Tiny · seed stability learning curves",
        "full_tiny_seed_metrics": "Full Tiny · selected-checkpoint validation metrics",
        "training_duration_comparison": "Observed training duration",
    }
    fig.suptitle(titles[name], fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .91))
    fig.savefig(directory / f"{name}.png", dpi=200, metadata={"Software": "Matplotlib"})
    fig.savefig(directory / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None,
                                                       "Creator": "Matplotlib", "Producer": "Matplotlib"})
    plt.close(fig)


def label(run: dict) -> str:
    return f"{run['profile'].title()} · seed {run['seed']} · batch {run['batch_size']}"


def learning_curves(group: list[dict], directory: Path, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, run in enumerate(group):
        history = run["history"]
        epochs = [int(r["epoch"]) for r in history]
        loss = [float(r["validation_loss"]) for r in history]
        f1 = [100 * float(r["validation_macro_f1"]) for r in history]
        axes[0].plot(epochs, loss, color=COLORS[i], label=label(run))
        axes[0].plot(epochs, [float(r["training_loss"]) for r in history], color=COLORS[i], linestyle="--", alpha=.65)
        axes[1].plot(epochs, f1, color=COLORS[i], label=label(run))
        j = run["best_epoch"] - 1
        for ax, values in ((axes[0], loss), (axes[1], f1)):
            ax.scatter([epochs[j]], [values[j]], color=COLORS[i], marker="o", s=28, zorder=4)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Validation loss (solid), training loss (dashed)", fontsize=10)
    axes[1].set_ylabel("Validation macro-F1 (%)")
    axes[1].set_title("Selected epochs marked by circles", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.22)
    axes[1].legend(fontsize=7)
    export_figure(fig, directory, name)


def metric_comparison(group: list[dict], labels: list[str], scope: str, directory: Path,
                      name: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    all_values = []
    for key, title, offset, color in (("validation_accuracy", "Accuracy", -.10, COLORS[0]),
                                      ("validation_macro_f1", "Macro-F1", .10, COLORS[1])):
        values = [100 * r[key] for r in group]
        all_values.extend(values)
        positions = [i + offset for i in range(len(group))]
        ax.scatter(values, positions, color=color, label=title, s=42, zorder=3)
        for value, pos in zip(values, positions):
            ax.annotate(f"{value:.3f}", (value, pos), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=color)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(min(all_values) - .15, max(all_values) + .32)
    ax.set_xlabel(f"{scope} validation score (%)")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="best", fontsize=8)
    export_figure(fig, directory, name)


def generate(root: Path, architecture: Path, output: Path) -> None:
    runs = load_runs(root, architecture)
    tables = table_rows(runs)
    for name, rows in tables.items():
        write_csv(output / "tables" / name, rows)
    directory = output / "figures"
    pilot = tables["pilot_comparison.csv"]
    full = tables["full_architecture_comparison.csv"]
    seeds = tables["full_tiny_seed_stability.csv"]
    def histories(rows):
        return [runs[r["experiment_id"]] for r in rows]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        learning_curves(histories(pilot), directory, "pilot_learning_curves")
        batch = tables["pilot_batch_comparison.csv"]
        metric_comparison(batch, ["Batch 32", "Batch 64"], "Pilot Small", directory, "pilot_batch_comparison")
        learning_curves(histories(full), directory, "full_architecture_learning_curves")
        metric_comparison(full, [r["profile"].title() for r in full], "Full", directory, "full_architecture_performance")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for i, r in enumerate(full):
            x, y = r["parameters"] / 1e6, r["validation_macro_f1"] * 100
            ax.scatter(x, y, color=COLORS[i], s=55)
            ax.annotate(r["profile"].title(), (x, y), xytext=(5, 6), textcoords="offset points")
        ax.set_xlabel("Trainable parameters (millions)")
        ax.set_ylabel("Full validation macro-F1 (%)")
        ax.margins(x=.18, y=.25)
        ax.grid(alpha=.2)
        export_figure(fig, directory, "full_parameters_vs_macro_f1")
        learning_curves(histories(seeds), directory, "full_tiny_seed_learning_curves")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, key, title in zip(axes, ("validation_accuracy", "validation_macro_f1"),
                                  ("Accuracy", "Macro-F1")):
            values = [100 * r[key] for r in seeds]
            ax.scatter([str(r["seed"]) for r in seeds], values, color=COLORS[:3], s=45, zorder=3)
            ax.axhline(statistics.mean(values), color="#444444", linestyle="--", label="Mean")
            ax.set_ylim(min(values) - .18, max(values) + .18)
            ax.set_xlabel("Training seed")
            ax.set_ylabel(f"Validation {title} (%)")
            ax.grid(axis="y", alpha=.2)
            ax.legend(fontsize=8)
        export_figure(fig, directory, "full_tiny_seed_metrics")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, group, scope in zip(axes, (pilot, full + seeds[1:]), ("Pilot", "Full")):
            labels = [r["profile"].title() + (" B64" if r["batch_size"] == 64 else "")
                      if scope == "Pilot" else f"{r['profile'].title()} {r['seed']}" for r in group]
            values = [r["elapsed_seconds"] / 60 for r in group]
            bars = ax.bar(labels, values, color=[COLORS[i % len(COLORS)] for i in range(len(group))])
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
            ax.set_title(scope)
            ax.tick_params(axis="x", labelrotation=25 if scope == "Full" else 0)
            ax.set_ylabel("Elapsed time (min)")
            ax.set_ylim(0, max(values) * 1.2)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
        export_figure(fig, directory, "training_duration_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for regenerated tables and figures")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--architecture", type=Path, default=ARCHITECTURE)
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.root.resolve()):
        parser.error("Generate into a separate directory to protect consolidated artifacts.")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("The output directory must be empty or absent.")
    verify_inventory(args.root)
    generate(args.root, args.architecture, args.output_dir)
    print("Generated 7 tables and 8 figures in PNG and PDF.")


if __name__ == "__main__":
    main()
