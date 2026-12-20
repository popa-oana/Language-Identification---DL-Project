"""Visualize the largest recorded confusions without running either model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/held_out/run001"
SCOPES = ("official", "non_overlap")
MODELS = ("transformer", "fasttext")
TOP_PAIRS = 10


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_matrix(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    labels = rows[0][1:]
    if len(labels) != 235 or len(set(labels)) != 235 or [r[0] for r in rows[1:]] != labels:
        raise ValueError(f"Unexpected class order: {path}")
    matrix = np.array([[int(v) for v in r[1:]] for r in rows[1:]], dtype=np.int64)
    if matrix.shape != (235, 235) or np.any(matrix < 0) or np.any(matrix.sum(axis=1) == 0):
        raise ValueError(f"Invalid confusion counts: {path}")
    return labels, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output directory must be new.")
    manifest_path = SOURCE / "source_run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = {x["path"]: x for x in manifest["artifacts"]}
    matrices, fingerprints = {}, []
    labels = None
    for scope in SCOPES:
        for model in MODELS:
            name = f"{scope}/{model}_confusion.csv"
            path = SOURCE / name
            ref = index[name]
            if sha(path) != ref["sha256"] or path.stat().st_size != ref["size_bytes"]:
                raise ValueError(f"Source fingerprint mismatch: {path}")
            current, matrix = read_matrix(path)
            if labels is not None and current != labels:
                raise ValueError("Class mappings differ.")
            labels = current
            matrices[scope, model] = matrix
            fingerprints.append(ref)
    combined = matrices["official", "transformer"] + matrices["official", "fasttext"]
    pairs = sorted(((i, j) for i in range(235) for j in range(235) if i != j),
                   key=lambda ij: (-combined[ij], labels[ij[0]], labels[ij[1]]))[:TOP_PAIRS]
    chosen = list(dict.fromkeys(i for ij in pairs for i in ij))
    names = [labels[i] for i in chosen]
    rates = {}
    for key, matrix in matrices.items():
        selected = 100 * matrix[np.ix_(chosen, chosen)] / matrix.sum(axis=1)[chosen, None]
        np.fill_diagonal(selected, np.nan)
        rates[key] = selected
    vmax = max(float(np.nanmax(v)) for v in rates.values())
    args.output.mkdir(parents=True)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e9edf0")
    for scope in SCOPES:
        fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.7), layout="constrained")
        for ax, model in zip(axes, MODELS, strict=True):
            a = rates[scope, model]
            im = ax.imshow(a, vmin=0, vmax=vmax, cmap=cmap)
            ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names,
                   yticklabels=names, xlabel="Predicted language", ylabel="True language",
                   title="Transformer" if model == "transformer" else "FastText")
            ax.tick_params(axis="x", labelrotation=55, labelsize=10)
            ax.tick_params(axis="y", labelsize=10)
            for i in range(len(names)):
                for j in range(len(names)):
                    if i != j and a[i, j] > 0:
                        ax.text(j, i, f"{a[i,j]:.1f}", va="center", ha="center", fontsize=8,
                                color="white" if a[i, j] > vmax * .52 else "#172b39")
            ax.set_xticks(np.arange(len(names)+1)-.5, minor=True)
            ax.set_yticks(np.arange(len(names)+1)-.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=.5)
            ax.tick_params(which="minor", bottom=False, left=False)
        fig.colorbar(im, ax=axes, shrink=.72, label="Percent of all true-language examples")
        fig.suptitle(f"Focused language confusions — {scope.replace('_', '-').title()} scope\n"
                     "Top ten combined official error pairs; shared scale; diagonal omitted",
                     fontsize=13, fontweight="semibold")
        for ext in ("png", "pdf"):
            kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
            fig.savefig(args.output / f"{scope}_confusion_focus.{ext}", dpi=180,
                        bbox_inches="tight", pad_inches=.2, **kwargs)
        plt.close(fig)
    with (args.output / "top_directed_pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["rank", "scope", "true_language", "predicted_language", "model", "count", "true_support", "row_rate_percent"])
        for rank, (i, j) in enumerate(pairs, 1):
            for scope in SCOPES:
                for model in MODELS:
                    m = matrices[scope, model]
                    writer.writerow([rank, scope, labels[i], labels[j], model, int(m[i,j]),
                                     int(m[i].sum()), 100 * int(m[i,j]) / int(m[i].sum())])
    payload = {"scope": "visualization of existing aggregated confusion matrices only",
               "source_manifest_sha256": sha(manifest_path), "sources": fingerprints,
               "selection": "Top ten combined official directed off-diagonal counts; descending count, alphabetical ties; same label order and common color scale for both scopes and models",
               "labels": names, "maximum_rate_percent": vmax,
               "matplotlib": matplotlib.__version__, "numpy": np.__version__,
               "artifacts": [{"path": p.name, "size_bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(args.output.iterdir())]}
    (args.output / "integrity_manifest.json").write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
