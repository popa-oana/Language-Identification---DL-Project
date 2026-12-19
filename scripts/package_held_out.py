"""Build a portable, checksum-indexed Kaggle package without raw data or models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    if target == ROOT or ROOT in target.parents or target.exists():
        parser.error("Choose a new ZIP path outside the repository.")
    paths = set()
    for folder in ("src", "tests"):
        paths.update(p for p in (ROOT / folder).rglob("*.py") if "__pycache__" not in p.parts)
    paths.update(p for p in (ROOT / "results/fasttext").rglob("*") if p.is_file())
    paths.update((ROOT / "data/splits").glob("*.csv"))
    for name in ("scripts/evaluate_held_out.py", "scripts/train_fasttext.py", "scripts/package_held_out.py",
                 "configs/fasttext_candidates.json", "pyproject.toml", "requirements.txt", "requirements-fasttext.txt",
                 "docs/held_out_evaluation_protocol.md", "docs/held_out_evaluator_spec.md", "docs/held_out_kaggle.md"):
        paths.add(ROOT / name)
    freeze = json.loads((ROOT / "results/fasttext/metadata/held_out_freeze_manifest.json").read_text(encoding="utf-8"))

    def add_references(item: object) -> None:
        if isinstance(item, dict):
            if {"path", "size_bytes", "sha256"} <= item.keys() and not item["path"].startswith("/kaggle/"):
                path = (ROOT / item["path"]).resolve()
                if ROOT not in path.parents:
                    raise ValueError(f"Reference outside repository: {path}.")
                paths.add(path)
            for value in item.values():
                add_references(value)
        elif isinstance(item, list):
            for value in item:
                add_references(value)

    add_references(freeze)
    paths.update(ROOT / r["path"] for r in freeze["source_revision"]["fasttext_training_code_sha256"])
    paths.add(ROOT / "results/training/experiments/full/transformer_full_tiny_seed42_run001/training_history.csv")
    entries = []
    for p in sorted(paths):
        data = p.read_bytes()
        entries.append({"path": p.relative_to(ROOT).as_posix(), "size_bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
    manifest = json.dumps({"schema_version": 1, "files": entries}, indent=2).encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in entries:
            archive.write(ROOT / entry["path"], entry["path"])
        archive.writestr("transfer_manifest.json", manifest)
    with ZipFile(target) as archive:
        for entry in entries:
            data = archive.read(entry["path"])
            if len(data) != entry["size_bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Transfer verification failed: {entry['path']}.")
    print(f"{target}\n{len(entries)} files verified\nSHA-256 {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
