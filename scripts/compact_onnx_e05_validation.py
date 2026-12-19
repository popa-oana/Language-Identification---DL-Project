"""Retain aggregate E05 evidence without private per-example predictions or logits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or sha(args.archive) != args.expected_sha256:
        parser.error("Require a fresh destination and matching approved archive digest.")
    with ZipFile(args.archive) as z:
        manifest = json.loads(z.read("integrity_manifest.json"))
        entries = manifest["artifacts"]
        names = {r["path"] for r in entries} | {"integrity_manifest.json", "independent_audit.json"}
        if len(z.namelist()) != len(names) or set(z.namelist()) != names:
            raise ValueError("Invalid run archive inventory.")
        for r in entries:
            data = z.read(r["path"])
            if len(data) != r["size_bytes"] or hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError(f"Artifact mismatch: {r['path']}.")
        audit = json.loads(z.read("independent_audit.json"))
        if not audit["independent_metrics_match"] or audit["audited_conditions"] != 8 or audit["selected_variant"] is not None:
            raise ValueError("Invalid independent audit status.")
        if audit["manifest_sha256"] != hashlib.sha256(z.read("integrity_manifest.json")).hexdigest():
            raise ValueError("Source manifest mismatch.")
        summary = json.loads(z.read("validation_metrics.json"))
        for conditions in summary["metrics"].values():
            for metrics in conditions.values():
                del metrics["confusion_matrix"]
                del metrics["per_class"]
        for condition in summary["latency"].values():
            for model in condition["models"].values():
                del model["batch_ms"]
        args.output.mkdir(parents=True)
        for name in ("global_metrics.csv", "per_language_metrics.csv", "preflight.json", "independent_audit.json"):
            (args.output / name).write_bytes(z.read(name))
        (args.output / "source_integrity_manifest.json").write_bytes(z.read("integrity_manifest.json"))
        (args.output / "validation_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    inventory = {"source_archive": {"filename": args.archive.name, "sha256": args.expected_sha256,
                                    "size_bytes": args.archive.stat().st_size},
                 "artifacts": [{"path": p.name, "size_bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(args.output.iterdir())]}
    (args.output / "compact_integrity_manifest.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Retained {len(inventory['artifacts'])} aggregate evidence files in {args.output}.")


if __name__ == "__main__":
    main()
