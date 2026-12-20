"""Build the presentation demo from the verified, immutable E06 synthetic archive."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from prepare_browser_practical import ARCHIVE_SHA256, FIXTURES, ROOT, sha

METADATA = "results/eda/tables/class_distribution.csv"
METADATA_SHA256 = "bcc3d62dbb31e16e64fd73db87cd08e2d780c7045ce2b62a57aa39c2a49f8d6c"
FREEZE_SHA256 = "b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e"
MODEL_HASHES = {
    "B": (889982, "62ebdcb59e475830450bfc5ed0490bffeacf425d637b5a0444b92d448983dfde"),
    "FP32": (3003895, "b53ea06697797fc2ffa6af06657231ff1bec23055249789f74f67cdfbba2d2ef"),
}


def language_names(metadata: bytes, labels: list[str]) -> dict[str, str]:
    """Require one nonempty WiLI name per untouched encoder label."""
    rows = list(csv.DictReader(io.StringIO(metadata.decode("utf-8-sig"))))
    mapping = {row["label"]: row["language"].strip() for row in rows}
    if (len(rows) != len(mapping) or len(labels) != 235 or len(set(labels)) != 235
            or set(mapping) != set(labels) or not all(mapping.values())):
        raise ValueError("WiLI language metadata and frozen encoder do not match.")
    return mapping


def build(archive: Path, output: Path) -> dict:
    output = output.resolve()
    if output.exists() or output == ROOT or ROOT in output.parents:
        raise ValueError("Choose a new private external directory.")
    archive_hash = sha(archive.read_bytes())
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("Frozen E06 archive mismatch.")
    freeze = (ROOT / "results/onnx_e05/selection/freeze_manifest.json").read_bytes()
    if sha(freeze) != FREEZE_SHA256:
        raise ValueError("Local E05 freeze manifest mismatch.")
    metadata = (ROOT / METADATA).read_bytes()
    eda = json.loads((ROOT / "results/eda/export_manifest.json").read_bytes())
    reference = next(item for item in eda["artifacts"] if item["path"] == METADATA)
    if (sha(metadata) != METADATA_SHA256 or reference["sha256"] != METADATA_SHA256
            or reference["size_bytes"] != len(metadata)):
        raise ValueError("WiLI language-name metadata mismatch.")
    with ZipFile(archive) as z:
        config = json.loads(z.read("config.json"))
        if config["freeze_sha256"] != FREEZE_SHA256 or config["scope"] != "synthetic only":
            raise ValueError("Incorrect E06 archive provenance.")
        paths = {**{f"assets/{k}": r for k, r in config["assets"].items()},
                 **{f"runtime/{k}": r for k, r in config["runtime_assets"].items()},
                 "synthetic-fixtures.json": config["synthetic_fixtures"],
                 "operator_inventory.json": config["operator_inventory"]}
        files = {name: z.read(name) for name in set(FIXTURES) | set(paths)}
        for name, ref in paths.items():
            if len(files[name]) != ref["size_bytes"] or sha(files[name]) != ref["sha256"]:
                raise ValueError(f"Frozen asset mismatch: {name}")
        for model, (size, digest) in MODEL_HASHES.items():
            graph = files["assets/" + config["models"][model]]
            if len(graph) != size or sha(graph) != digest:
                raise ValueError(f"Frozen graph mismatch: {model}")
        for name in ("preprocessing.mjs", "runtime.mjs"):
            archived = z.read(name)
            if archived != (ROOT / "browser_e06" / name).read_bytes():
                raise ValueError(f"Frozen source mismatch: {name}")
            files[name] = archived

    labels = json.loads(files["assets/label_encoder.json"])["id_to_label"]
    names = language_names(metadata, labels)
    sources = {}
    for extension, name in (("html", "index.html"), ("css", "style.css"), ("mjs", "demo.mjs")):
        path = ROOT / "browser_e06" / f"presentation.{extension}"
        data = path.read_bytes()
        files[name] = data
        sources[path.relative_to(ROOT).as_posix()] = sha(data)
    # Embed the verified, display-only names in the local module. All routes
    # remain unchanged, and the original frozen config and encoder stay intact.
    files["demo.mjs"] += ("\nstartDemo(Object.freeze(" + json.dumps(names, ensure_ascii=False, sort_keys=True)
                          + "));\n").encode("utf-8")
    output.mkdir(parents=True)
    for name, data in files.items():
        path = (output / name).resolve()
        if output not in path.parents:
            raise ValueError("Unsafe bundle path.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    manifest = {
        "scope": "presentation demo; authored input only",
        "archive_sha256": archive_hash,
        "freeze_sha256": FREEZE_SHA256,
        "language_names": {"path": METADATA, "sha256": METADATA_SHA256, "count": len(names)},
        "presentation_source_sha256": sources,
        "files": [dict(path=n, size_bytes=len(b), sha256=sha(b)) for n, b in sorted(files.items())],
    }
    (output / "presentation_bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = build(args.archive, args.output)
    print(f"{args.output}: {len(manifest['files'])} verified/current files; 235 language names")


if __name__ == "__main__":
    main()
