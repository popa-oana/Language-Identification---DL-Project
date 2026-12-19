"""Extend the verified Stage 6.14 transfer with the E04-only entry point and protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = (
    "configs/text_length_e04.json", "docs/text_length_protocol.md", "docs/text_length_kaggle.md",
    "docs/research_plan.md", "scripts/evaluate_text_length.py", "scripts/package_text_length.py",
    "results/eda/tables/language_script_distribution.csv",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output.resolve()
    if target.exists() or ROOT == target or ROOT in target.parents or target.with_suffix(target.suffix + ".sha256").exists():
        parser.error("Choose a new external ZIP path and checksum path.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="e04-transfer-") as temp:
        base = Path(temp)/"base.zip"
        subprocess.run([sys.executable, str(ROOT/"scripts/package_held_out.py"), "--output", str(base)], check=True)
        with ZipFile(base) as archive:
            entries = json.loads(archive.read("transfer_manifest.json"))["files"]
            paths = {e["path"] for e in entries} | set(EXTRAS)
        # Read current bytes again so the final inventory describes the exact transferred files.
        records = []
        with ZipFile(target, "x") as archive:
            for name in sorted(paths):
                path = (ROOT/name).resolve()
                if ROOT not in path.parents or path.suffix in (".pt", ".bin", ".whl", ".zip"):
                    raise ValueError(f"Unsafe or excluded transfer member: {name}")
                data = path.read_bytes()
                records.append({"path": name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
                info = ZipInfo(name, date_time=(1980,1,1,0,0,0))
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, data, compresslevel=6)
            info = ZipInfo("transfer_manifest.json", date_time=(1980,1,1,0,0,0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, json.dumps({"schema_version":1,"experiment":"E04","files":records}, indent=2), compresslevel=6)
        with ZipFile(target) as archive:
            if len(archive.namelist()) != len(records)+1:
                raise ValueError("Invalid transfer member cardinality.")
            for r in records:
                data = archive.read(r["path"])
                if len(data) != r["size_bytes"] or hashlib.sha256(data).hexdigest() != r["sha256"]:
                    raise ValueError(f"Bad checksum: {r['path']}.")
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with target.with_suffix(target.suffix + ".sha256").open("x", encoding="ascii") as f:
        f.write(f"{digest}  {target.name}\n")
    print(f"{target}\n{len(records)} verified files\nSHA-256 {digest}")


if __name__ == "__main__":
    main()
