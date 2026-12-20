"""Prepare the current demo and practical synthetic audit from a frozen E06 archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA256 = "bd3752722ee0e494992e6972a977fa7d9087e5fe368475e56fe60843ef430a92"
DEMO_FILES = ("index.html", "style.css", "demo.mjs", "preprocessing.mjs", "runtime.mjs")
FIXTURES = ("config.json", "synthetic-fixtures.json", "operator_inventory.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output == ROOT or ROOT in output.parents:
        parser.error("Choose a new private external directory.")
    archive_hash = sha(args.archive.read_bytes())
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("Frozen E06 archive mismatch.")
    with ZipFile(args.archive) as z:
        config = json.loads(z.read("config.json"))
        paths = {**{f"assets/{k}": r for k, r in config["assets"].items()},
                 **{f"runtime/{k}": r for k, r in config["runtime_assets"].items()},
                 "synthetic-fixtures.json": config["synthetic_fixtures"],
                 "operator_inventory.json": config["operator_inventory"]}
        files = {name: z.read(name) for name in set(FIXTURES) | set(DEMO_FILES) | set(paths)}
        for name, ref in paths.items():
            if len(files[name]) != ref["size_bytes"] or sha(files[name]) != ref["sha256"]:
                raise ValueError(f"Frozen asset mismatch: {name}")
        for name in DEMO_FILES:
            current = (ROOT/"browser_e06"/name).read_bytes()
            if name != "demo.mjs" and current != files[name]:
                raise ValueError(f"Unexpected historical source change: {name}")
            files[name] = current
        # The existing synthetic evidence route is reused by this new practical
        # harness only in a disposable copy. The original source is unchanged.
        files["synthetic.html"] = (ROOT/"browser_e06/practical.html").read_bytes()
        files["synthetic.mjs"] = (ROOT/"browser_e06/practical.mjs").read_bytes()
        output.mkdir(parents=True)
        for name, data in files.items():
            p = (output/name).resolve()
            if output not in p.parents:
                raise ValueError("Unsafe bundle path.")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        manifest = {"archive_sha256": archive_hash, "scope": "authored synthetic UI only",
                    "files": [dict(path=n, size_bytes=len(b), sha256=sha(b)) for n,b in sorted(files.items())]}
        (output/"practical_bundle_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(f"{output}: {len(files)} verified/current files")


if __name__ == "__main__":
    main()
