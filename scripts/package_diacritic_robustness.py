from __future__ import annotations

"""Build the validation-only E07 transfer from the existing frozen package inventory."""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
# The notebook runs these three unchanged test modules. The E04 tests load
# the frozen configuration and runner from disk, independently of src imports.
PREFLIGHT_FILES = (
    "pyproject.toml",
    "tests/test_diacritic_robustness.py",
    "tests/test_text_length.py",
    "tests/test_held_out_evaluation.py",
    "configs/text_length_e04.json",
    "scripts/evaluate_text_length.py",
)
EXTRAS = (
    "docs/diacritic_robustness_protocol.md",
    "scripts/evaluate_diacritic_robustness.py",
    "scripts/package_diacritic_robustness.py",
    "results/eda/tables/language_script_distribution.csv",
    "results/diacritic_robustness/cohort_audit001/cohort_summary.json",
)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: package_diacritic_robustness.py <new external zip>")
    target = Path(sys.argv[1]).resolve()
    if ROOT in target.parents or target.exists() or target.with_suffix(".zip.sha256").exists():
        raise ValueError("Choose a new external ZIP path.")
    with tempfile.TemporaryDirectory(prefix="e07-transfer-") as temp:
        base = Path(temp)/"base.zip"
        subprocess.run([sys.executable, str(ROOT/"scripts/package_held_out.py"), "--output", str(base)], check=True)
        with ZipFile(base) as archive:
            existing = json.loads(archive.read("transfer_manifest.json"))["files"]
        paths = {r["path"] for r in existing} | set(EXTRAS) | set(PREFLIGHT_FILES)
        records = []
        with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name in sorted(paths):
                p = (ROOT/name).resolve()
                if ROOT not in p.parents or p.suffix in {".pt", ".bin", ".onnx", ".zip", ".whl"}:
                    raise ValueError(f"Excluded transfer member: {name}")
                data = p.read_bytes()
                archive.writestr(name, data)
                records.append(dict(path=name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
            archive.writestr("transfer_manifest.json", json.dumps(dict(experiment="E07", schema_version=1, files=records), indent=2))
    with ZipFile(target) as archive:
        assert len(archive.namelist()) == len(records)+1
        for r in records:
            data = archive.read(r["path"])
            assert len(data) == r["size_bytes"] and hashlib.sha256(data).hexdigest() == r["sha256"]
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii")
    print(f"{target}\n{len(records)} verified files\nSHA-256 {digest}")


if __name__ == "__main__":
    main()
