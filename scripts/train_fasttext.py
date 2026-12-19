"""Run one declared supervised FastText candidate on development data only."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from language_identification.baselines.fasttext import load_candidates
from language_identification.baselines.fasttext_runner import (
    PROJECT_ROOT, run_candidate, write_integrity_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Original WiLI ZIP; verify MD5 and extract only train files.")
    source.add_argument("--data-root", type=Path, help="Extracted original training files; verify their SHA-256.")
    parser.add_argument("--candidates", type=Path, default=PROJECT_ROOT / "configs/fasttext_candidates.json")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New external directory for this run.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = args.output_dir.resolve()
    if output.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("Output must be outside the repository.")
    candidates = load_candidates(args.candidates)
    if args.candidate not in candidates:
        raise ValueError(f"Unknown candidate: {args.candidate}.")
    if args.worker:
        if not output.is_dir() or {p.name for p in output.iterdir()} != {"run.log"}:
            raise ValueError("Worker requires a fresh run directory containing only its log.")
        run_candidate(name=args.candidate, config=candidates[args.candidate], candidates_path=args.candidates,
                      output_dir=output, archive=args.archive, data_root=args.data_root)
        return 0
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
               "--candidate", args.candidate, "--candidates", str(args.candidates.resolve()), "--output-dir", str(output)]
    command += (["--archive", str(args.archive.resolve())] if args.archive is not None
                else ["--data-root", str(args.data_root.resolve())])
    with (output / "run.log").open("xb") as log:
        print(f"Running {args.candidate}; native progress: {output / 'run.log'}", flush=True)
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    write_integrity_manifest(output, exit_code=result.returncode)
    print(f"Exit code {result.returncode}; artifacts: {output}", flush=True)
    return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"FastText run error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
