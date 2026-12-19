"""Verify frozen artifacts or evaluate on validation and explicitly authorized held-out data."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from language_identification.evaluation.adapters import (  # noqa: E402
    fasttext_predictions, measure_efficiency, transformer_predictions,
)
from language_identification.evaluation.comparison import align_predictions, score_pairs  # noqa: E402
from language_identification.evaluation.held_out import (  # noqa: E402
    development_records, load_freeze, load_transformer, official_records, sha256_file,
    verify_archive, verify_native, verify_transformer_archive,
)
from language_identification.evaluation.reporting import write_json, write_reports  # noqa: E402
from language_identification.models.config import TransformerConfig  # noqa: E402
from language_identification.preprocessing.labels import LanguageLabelEncoder  # noqa: E402
from language_identification.preprocessing.vocabulary import CharacterVocabulary  # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def cpu_description() -> str:
    """Record the Linux CPU model when platform.processor is empty."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer-archive", type=Path, required=True)
    parser.add_argument("--fasttext-archive", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="Use the fixed development validation split only")
    mode.add_argument("--execute-held-out", action="store_true", help="Authorize the official test pass")
    parser.add_argument("--require-native", action="store_true", help="Check the imported native binding during preflight")
    args = parser.parse_args()
    if (args.validate or args.execute_held_out) and (args.data_root is None or args.output is None):
        parser.error("Evaluation requires --data-root and a new external --output directory.")
    if args.output and (args.output.resolve() == ROOT or ROOT in args.output.resolve().parents):
        parser.error("Output must be outside the repository.")

    freeze = load_freeze(ROOT)
    verify_transformer_archive(args.transformer_archive, freeze)
    verify_archive(args.fasttext_archive, freeze["fasttext"]["artifact"])
    if sha256_file(args.wheel) != freeze["fasttext"]["wheel_sha256"]:
        raise ValueError("The supplied FastText wheel differs from the frozen build.")
    with ZipFile(args.wheel) as wheel:
        members = [n for n in wheel.namelist() if n.startswith("fasttext_pybind.") and n.endswith(".so")]
        import hashlib
        if len(members) != 1 or hashlib.sha256(wheel.read(members[0])).hexdigest() != freeze["fasttext"]["binding_sha256"]:
            raise ValueError("The wheel's native extension differs from the frozen build.")
    native = verify_native(args.wheel, freeze) if args.require_native or args.validate or args.execute_held_out else None
    config = TransformerConfig.load(ROOT / "results/training/experiments/full/transformer_full_tiny_seed42_run001/model_config.json")
    encoder = LanguageLabelEncoder.load(ROOT / "results/preprocessing/full/label_encoder.json")
    vocabulary = CharacterVocabulary.load(ROOT / "results/preprocessing/full/vocabulary.json")
    if len(vocabulary) != config.vocab_size or encoder.num_classes != config.num_classes or config.max_length != 512:
        raise ValueError("Frozen mappings do not match the Transformer configuration.")
    if not (args.validate or args.execute_held_out):
        print(json.dumps({"status": "preflight_passed", "native_import_checked": native is not None,
                          "official_source_accessed": False}, indent=2))
        return

    import numpy as np
    import torch
    import fasttext

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = now()
    with tempfile.TemporaryDirectory(prefix="stage-6.14-models-") as temporary:
        temp = Path(temporary)
        checkpoint, binary = temp / "transformer.pt", temp / "fasttext.bin"
        verify_archive(args.transformer_archive, freeze["transformer"]["approved_reference"]["artifact"], checkpoint)
        verify_archive(args.fasttext_archive, freeze["fasttext"]["artifact"], binary)
        transformer = load_transformer(checkpoint, freeze, config)
        ft = fasttext.load_model(str(binary))
        from language_identification.baselines.fasttext import validate_model_labels
        validate_model_labels(ft, encoder)
        transformer_fn = lambda rows, size: transformer_predictions(transformer, rows, vocabulary, encoder.num_classes, batch_size=size)
        fasttext_fn = lambda rows, size: fasttext_predictions(ft, rows, encoder, batch_size=size)
        validation = development_records(args.data_root, ROOT, encoder)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        try:
            history = ROOT / "results/training/experiments/full/transformer_full_tiny_seed42_run001/training_history.csv"
            with history.open(encoding="utf-8", newline="") as stream:
                epoch_seconds = sum(float(row["epoch_seconds"]) for row in csv.DictReader(stream))
            provenance = {"started_utc": started, "scope": "validation" if args.validate else "held_out",
                          "platform": platform.platform(), "processor": cpu_description(), "logical_cpus": os.cpu_count(), "python": sys.version,
                          "torch": torch.__version__, "numpy": np.__version__, "native": native,
                          "device": "cpu", "precision": "fp32", "threads": torch.get_num_threads(),
                          "interop_threads": torch.get_num_interop_threads(), "batch_size": 32,
                          "freeze_sha256": sha256_file(ROOT / "results/fasttext/metadata/held_out_freeze_manifest.json"),
                          "base_git_head": freeze["source_revision"]["base_git_head"],
                          "model_identities": {"transformer": freeze["transformer"]["approved_reference"]["artifact"],
                                               "fasttext": freeze["fasttext"]["artifact"]},
                          "required_inference_assets": freeze["preprocessing_fingerprints"][:3],
                          "training_time_context": {"fasttext_training_seconds": json.loads((ROOT / "results/fasttext/metadata/selected_model.json").read_text(encoding="utf-8"))["candidate_results"][0]["training_seconds"],
                                                    "transformer_epoch_wall_seconds": epoch_seconds,
                                                    "transformer_history_sha256": sha256_file(history),
                                                    "transformer_device": "Tesla T4", "fasttext_device": "Kaggle CPU"},
                          "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in
                                          sorted((ROOT / "src/language_identification/evaluation").glob("*.py"))},
                          "entrypoint_sha256": sha256_file(Path(__file__))}
            env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
            try:
                provenance["git_head"] = subprocess.check_output(
                    ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"], cwd=ROOT, env=env,
                    stderr=subprocess.DEVNULL, text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                provenance["git_head"] = None
            if args.validate:
                a, b = transformer_fn(validation, 32), fasttext_fn(validation, 32)
                pairs = align_predictions(validation, a, b, encoder.num_classes)
                provenance["completed_utc"] = now()
                scores = score_pairs(pairs, encoder.num_classes)
                write_json(output / "validation_summary.json", {"provenance": provenance, "samples": len(pairs),
                           "models": {name: {"accuracy": s.accuracy, "macro_f1": s.macro_f1}
                                      for name, s in zip(("transformer", "fasttext"), scores, strict=True)}})
            else:
                efficiency = measure_efficiency(validation, transformer_fn, fasttext_fn)
                # This is the only official-source access and requires the explicit flag.
                official = official_records(args.data_root, ROOT, encoder, authorized=args.execute_held_out)
                a, b = transformer_fn(official, 32), fasttext_fn(official, 32)
                pairs = align_predictions(official, a, b, encoder.num_classes)
                provenance.update(inference_completed_utc=now(), efficiency=efficiency)
                write_reports(output, pairs, encoder.id_to_label, provenance)
        except Exception as exc:
            write_json(output / "failure.json", {"utc": now(), "scope": "validation" if args.validate else "held_out",
                       "error_type": type(exc).__name__, "error": str(exc), "automatic_retry": False})
            raise


if __name__ == "__main__":
    main()
