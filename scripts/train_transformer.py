"""Command-line entry point for development-only Transformer training."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from language_identification.training.config import TrainingConfig
from language_identification.training.runner import TrainingRunError
from language_identification.training.pipeline import (
    PROJECT_ROOT, TrainingProgress, TrainingRequest, recover_training_pipeline,
    run_training_pipeline, validate_training_pipeline,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the same CLI for direct execution and parser tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=("pilot", "full"))
    parser.add_argument("--profile", required=True, choices=("tiny", "small", "medium"))
    parser.add_argument("--config", type=Path, help="TrainingConfig JSON; required for resume.")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing x_train.txt and y_train.txt.")
    parser.add_argument("--preprocessing-root", type=Path, required=True, help="Stage 4 preprocessing export directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Parent directory for experiment IDs.")
    parser.add_argument("--run-id", type=int, required=True, help="Positive experiment run number.")
    parser.add_argument("--manifest-root", type=Path, default=PROJECT_ROOT / "data" / "splits")
    parser.add_argument("--architecture-root", type=Path,
                        default=PROJECT_ROOT / "results" / "model_architecture" / "configurations")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Override the new-run configuration.")
    parser.add_argument("--seed", type=int, help="Override the new-run configuration.")
    parser.add_argument("--resume", action="store_true", help="Explicitly restore the latest checkpoint.")
    parser.add_argument("--recover", action="store_true",
                        help="With --resume, explicitly promote a valid fallback and exit without training.")
    parser.add_argument("--dry-run", action="store_true", help="Validate without creating files or training.")
    return parser


def _print_progress(event: TrainingProgress) -> None:
    print(
        f"{event.experiment_id} {event.device} epoch={event.epoch} step={event.global_step} "
        f"train_loss={event.training_loss:.6f} val_loss={event.validation_loss:.6f} "
        f"val_accuracy={event.validation_accuracy:.6f} val_macro_f1={event.validation_macro_f1:.6f} "
        f"best_epoch={event.best_epoch} no_improvement={event.epochs_without_improvement} "
        f"seconds={event.duration_seconds:.3f} checkpoint={event.latest} status={event.status}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the shared Python pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.recover and (not args.resume or args.dry_run):
        parser.error("--recover requires --resume and cannot be combined with --dry-run.")
    if args.resume and (args.config is None or args.seed is not None or args.device is not None):
        parser.error("--resume requires --config and does not permit --seed or --device overrides.")
    try:
        config = TrainingConfig.load(args.config) if args.config else TrainingConfig()
        overrides = {name: getattr(args, name) for name in ("seed", "device") if getattr(args, name) is not None}
        config = replace(config, **overrides)
        request = TrainingRequest(
            scope=args.scope, profile=args.profile, config=config, data_root=args.data_root,
            preprocessing_root=args.preprocessing_root, output_dir=args.output_dir, run_id=args.run_id,
            manifest_root=args.manifest_root, architecture_root=args.architecture_root, resume=args.resume,
        )
        if args.recover:
            recovered = recover_training_pipeline(request)
            print(f"Recovery: {recovered.experiment_id} generation={recovered.generation} "
                  f"epoch={recovered.epoch} directory={recovered.experiment_dir}")
            print(f"Reason: {recovered.reason or 'Active checkpoint is valid; no promotion needed.'}")
        elif args.dry_run:
            result = validate_training_pipeline(request)
            print(f"Preflight passed: {result.experiment_id} device={result.device} "
                  f"training={result.training_samples} validation={result.validation_samples} "
                  f"classes={result.num_classes} completed_epochs={result.completed_epochs} "
                  f"directory={result.experiment_dir}")
        else:
            result = run_training_pipeline(request, progress=_print_progress)
            print(f"Experiment: {result.metadata.experiment_id}")
            print(f"Directory: {result.experiment_dir}")
            print(f"Status: {result.fit.status}; epochs={result.fit.completed_epochs}; "
                  f"best_epoch={result.fit.best_epoch}")
            for role, generation in (("Latest", result.fit.latest), ("Best", result.fit.best)):
                if generation is not None:
                    print(f"{role}: {result.experiment_dir / generation.artifact.path}")
        return 0
    except TrainingRunError as exc:
        print(f"Training {'interrupted' if exc.interrupted else 'error'}: {exc}", file=sys.stderr)
        return 130 if exc.interrupted else 1
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Training error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Training interrupted. Resume from the last published checkpoint.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
