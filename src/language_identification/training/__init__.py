"""Training configuration, reproducibility, and experiment metadata."""

from language_identification.training.config import OptimizerConfig, TrainingConfig

__all__ = [
    "OptimizerConfig",
    "TrainingConfig",
    "RandomState",
    "resolve_device",
    "seed_everything",
    "capture_random_state",
    "restore_random_state",
    "ArtifactFingerprint",
    "ExperimentManifest",
    "ExperimentMetadata",
    "GitProvenance",
    "RuntimeMetadata",
    "collect_git_provenance",
    "create_experiment_directory",
    "create_experiment_metadata",
    "fingerprint_file",
    "make_experiment_id",
    "verify_experiment_manifest",
    "write_experiment_manifest",
    "EpochTrainingResult",
    "EpochValidationResult",
    "TrainingEngineError",
    "build_optimizer",
    "build_criterion",
    "train_one_epoch",
    "validate_one_epoch",
    "EarlyStoppingState",
    "update_early_stopping",
    "EpochMetrics",
    "EpochRecord",
    "TrainingHistory",
    "TrainingState",
    "CheckpointGeneration",
    "CheckpointManifest",
    "CheckpointManager",
    "LoadedCheckpoint",
    "RestoredTraining",
    "save_checkpoint",
    "load_checkpoint",
    "validate_checkpoint",
    "restore_checkpoint",
    "FitResult",
    "TrainingRunError",
    "fit",
    "resume_training",
    "TrainingRequest",
    "PreflightResult",
    "TrainingProgress",
    "TrainingResult",
    "RecoveryResult",
    "validate_training_pipeline",
    "run_training_pipeline",
    "recover_training_pipeline",
]

_REPRODUCIBILITY = {
    "RandomState", "resolve_device", "seed_everything",
    "capture_random_state", "restore_random_state",
}
_ENGINE = {
    "EpochTrainingResult", "EpochValidationResult", "TrainingEngineError",
    "build_optimizer", "build_criterion", "train_one_epoch", "validate_one_epoch",
}
_EARLY_STOPPING = {"EarlyStoppingState", "update_early_stopping"}
_STATE = {"EpochMetrics", "EpochRecord", "TrainingHistory", "TrainingState"}
_CHECKPOINTS = {
    "CheckpointGeneration", "CheckpointManifest", "CheckpointManager", "LoadedCheckpoint",
    "RestoredTraining", "save_checkpoint", "load_checkpoint", "validate_checkpoint", "restore_checkpoint",
}
_RUNNER = {"FitResult", "TrainingRunError", "fit", "resume_training"}
_PIPELINE = {
    "TrainingRequest", "PreflightResult", "TrainingProgress", "TrainingResult", "RecoveryResult",
    "validate_training_pipeline", "run_training_pipeline", "recover_training_pipeline",
}
_EXPERIMENTS = (set(__all__) - _REPRODUCIBILITY - _ENGINE - _EARLY_STOPPING - _STATE
                - _CHECKPOINTS - _RUNNER - _PIPELINE - {"OptimizerConfig", "TrainingConfig"})


def __getattr__(name: str) -> object:
    """Load PyTorch-dependent interfaces only when explicitly requested."""
    if name in _REPRODUCIBILITY:
        from language_identification.training import reproducibility

        return getattr(reproducibility, name)
    if name in _EXPERIMENTS:
        from language_identification.training import experiments

        return getattr(experiments, name)
    if name in _ENGINE:
        from language_identification.training import engine

        return getattr(engine, name)
    if name in _EARLY_STOPPING:
        from language_identification.training import early_stopping

        return getattr(early_stopping, name)
    if name in _STATE:
        from language_identification.training import state

        return getattr(state, name)
    if name in _CHECKPOINTS:
        from language_identification.training import checkpoints

        return getattr(checkpoints, name)
    if name in _RUNNER:
        from language_identification.training import runner

        return getattr(runner, name)
    if name in _PIPELINE:
        from language_identification.training import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
