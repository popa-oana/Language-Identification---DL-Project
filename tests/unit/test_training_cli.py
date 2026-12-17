"""CLI integration tests using synthetic development artifacts only."""

import importlib.util
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from test_training_pipeline import one_thread, preserve_state, synthetic_request

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "train_transformer.py"


def load_cli():
    spec = importlib.util.spec_from_file_location("training_cli_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(request):
    return [
        "--scope", request.scope, "--profile", request.profile,
        "--data-root", str(request.data_root), "--preprocessing-root", str(request.preprocessing_root),
        "--manifest-root", str(request.manifest_root), "--architecture-root", str(request.architecture_root),
        "--output-dir", str(request.output_dir), "--run-id", str(request.run_id),
    ]


def test_help_missing_and_incompatible_arguments():
    cli = load_cli()
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["--help"])
    assert help_exit.value.code == 0
    with pytest.raises(SystemExit) as missing:
        cli.main([])
    assert missing.value.code == 2
    args = ["--scope", "pilot", "--profile", "tiny", "--data-root", ".", "--preprocessing-root", ".",
            "--output-dir", ".", "--run-id", "1"]
    for extra in (["--resume"], ["--resume", "--config", "config.json", "--seed", "42"],
                  ["--resume", "--config", "config.json", "--device", "cpu"], ["--recover"],
                  ["--resume", "--recover", "--dry-run", "--config", "config.json"]):
        with pytest.raises(SystemExit) as invalid:
            cli.main(args + extra)
        assert invalid.value.code == 2


def test_dry_run_and_explicit_override(synthetic_request, tmp_path, capsys):
    cli = load_cli()
    config = tmp_path / "training.json"
    synthetic_request.config.save(config)
    assert cli.main(arguments(synthetic_request) + ["--config", str(config), "--seed", "2026", "--dry-run"]) == 0
    output = capsys.readouterr()
    assert "Preflight passed" in output.out and "seed2026" in output.out
    assert not synthetic_request.output_dir.exists()
    assert cli.main(arguments(synthetic_request) + ["--config", str(tmp_path / "missing.json"), "--dry-run"]) == 1
    assert "Training error" in capsys.readouterr().err


def test_import_does_not_run_training(monkeypatch):
    from language_identification.training import pipeline

    def forbidden(*args, **kwargs):
        raise AssertionError("Import must not launch training.")

    monkeypatch.setattr(pipeline, "run_training_pipeline", forbidden)
    original_path = sys.path.copy()
    assert callable(load_cli().main)
    assert sys.path == original_path


@pytest.mark.parametrize(("cause", "status", "diagnostic"), [
    (KeyboardInterrupt, 130, "Training interrupted"),
    (RuntimeError, 1, "Training error"),
])
def test_later_epoch_failure_preserves_published_checkpoint(synthetic_request, tmp_path, monkeypatch, capsys,
                                                            cause, status, diagnostic):
    from language_identification.training import CheckpointManager, ExperimentMetadata, load_checkpoint, runner
    from language_identification.training import pipeline

    cli = load_cli()
    config = tmp_path / "training.json"
    synthetic_request.config.save(config)
    original = runner.train_one_epoch
    calls = []

    def interrupt_second(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise cause("injected failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "train_one_epoch", interrupt_second)
    assert cli.main(arguments(synthetic_request) + ["--config", str(config)]) == status
    error = capsys.readouterr().err
    assert diagnostic in error and "last verified published epoch=1" in error
    directory, = synthetic_request.output_dir.iterdir()
    metadata = ExperimentMetadata.load(directory / "experiment_metadata.json")
    root, _ = pipeline._artifact_paths(synthetic_request, pipeline.ExperimentScope.PILOT)
    loaded = load_checkpoint(CheckpointManager(directory), expected_metadata=metadata, artifact_root=root)
    assert loaded.state.completed_epochs == 1
    assert len(list((directory / "generations").glob("*.pt"))) == 1
    assert len(calls) == 2
    assert cli.main(arguments(synthetic_request) + ["--config", str(config)]) == 1
    assert len(calls) == 2


def test_cli_subprocess_new_and_resume(synthetic_request, tmp_path):
    config = tmp_path / "training.json"
    replace(synthetic_request.config, max_epochs=1).save(config)
    # The test driver changes reference counts only in its own synthetic process.
    driver = (
        "import runpy; from language_identification.training import pipeline; "
        "pipeline._REFERENCE_COUNTS['pilot']=(4,2,2); "
        "runpy.run_path(r'" + str(SCRIPT).replace("'", "\\'") + "', run_name='__main__')"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args = arguments(synthetic_request) + ["--config", str(config)]
    for extra, expected in (([], "Status: max_epochs"), (["--resume"], "Status: max_epochs")):
        result = subprocess.run([sys.executable, "-B", "-c", driver, *args, *extra], cwd=ROOT,
                                env=env, text=True, capture_output=True, timeout=120)
        assert result.returncode == 0, result.stderr
        assert expected in result.stdout and "Latest:" in result.stdout and "Best:" in result.stdout
    result = subprocess.run([sys.executable, "-B", "-c", driver, *args], cwd=ROOT,
                            env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 1 and "already exists" in result.stderr
