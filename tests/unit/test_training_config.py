"""Tests for the immutable training and AdamW configurations."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from language_identification.models import TransformerConfig
from language_identification.training import OptimizerConfig, TrainingConfig


def test_default_training_protocol() -> None:
    config = TrainingConfig()
    assert config.to_dict() == {
        "schema_version": 1,
        "batch_size": 32,
        "max_epochs": 20,
        "early_stopping_patience": 3,
        "min_delta": 0.0,
        "selection_metric": "validation_macro_f1",
        "seed": 42,
        "device": "auto",
        "precision": "fp32",
        "num_workers": 0,
        "pin_memory": False,
        "optimizer": {
            "schema_version": 1,
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-8,
        },
    }
    assert config.optimizer == OptimizerConfig()
    assert config.optimizer is not TrainingConfig().optimizer


def test_custom_configuration_and_boundaries() -> None:
    optimizer = OptimizerConfig(
        learning_rate=1, weight_decay=0, beta1=0, beta2=0.999999, epsilon=1e-12
    )
    config = TrainingConfig(
        batch_size=1, max_epochs=1, early_stopping_patience=3, min_delta=0,
        seed=TrainingConfig.MAX_SEED, device="cuda", num_workers=2,
        pin_memory=True, optimizer=optimizer,
    )
    assert type(optimizer.learning_rate) is float
    assert type(config.min_delta) is float
    assert config.device == "cuda"
    assert TrainingConfig(seed=0, device="cpu").seed == 0
    assert replace(config, min_delta=-0.0).to_json() == config.to_json()
    assert TrainingConfig.from_json(config.to_json()) == config


@pytest.mark.parametrize("field", ["batch_size", "max_epochs", "early_stopping_patience", "seed", "num_workers"])
@pytest.mark.parametrize("value", [True, False, 1.0, "1", None])
def test_training_integer_types(field: str, value: object) -> None:
    with pytest.raises(TypeError, match=field):
        TrainingConfig(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("batch_size", 0), ("batch_size", -1), ("max_epochs", 0), ("max_epochs", -1),
     ("early_stopping_patience", 0), ("early_stopping_patience", -1),
     ("seed", -1), ("seed", 1 << 32), ("num_workers", -1)],
)
def test_training_integer_ranges(field: str, value: int) -> None:
    with pytest.raises(ValueError, match=field):
        TrainingConfig(**{field: value})


@pytest.mark.parametrize("field", ["learning_rate", "weight_decay", "beta1", "beta2", "epsilon"])
@pytest.mark.parametrize("value", [True, False, "0.1", None, 1j])
def test_optimizer_real_types(field: str, value: object) -> None:
    with pytest.raises(TypeError, match=field):
        OptimizerConfig(**{field: value})


@pytest.mark.parametrize("field", ["learning_rate", "weight_decay", "beta1", "beta2", "epsilon"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 10**400])
def test_optimizer_rejects_nonfinite_values(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        OptimizerConfig(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("learning_rate", 0), ("learning_rate", -0.1), ("weight_decay", -0.1),
     ("beta1", -0.1), ("beta1", 1), ("beta2", -0.1), ("beta2", 1),
     ("epsilon", 0), ("epsilon", -1e-8)],
)
def test_optimizer_ranges(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        OptimizerConfig(**{field: value})


@pytest.mark.parametrize("value", [True, False, "0", None])
def test_min_delta_rejects_invalid_types(value: object) -> None:
    with pytest.raises(TypeError, match="min_delta"):
        TrainingConfig(min_delta=value)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), -float("inf"), 10**400])
def test_min_delta_rejects_invalid_values(value: float) -> None:
    with pytest.raises(ValueError, match="min_delta"):
        TrainingConfig(min_delta=value)


@pytest.mark.parametrize(
    ("field", "value"),
    [("device", "gpu"), ("device", "CUDA"), ("device", ""),
     ("precision", "fp16"), ("precision", "bf16"),
     ("selection_metric", "accuracy"), ("selection_metric", "train_loss")],
)
def test_unsupported_choices(field: str, value: str) -> None:
    with pytest.raises(ValueError, match=field):
        TrainingConfig(**{field: value})


@pytest.mark.parametrize("field", ["device", "precision", "selection_metric"])
@pytest.mark.parametrize("value", [True, 1, None])
def test_choice_types(field: str, value: object) -> None:
    with pytest.raises(TypeError, match=field):
        TrainingConfig(**{field: value})


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_pin_memory_requires_boolean(value: object) -> None:
    with pytest.raises(TypeError, match="pin_memory"):
        TrainingConfig(pin_memory=value)


@pytest.mark.parametrize("value", [None, {}, "adamw", 1])
def test_optimizer_requires_validated_configuration(value: object) -> None:
    with pytest.raises(TypeError, match="optimizer"):
        TrainingConfig(optimizer=value)


def test_configs_are_frozen_slotted_and_hashable() -> None:
    config = TrainingConfig()
    with pytest.raises(FrozenInstanceError):
        config.batch_size = 64
    with pytest.raises(FrozenInstanceError):
        config.optimizer.beta1 = 0.8
    assert not hasattr(config, "__dict__")
    assert not hasattr(config.optimizer, "__dict__")
    assert hash(config) == hash(TrainingConfig())
    assert replace(config, batch_size=64).batch_size == 64
    assert config.batch_size == 32


@pytest.mark.parametrize("config", [TrainingConfig(), OptimizerConfig()])
def test_json_and_file_round_trip(config: TrainingConfig | OptimizerConfig, tmp_path: Path) -> None:
    text = config.to_json()
    assert text == config.to_json()
    assert text.endswith("\n") and "\r" not in text
    assert json.loads(text) == config.to_dict()
    assert type(config).from_dict(config.to_dict()) == config
    assert type(config).from_json(text) == config
    path = tmp_path / "config.json"
    config.save(path)
    assert path.read_bytes() == text.encode("utf-8")
    assert type(config).load(path) == config


@pytest.mark.parametrize("config_type", [TrainingConfig, OptimizerConfig])
@pytest.mark.parametrize("text", ["{", "[]", "null", '"text"', "1", "{}"])
def test_invalid_json_roots(config_type: type, text: str) -> None:
    with pytest.raises(ValueError):
        config_type.from_json(text)


@pytest.mark.parametrize("config_type", [TrainingConfig, OptimizerConfig])
@pytest.mark.parametrize("version", [True, 1.0, 0, 2, "1", None])
def test_schema_versions_are_strict(config_type: type, version: object) -> None:
    payload = config_type().to_dict()
    payload["schema_version"] = version
    with pytest.raises(ValueError, match="schema_version"):
        config_type.from_json(json.dumps(payload))


@pytest.mark.parametrize("config_type", [TrainingConfig, OptimizerConfig])
def test_missing_and_unknown_fields(config_type: type) -> None:
    original = config_type().to_dict()
    for field in original:
        payload = original.copy()
        del payload[field]
        with pytest.raises(ValueError):
            config_type.from_dict(payload)
    with pytest.raises(ValueError, match="fields"):
        config_type.from_dict({**original, "unexpected": 1})


@pytest.mark.parametrize("value", [None, "adamw", {}, {"schema_version": 2}, {"schema_version": 1}])
def test_nested_optimizer_is_validated(value: object) -> None:
    payload = TrainingConfig().to_dict()
    payload["optimizer"] = value
    with pytest.raises((TypeError, ValueError)):
        TrainingConfig.from_json(json.dumps(payload))


def test_nested_deserialization_does_not_mutate_input() -> None:
    payload = TrainingConfig().to_dict()
    original = json.dumps(payload)
    assert TrainingConfig.from_dict(payload) == TrainingConfig()
    assert json.dumps(payload) == original


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_json_rejects_nonfinite_numbers(constant: str) -> None:
    text = OptimizerConfig().to_json().replace('"learning_rate": 0.0003', f'"learning_rate": {constant}')
    with pytest.raises(ValueError):
        OptimizerConfig.from_json(text)


def test_duplicate_nested_fields_are_rejected() -> None:
    text = TrainingConfig().to_json().replace('"beta1": 0.9', '"beta1": 0.9, "beta1": 0.8')
    with pytest.raises(ValueError, match="Duplicate"):
        TrainingConfig.from_json(text)


def test_invalid_json_input_and_encoding(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="text"):
        TrainingConfig.from_json(None)
    path = tmp_path / "invalid.json"
    path.write_bytes(b"\xff")
    with pytest.raises(UnicodeError):
        TrainingConfig.load(path)


@pytest.mark.parametrize("scope", [(679, 20), (10363, 235)])
@pytest.mark.parametrize("profile", ["tiny", "small", "medium"])
def test_training_and_architecture_configurations_are_independent(
    scope: tuple[int, int], profile: str
) -> None:
    architecture = getattr(TransformerConfig, profile)(*scope)
    training = TrainingConfig(batch_size=64, seed=123)
    assert TransformerConfig.from_json(architecture.to_json()) == architecture
    assert TrainingConfig.from_json(training.to_json()) == training
    assert (architecture.vocab_size, architecture.num_classes) == scope
    assert "vocab_size" not in training.to_dict()
    assert "num_classes" not in training.to_dict()


def test_cuda_configuration_does_not_import_torch() -> None:
    source = Path(__file__).resolve().parents[2] / "src"
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from language_identification.training import TrainingConfig; "
        "assert TrainingConfig(device='cuda').device == 'cuda'; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(source)], check=True)
