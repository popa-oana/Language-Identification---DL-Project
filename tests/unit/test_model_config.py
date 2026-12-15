"""Tests for the immutable Transformer architecture configuration."""

from __future__ import annotations

import json
import random
from dataclasses import FrozenInstanceError, replace

import pytest

from language_identification.models import TransformerConfig


@pytest.fixture
def config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=15, num_classes=3, pad_id=2, max_length=17,
        d_model=9, num_heads=3, num_layers=2, ff_dim=13, dropout=0.1,
    )


def test_custom_configuration_and_derived_dimension(config: TransformerConfig) -> None:
    assert config.head_dim == 3
    assert config.layer_norm_eps == 1e-5
    assert config.pad_id == 2
    minimal = TransformerConfig(3, 1, 0, 1, 1, 1, 1, 1, 0)
    assert minimal.head_dim == 1
    assert minimal.dropout == 0.0
    assert type(minimal.dropout) is float


@pytest.mark.parametrize("dropout", [0, -0.0, 0.5, 0.999999])
def test_dropout_boundaries(config: TransformerConfig, dropout: float) -> None:
    assert replace(config, dropout=dropout).dropout == dropout


@pytest.mark.parametrize("eps", [1, 1e-12, 0.25])
def test_valid_epsilon(config: TransformerConfig, eps: float) -> None:
    result = replace(config, layer_norm_eps=eps)
    assert result.layer_norm_eps == eps
    assert type(result.layer_norm_eps) is float


@pytest.mark.parametrize(
    "field", ["vocab_size", "num_classes", "pad_id", "max_length", "d_model",
              "num_heads", "num_layers", "ff_dim"]
)
@pytest.mark.parametrize("value", [True, False, 1.0, "1", None, [], 1j])
def test_integer_fields_reject_incompatible_types(
    config: TransformerConfig, field: str, value: object
) -> None:
    with pytest.raises(TypeError, match=field):
        replace(config, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("vocab_size", 2), ("vocab_size", -1), ("pad_id", -1), ("pad_id", 15),
     ("num_classes", 0), ("num_classes", -1), ("max_length", 0),
     ("max_length", -1), ("d_model", 0), ("d_model", -1), ("num_heads", 0),
     ("num_heads", -1), ("num_layers", 0), ("num_layers", -1),
     ("ff_dim", 0), ("ff_dim", -1)],
)
def test_integer_fields_reject_invalid_values(
    config: TransformerConfig, field: str, value: int
) -> None:
    with pytest.raises(ValueError, match=field):
        replace(config, **{field: value})


def test_model_dimension_must_divide_into_heads(config: TransformerConfig) -> None:
    with pytest.raises(ValueError, match="d_model.*num_heads"):
        replace(config, num_heads=2)


@pytest.mark.parametrize("field", ["dropout", "layer_norm_eps"])
@pytest.mark.parametrize("value", [True, False, "0.1", None, [], 1j])
def test_real_fields_reject_incompatible_types(
    config: TransformerConfig, field: str, value: object
) -> None:
    with pytest.raises(TypeError, match=field):
        replace(config, **{field: value})


@pytest.mark.parametrize("field", ["dropout", "layer_norm_eps"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 10**400])
def test_real_fields_reject_nonfinite_values(
    config: TransformerConfig, field: str, value: float
) -> None:
    with pytest.raises(ValueError, match=field):
        replace(config, **{field: value})


@pytest.mark.parametrize("value", [-0.1, 1, 1.1])
def test_invalid_dropout(config: TransformerConfig, value: float) -> None:
    with pytest.raises(ValueError, match="dropout"):
        replace(config, dropout=value)


@pytest.mark.parametrize("value", [0, -0.1])
def test_invalid_epsilon(config: TransformerConfig, value: float) -> None:
    with pytest.raises(ValueError, match="layer_norm_eps"):
        replace(config, layer_norm_eps=value)


@pytest.mark.parametrize("scope", [(679, 20), (10363, 235)])
@pytest.mark.parametrize(
    ("profile", "expected"),
    [("tiny", (64, 2, 1, 128)), ("small", (128, 4, 2, 256)),
     ("medium", (256, 8, 4, 512))],
)
def test_candidate_profiles(
    scope: tuple[int, int], profile: str, expected: tuple[int, int, int, int]
) -> None:
    factory = getattr(TransformerConfig, profile)
    result = factory(*scope, pad_id=1, max_length=123)
    assert (result.vocab_size, result.num_classes, result.pad_id, result.max_length) == (
        *scope, 1, 123
    )
    assert (result.d_model, result.num_heads, result.num_layers, result.ff_dim) == expected
    assert result.head_dim == 32
    assert result.dropout == 0.1
    assert result.layer_norm_eps == 1e-5
    assert TransformerConfig.from_json(result.to_json()) == result
    default = factory(*scope)
    assert (default.pad_id, default.max_length) == (0, 512)
    assert default is not factory(*scope)


@pytest.mark.parametrize("profile", ["tiny", "small", "medium"])
@pytest.mark.parametrize(
    ("kwargs", "field"),
    [({"vocab_size": 2, "num_classes": 1}, "vocab_size"),
     ({"vocab_size": 3, "num_classes": 0}, "num_classes"),
     ({"vocab_size": 3, "num_classes": 1, "pad_id": 3}, "pad_id"),
     ({"vocab_size": 3, "num_classes": 1, "max_length": False}, "max_length")],
)
def test_profiles_validate_arguments(profile: str, kwargs: dict, field: str) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        getattr(TransformerConfig, profile)(**kwargs)


def test_immutable_equal_hashable_and_canonical(config: TransformerConfig) -> None:
    with pytest.raises(FrozenInstanceError):
        config.d_model = 12  # type: ignore[misc]
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        config.head_dim = 9  # type: ignore[misc]
    first = replace(config, dropout=0, layer_norm_eps=1)
    second = replace(config, dropout=-0.0, layer_norm_eps=1.0)
    assert first == second
    assert hash(first) == hash(second)
    assert first.to_json() == second.to_json()
    assert first != config


def test_configuration_does_not_change_random_state() -> None:
    state = random.getstate()
    TransformerConfig.small(679, 20)
    assert random.getstate() == state


def test_json_schema_order_and_round_trip(config: TransformerConfig, tmp_path) -> None:
    text = config.to_json()
    payload = json.loads(text)
    assert list(payload) == [
        "schema_version", "vocab_size", "num_classes", "pad_id", "max_length",
        "d_model", "num_heads", "num_layers", "ff_dim", "dropout", "layer_norm_eps",
    ]
    assert payload["schema_version"] == 1
    assert "head_dim" not in payload
    assert text == config.to_json()
    assert TransformerConfig.from_json(text) == config
    path = tmp_path / "config.json"
    config.save(path)
    assert path.read_bytes() == text.encode("utf-8")
    assert path.read_bytes().endswith(b"\n")
    assert b"\r" not in path.read_bytes()
    assert TransformerConfig.load(path) == config


@pytest.mark.parametrize("text", ["{", "[]", "null", '"text"', "1", "{}"])
def test_invalid_json_roots(text: str) -> None:
    with pytest.raises(ValueError):
        TransformerConfig.from_json(text)


@pytest.mark.parametrize("version", [True, False, 1.0, 2, "1", None])
def test_invalid_schema_versions(config: TransformerConfig, version: object) -> None:
    payload = json.loads(config.to_json())
    payload["schema_version"] = version
    with pytest.raises(ValueError, match="schema_version"):
        TransformerConfig.from_json(json.dumps(payload))


@pytest.mark.parametrize("field", [
    "schema_version", "vocab_size", "num_classes", "pad_id", "max_length",
    "d_model", "num_heads", "num_layers", "ff_dim", "dropout", "layer_norm_eps",
])
def test_missing_json_fields(config: TransformerConfig, field: str) -> None:
    payload = json.loads(config.to_json())
    del payload[field]
    with pytest.raises(ValueError, match="schema_version|fields"):
        TransformerConfig.from_json(json.dumps(payload))


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("extra", 1, ValueError), ("vocab_size", True, TypeError),
     ("num_classes", "3", TypeError), ("dropout", "0.1", TypeError),
     ("layer_norm_eps", False, TypeError), ("num_heads", 2, ValueError),
     ("dropout", float("nan"), ValueError), ("dropout", float("inf"), ValueError),
     ("layer_norm_eps", -float("inf"), ValueError)],
)
def test_invalid_json_fields(
    config: TransformerConfig, field: str, value: object, error: type[Exception]
) -> None:
    payload = json.loads(config.to_json())
    payload[field] = value
    with pytest.raises(error):
        TransformerConfig.from_json(json.dumps(payload))


def test_duplicate_json_keys_and_overflow_are_rejected(config: TransformerConfig) -> None:
    duplicate = config.to_json().replace('"schema_version": 1,', '"schema_version": 1, "schema_version": 1,')
    with pytest.raises(ValueError, match="Duplicate"):
        TransformerConfig.from_json(duplicate)
    overflow = config.to_json().replace('"dropout": 0.1', '"dropout": 1e999')
    with pytest.raises(ValueError, match="dropout"):
        TransformerConfig.from_json(overflow)


def test_invalid_json_input_type_and_encoding(tmp_path) -> None:
    with pytest.raises(TypeError, match="text"):
        TransformerConfig.from_json(None)  # type: ignore[arg-type]
    path = tmp_path / "invalid.json"
    path.write_bytes(b"\xff")
    with pytest.raises(UnicodeError):
        TransformerConfig.load(path)
