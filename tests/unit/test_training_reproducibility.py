"""Tests for explicit device selection and reversible random state."""

from __future__ import annotations

import copy
import io
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from language_identification.data.dataloaders import build_data_loaders
from language_identification.data.dataset import LanguageIdentificationDataset
from language_identification.data.manifests import ExperimentScope
from language_identification.data.pipeline import ExperimentDatasets
from language_identification.data.wili import WiliSample
from language_identification.preprocessing import (
    CharacterLevelTokenizer,
    CharacterVocabulary,
    LanguageLabelEncoder,
)
from language_identification.training import (
    capture_random_state,
    resolve_device,
    restore_random_state,
    seed_everything,
)
from language_identification.training import reproducibility


@pytest.fixture(autouse=True)
def preserve_global_state():
    """Keep global RNGs and determinism flags unchanged for other test suites."""
    device = "cuda" if torch.cuda.is_initialized() else "cpu"
    state = capture_random_state(device=device)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    try:
        yield
    finally:
        restore_random_state(state, device=device)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn


def _assert_same_state(first, second):
    if isinstance(first, torch.Tensor):
        assert isinstance(second, torch.Tensor) and torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            _assert_same_state(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for left, right in zip(first, second, strict=True):
            _assert_same_state(left, right)
    else:
        assert first == second


def _draw(generators):
    return (
        [random.random(), random.gauss(0, 1)],
        np.random.standard_normal(5).tolist(),
        torch.rand(5),
        {name: torch.rand(5, generator=generator) for name, generator in generators.items()},
    )


def _forbid_cuda(*args, **kwargs):
    raise AssertionError("CPU execution must not access CUDA.")


def test_cpu_never_queries_or_initializes_cuda(monkeypatch):
    for name in ("is_available", "get_rng_state_all", "manual_seed_all", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, name, _forbid_cuda)
    assert resolve_device("cpu") == torch.device("cpu")
    seed_everything(42, device="cpu")
    state = capture_random_state(device="cpu")
    assert state["torch_cuda"] is None
    restore_random_state(state, device="cpu")


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("requested", ["auto", "cuda"])
def test_device_resolution_simulated(monkeypatch, available, requested):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    if requested == "cuda" and not available:
        with pytest.raises(RuntimeError, match="CUDA.*not available"):
            resolve_device(requested)
    else:
        assert resolve_device(requested).type == ("cuda" if available else "cpu")


@pytest.mark.parametrize("device", ["mps", "cuda:0", "", "CPU", " gpu"])
def test_invalid_device(device):
    with pytest.raises(ValueError):
        resolve_device(device)


@pytest.mark.parametrize("device", [None, True, 1, torch.device("cpu")])
def test_invalid_requested_device_type(device):
    with pytest.raises(TypeError):
        resolve_device(device)


def test_import_does_not_change_rng_or_initialize_cuda():
    code = """
import sys
sys.path.insert(0, sys.argv[1])
import random
import numpy as np
import torch
py, n, t = random.getstate(), np.random.get_state(), torch.get_rng_state()
flags = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
initialized = torch.cuda.is_initialized()
import language_identification.training.reproducibility
import language_identification.training.experiments
assert random.getstate() == py
after = np.random.get_state()
assert n[0] == after[0] and np.array_equal(n[1], after[1]) and n[2:] == after[2:]
assert torch.equal(t, torch.get_rng_state())
assert flags == (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark)
assert torch.cuda.is_initialized() == initialized
"""
    source = Path(__file__).resolve().parents[2] / "src"
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(source)], check=True, timeout=30)


@pytest.mark.parametrize("seed", [0, 42, 2**32 - 1])
@pytest.mark.parametrize("deterministic", [False, True])
def test_seed_repeats_cpu_sequences_and_sets_flags(seed, deterministic):
    seed_everything(seed, deterministic=deterministic)
    first = _draw({})
    seed_everything(seed, deterministic=deterministic)
    _assert_same_state(first, _draw({}))
    assert torch.are_deterministic_algorithms_enabled() is deterministic
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic is deterministic
    assert torch.backends.cudnn.benchmark is False


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5, True, None, "42"])
def test_invalid_seed_does_not_change_state(seed):
    before = capture_random_state()
    with pytest.raises((TypeError, ValueError)):
        seed_everything(seed)
    _assert_same_state(before, capture_random_state())


def test_invalid_options_do_not_change_state(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    before = capture_random_state()
    for kwargs in ({"deterministic": 1}, {"device": "cuda"}, {"device": "auto"}):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            seed_everything(42, **kwargs)
    _assert_same_state(before, capture_random_state())


def test_cuda_determinism_warning_does_not_change_environment(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.warns(RuntimeWarning, match="CUBLAS_WORKSPACE_CONFIG"):
        seed_everything(42, device="cuda")
    import os

    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_capture_is_non_consuming_and_independent():
    named = {"training": torch.Generator().manual_seed(7)}
    seed_everything(42)
    random.gauss(0, 1)
    np.random.standard_normal()
    initial = capture_random_state(generators=named)
    captured = capture_random_state(generators=named)
    _assert_same_state(initial, captured)
    expected = _draw(named)
    restore_random_state(initial, generators=named)
    _assert_same_state(expected, _draw(named))
    _assert_same_state(initial, captured)
    captured["torch_cpu"].zero_()
    captured["numpy"]["keys"].zero_()
    captured["generators"]["training"].zero_()
    assert not torch.equal(initial["torch_cpu"], captured["torch_cpu"])
    assert not torch.equal(initial["numpy"]["keys"], captured["numpy"]["keys"])
    assert not torch.equal(initial["generators"]["training"], captured["generators"]["training"])


def test_weights_only_round_trip():
    named = {"train": torch.Generator().manual_seed(11)}
    seed_everything(0)
    state = capture_random_state(generators=named)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, map_location="cpu", weights_only=True)
    _assert_same_state(state, loaded)
    expected = _draw(named)
    restore_random_state(loaded, generators=named)
    _assert_same_state(expected, _draw(named))


def test_named_generators_are_independent_of_global_rng():
    named = {"train": torch.Generator().manual_seed(10), "validation": torch.Generator().manual_seed(11)}
    state = capture_random_state(generators=named)
    torch.rand(4, generator=named["train"])
    after = capture_random_state(generators=named)
    _assert_same_state(state["torch_cpu"], after["torch_cpu"])
    _assert_same_state(state["generators"]["validation"], after["generators"]["validation"])
    assert not torch.equal(state["generators"]["train"], after["generators"]["train"])
    torch.rand(4)
    _assert_same_state(after["generators"], capture_random_state(generators=named)["generators"])
    restore_random_state(state, generators=named)
    _assert_same_state(state, capture_random_state(generators=named))


def test_real_dataloader_generators_restore_next_epoch():
    samples = tuple(WiliSample(f"train:{i:06d}", "abc", "eng") for i in range(1, 13))
    vocabulary = CharacterVocabulary.from_texts(s.text for s in samples)
    labels = LanguageLabelEncoder.from_labels(s.label for s in samples)
    tokenizer = CharacterLevelTokenizer(vocabulary)
    dataset = LanguageIdentificationDataset(samples, tokenizer, labels)
    datasets = ExperimentDatasets(ExperimentScope.PILOT, vocabulary, labels, tokenizer,
                                  dataset, dataset, dataset, dataset)
    loaders = build_data_loaders(datasets, batch_size=3, seed=42)
    named = {name: getattr(loaders, name).generator
             for name in ("training", "validation", "official_test", "non_overlapping_test")}
    state = capture_random_state(generators=named)

    def epoch():
        return [sample_id for batch in loaders.training for sample_id in batch["sample_ids"]]

    first = epoch()
    second = epoch()
    restore_random_state(state, generators=named)
    assert epoch() == first
    assert epoch() == second


@pytest.mark.parametrize("generators", [
    {"": torch.Generator()}, {"a": None}, {"a": torch.random.default_generator},
])
def test_invalid_named_generators(generators):
    with pytest.raises((TypeError, ValueError)):
        capture_random_state(generators=generators)


def test_duplicate_named_generators_are_rejected():
    generator = torch.Generator()
    with pytest.raises(ValueError, match="distinct"):
        capture_random_state(generators={"a": generator, "b": generator})


def test_cuda_snapshot_count_is_checked_before_device_state_access(monkeypatch):
    state = capture_random_state()
    state["device"] = "cuda"
    state["torch_cuda"] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", _forbid_cuda)
    with pytest.raises(ValueError, match="CUDA state count"):
        restore_random_state(state, device="cuda")


@pytest.mark.parametrize("mutation", [
    "missing", "version", "device", "python", "numpy_algorithm", "numpy_keys",
    "numpy_position", "numpy_gauss", "cpu_dtype", "cpu_size", "cuda", "generators",
    "generator_state",
])
def test_invalid_snapshot_is_rejected_without_partial_restore(mutation):
    named = {"training": torch.Generator().manual_seed(9)}
    state = copy.deepcopy(capture_random_state(generators=named))
    if mutation == "missing":
        del state["python"]
    elif mutation == "version":
        state["schema_version"] = True
    elif mutation == "device":
        state["device"] = "cuda"
    elif mutation == "python":
        state["python"] = (3, (), None)
    elif mutation == "numpy_algorithm":
        state["numpy"]["algorithm"] = "other"
    elif mutation == "numpy_keys":
        state["numpy"]["keys"][0] = -1
    elif mutation == "numpy_position":
        state["numpy"]["position"] = 625
    elif mutation == "numpy_gauss":
        state["numpy"]["cached_gaussian"] = float("nan")
    elif mutation == "cpu_dtype":
        state["torch_cpu"] = torch.ones(3)
    elif mutation == "cpu_size":
        state["torch_cpu"] = torch.zeros(3, dtype=torch.uint8)
    elif mutation == "cuda":
        state["torch_cuda"] = [torch.zeros(3, dtype=torch.uint8)]
    elif mutation == "generators":
        state["generators"] = {}
    else:
        state["generators"]["training"] = torch.zeros(3, dtype=torch.uint8)
    before = capture_random_state(generators=named)
    with pytest.raises((TypeError, ValueError)):
        restore_random_state(state, generators=named)
    _assert_same_state(before, capture_random_state(generators=named))


def test_unexpected_apply_failure_rolls_back(monkeypatch):
    state = capture_random_state()
    random.random()
    before = capture_random_state()
    apply = reproducibility._apply_random_state
    calls = []

    def fail_once(*args):
        calls.append(True)
        if len(calls) == 1:
            random.random()
            raise RuntimeError("simulated failure")
        return apply(*args)

    monkeypatch.setattr(reproducibility, "_apply_random_state", fail_once)
    with pytest.raises(RuntimeError, match="simulated failure"):
        restore_random_state(state)
    assert len(calls) == 2
    _assert_same_state(before, capture_random_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_cuda_hardware_random_state_round_trip():
    original = capture_random_state(device="cuda")
    try:
        seed_everything(42, device="cuda", deterministic=False)
        state = capture_random_state(device="cuda")
        expected = torch.rand(8, device="cuda")
        restore_random_state(state, device="cuda")
        assert torch.equal(expected, torch.rand(8, device="cuda"))
    finally:
        restore_random_state(original, device="cuda")
