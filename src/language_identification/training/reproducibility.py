"""Explicit device selection, random seeding, and portable RNG snapshots."""

from __future__ import annotations

import math
import os
import random
import warnings
from collections.abc import Mapping
from typing import TypedDict

import numpy as np
import torch
from torch import Tensor

from language_identification.training.config import TrainingConfig


class NumpyRandomState(TypedDict):
    """Portable representation of the global NumPy MT19937 state."""

    algorithm: str
    keys: Tensor
    position: int
    has_gauss: int
    cached_gaussian: float


class RandomState(TypedDict):
    """Versioned RNG snapshot; tensors are independent CPU copies."""

    schema_version: int
    device: str
    python: tuple
    numpy: NumpyRandomState
    torch_cpu: Tensor
    torch_cuda: list[Tensor] | None
    generators: dict[str, Tensor]


def _validate_seed(seed: int) -> None:
    if type(seed) is not int:
        raise TypeError("seed must be an integer, not a boolean or other type.")
    if not 0 <= seed <= TrainingConfig.MAX_SEED:
        raise ValueError(f"seed must be in [0, {TrainingConfig.MAX_SEED}].")


def resolve_device(requested: str) -> torch.device:
    """Resolve auto, cpu, or cuda. Explicit CUDA requests never fall back."""
    if type(requested) is not str:
        raise TypeError("requested device must be a string.")
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("requested device must be auto, cpu, or cuda.")
    if requested == "cpu":
        return torch.device("cpu")
    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device("cuda" if available else "cpu")


def _execution_device(device: str | torch.device) -> str:
    """Require a resolved device without consulting CUDA for CPU execution."""
    if isinstance(device, torch.device):
        if device.index is not None:
            raise ValueError("Use the resolved cpu or cuda device without an index.")
        device = device.type
    if type(device) is not str:
        raise TypeError("device must be a resolved string or torch.device.")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be resolved to cpu or cuda.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def seed_everything(
    seed: int, *, device: str | torch.device = "cpu", deterministic: bool = True
) -> None:
    """Set global RNGs and PyTorch determinism flags on an explicit call.

    CPU seeding does not initialize CUDA. CUDA seeding covers all visible
    devices. Deterministic mode enables strict PyTorch algorithms and cuDNN
    determinism. cuDNN benchmarking is disabled in both modes. Some CUDA
    operations also require CUBLAS_WORKSPACE_CONFIG to be set before CUDA
    initialization, for example :4096:8 or :16:8. This function never changes
    environment variables and cannot establish that condition retroactively.
    Identical results across hardware or software versions are not guaranteed.
    Dedicated DataLoader generators must be seeded by their existing factory.
    """
    _validate_seed(seed)
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a boolean.")
    selected = _execution_device(device)
    if selected == "cuda" and deterministic and os.environ.get(
        "CUBLAS_WORKSPACE_CONFIG"
    ) not in (":4096:8", ":16:8"):
        warnings.warn(
            "For deterministic CUDA operations, set CUBLAS_WORKSPACE_CONFIG "
            "to :4096:8 or :16:8 before CUDA initialization. It was not changed.",
            RuntimeWarning,
            stacklevel=2,
        )
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed also queues CUDA seeding, even for CPU-only runs.
    torch.random.default_generator.manual_seed(seed)
    if selected == "cuda":
        torch.cuda.manual_seed_all(seed)


def _named_generators(
    generators: Mapping[str, torch.Generator] | None,
) -> dict[str, torch.Generator]:
    if generators is None:
        return {}
    if not isinstance(generators, Mapping):
        raise TypeError("generators must be a mapping of names to CPU generators.")
    result: dict[str, torch.Generator] = {}
    seen: set[int] = set()
    for name, generator in generators.items():
        if type(name) is not str or not name:
            raise ValueError("Generator names must be nonempty strings.")
        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
            raise TypeError(f"Generator {name!r} must be a CPU torch.Generator.")
        if generator is torch.random.default_generator or id(generator) in seen:
            raise ValueError("Named generators must be distinct from each other and the global RNG.")
        seen.add(id(generator))
        result[name] = generator
    return dict(sorted(result.items()))


def capture_random_state(
    *,
    device: str | torch.device = "cpu",
    generators: Mapping[str, torch.Generator] | None = None,
) -> RandomState:
    """Snapshot global RNGs and named CPU generators without drawing values.

    CUDA states for all visible devices are captured only for a CUDA execution.
    The returned dictionary contains only primitive values and CPU tensors.
    Pass the existing DataLoader generators by name. This snapshot does not
    contain worker RNGs, prefetched batches, or a sampler's in-flight position.
    """
    selected = _execution_device(device)
    named = _named_generators(generators)
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    if algorithm != "MT19937":
        raise ValueError("Only the global NumPy MT19937 state is supported.")
    cuda_states = (
        [state.clone().cpu() for state in torch.cuda.get_rng_state_all()]
        if selected == "cuda" else None
    )
    return {
        "schema_version": 1,
        "device": selected,
        "python": random.getstate(),
        "numpy": {
            "algorithm": algorithm,
            "keys": torch.from_numpy(keys.astype(np.int64, copy=True)),
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached_gaussian),
        },
        "torch_cpu": torch.random.get_rng_state().clone(),
        "torch_cuda": cuda_states,
        "generators": {name: gen.get_state().clone() for name, gen in named.items()},
    }


def _byte_state(value: object, *, name: str) -> Tensor:
    if (
        not isinstance(value, Tensor) or value.dtype != torch.uint8
        or value.device.type != "cpu" or value.ndim != 1 or value.numel() == 0
    ):
        raise ValueError(f"{name} must be a nonempty one-dimensional CPU uint8 tensor.")
    return value.clone().contiguous()


def _validate_python_state(value: object) -> tuple:
    if (
        type(value) is not tuple or len(value) != 3 or type(value[0]) is not int
        or value[0] != 3 or type(value[1]) is not tuple or len(value[1]) != 625
    ):
        raise ValueError("Invalid Python random state structure.")
    words = value[1]
    if any(type(word) is not int or not 0 <= word < 2**32 for word in words[:-1]):
        raise ValueError("Invalid Python random state words.")
    if type(words[-1]) is not int or not 0 <= words[-1] <= 624:
        raise ValueError("Invalid Python random state position.")
    if value[2] is not None and (type(value[2]) is not float or not math.isfinite(value[2])):
        raise ValueError("Invalid Python cached Gaussian value.")
    try:
        random.Random(0).setstate(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid Python random state.") from exc
    return value


def _numpy_state(value: object) -> tuple:
    fields = {"algorithm", "keys", "position", "has_gauss", "cached_gaussian"}
    if (type(value) is not dict or set(value) != fields
            or type(value["algorithm"]) is not str or value["algorithm"] != "MT19937"):
        raise ValueError("Invalid NumPy random state structure or algorithm.")
    keys = value["keys"]
    if (
        not isinstance(keys, Tensor) or keys.dtype != torch.int64 or keys.device.type != "cpu"
        or keys.shape != (624,) or bool(torch.any((keys < 0) | (keys >= 2**32)))
    ):
        raise ValueError("NumPy state keys must be 624 CPU int64 values in the uint32 range.")
    position, has_gauss, cached = value["position"], value["has_gauss"], value["cached_gaussian"]
    if type(position) is not int or not 0 <= position <= 624:
        raise ValueError("Invalid NumPy random state position.")
    if type(has_gauss) is not int or has_gauss not in (0, 1):
        raise ValueError("Invalid NumPy Gaussian cache flag.")
    if type(cached) is not float or not math.isfinite(cached):
        raise ValueError("Invalid NumPy cached Gaussian value.")
    state = ("MT19937", keys.numpy().astype(np.uint32, copy=True), position, has_gauss, cached)
    try:
        np.random.RandomState(0).set_state(state)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid NumPy random state.") from exc
    return state


def _validate_cpu_state(value: object, *, name: str) -> Tensor:
    state = _byte_state(value, name=name)
    try:
        torch.Generator(device="cpu").set_state(state)
    except RuntimeError as exc:
        raise ValueError(f"Invalid {name}.") from exc
    return state


def _apply_random_state(
    state: RandomState, numpy_state: tuple, generators: Mapping[str, torch.Generator]
) -> None:
    random.setstate(state["python"])
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])


def restore_random_state(
    state: RandomState,
    *,
    device: str | torch.device = "cpu",
    generators: Mapping[str, torch.Generator] | None = None,
) -> None:
    """Validate all state before restoring it, with rollback on application failure.

    CPU and CUDA snapshots cannot be interchanged. CUDA restoration requires
    the same visible device count. Hardware, software, device ordering, and
    deterministic settings must also match for equivalent execution. For
    DataLoaders with workers or prefetching, this alone cannot restore a
    partially consumed iterator.
    """
    selected = _execution_device(device)
    named = _named_generators(generators)
    fields = {"schema_version", "device", "python", "numpy", "torch_cpu", "torch_cuda", "generators"}
    if type(state) is not dict or set(state) != fields:
        raise ValueError("Invalid random state fields.")
    if type(state["schema_version"]) is not int or state["schema_version"] != 1:
        raise ValueError("Unsupported random state schema_version.")
    if type(state["device"]) is not str or state["device"] != selected:
        raise ValueError("Random state device does not match the execution device.")
    python_state = _validate_python_state(state["python"])
    numpy_state = _numpy_state(state["numpy"])
    cpu_state = _validate_cpu_state(state["torch_cpu"], name="torch_cpu")
    saved_generators = state["generators"]
    if type(saved_generators) is not dict or set(saved_generators) != set(named):
        raise ValueError("Named generator keys must exactly match the snapshot.")
    generator_states = {
        name: _validate_cpu_state(saved_generators[name], name=f"generator {name!r}")
        for name in named
    }
    cuda_states = state["torch_cuda"]
    if selected == "cpu":
        if cuda_states is not None:
            raise ValueError("CPU snapshots must not contain CUDA states.")
    else:
        if type(cuda_states) is not list or len(cuda_states) != torch.cuda.device_count():
            raise ValueError("CUDA state count must match the visible CUDA device count.")
        cuda_states = [_byte_state(item, name="CUDA RNG state") for item in cuda_states]
        for index, item in enumerate(cuda_states):
            try:
                torch.Generator(device=f"cuda:{index}").set_state(item)
            except RuntimeError as exc:
                raise ValueError(f"Invalid CUDA RNG state for device {index}.") from exc
    validated: RandomState = {
        "schema_version": 1, "device": selected, "python": python_state,
        "numpy": state["numpy"], "torch_cpu": cpu_state, "torch_cuda": cuda_states,
        "generators": generator_states,
    }
    backup = capture_random_state(device=selected, generators=named)
    backup_numpy = _numpy_state(backup["numpy"])
    try:
        _apply_random_state(validated, numpy_state, named)
    except Exception:
        try:
            _apply_random_state(backup, backup_numpy, named)
        except Exception as rollback_error:
            raise RuntimeError("Random state restoration and rollback both failed.") from rollback_error
        raise
