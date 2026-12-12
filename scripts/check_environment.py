"""Capture the research environment and run basic PyTorch smoke tests."""

import argparse
import json
import math
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PACKAGES = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "tqdm": "tqdm",
    "pytest": "pytest",
    "PyYAML": "yaml",
    "psutil": "psutil",
    "ipykernel": "ipykernel",
}
ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def git_revision() -> dict:
    """Record the checked-out revision and whether tracked/untracked files differ."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL, timeout=10,
        )
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def package_status() -> dict:
    """Record installed versions and verify imports independently."""
    result = {}
    for name, module in PACKAGES.items():
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = None
        try:
            import_module(module)
            result[name] = {"version": installed, "import_ok": True}
        except Exception as exc:
            result[name] = {
                "version": installed, "import_ok": False,
                "error_type": type(exc).__name__,
            }
    return result


def hardware_info() -> dict:
    """Collect relevant resources without recording usernames or machine IDs."""
    import psutil
    import torch

    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT)
    cuda_available = torch.cuda.is_available()
    gpus = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpus.append({
                "index": index,
                "name": properties.name,
                "total_vram_bytes": properties.total_memory,
            })
    return {
        "processor_reported": platform.processor() or None,
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "logical_cpu_cores": psutil.cpu_count(logical=True),
        "torch_cpu_threads": torch.get_num_threads(),
        "ram_total_bytes": memory.total,
        "ram_available_bytes": memory.available,
        "disk_total_gib": round(disk.total / GIB, 2),
        "disk_free_gib": round(disk.free / GIB, 2),
        "cuda_available": cuda_available,
        "torch_cuda_build": torch.version.cuda,
        "gpus": gpus,
    }


def require(condition: bool, message: str) -> None:
    """Raise an explicit error when a diagnostic invariant is violated."""
    if not condition:
        raise RuntimeError(message)


def smoke_tests(device_name: str) -> dict:
    """Check matrix operations, NumPy conversion and a small training loop."""
    import numpy as np
    import torch
    from torch import nn

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    device = torch.device(selected)
    torch.manual_seed(42)

    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    product = matrix @ matrix
    expected = torch.tensor([[7.0, 10.0], [15.0, 22.0]], device=device)
    require(torch.equal(product, expected), "Incorrect matrix multiplication result.")

    array = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    converted = torch.from_numpy(array).to(device).cpu().numpy()
    require(np.array_equal(array, converted), "NumPy round trip failed.")

    # Synthetic diagnostic only; not a language identification experiment.
    x = torch.randn(256, 10, device=device)
    y = (x.sum(dim=1) > 0).long()
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    initial_parameters = [p.detach().clone() for p in model.parameters()]
    loss_history = []
    for _ in range(20):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        require(math.isfinite(loss.item()), "Non-finite training loss.")
        loss.backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all().item()
                    for p in model.parameters()), "Missing or non-finite gradients.")
        optimizer.step()
        loss_history.append(loss.item())
    require(any(not torch.equal(p.detach(), before)
                for p, before in zip(model.parameters(), initial_parameters)),
            "Model parameters did not change.")
    require(loss_history[-1] < loss_history[0], "Training loss did not decrease.")
    return {
        "status": "passed", "device": str(device), "seed": 42,
        "matrix_multiplication": product.cpu().tolist(),
        "numpy_round_trip": "passed", "finite_gradients": "passed",
        "parameter_update": "passed", "epochs": len(loss_history),
        "initial_loss": loss_history[0], "final_loss": loss_history[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report.")
    args = parser.parse_args()

    report = {
        "purpose": "environment_diagnostic_not_language_identification",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_revision(),
        "software": {
            "python": platform.python_version(),
            "os": platform.system(), "os_release": platform.release(),
            "architecture": platform.machine(),
            "packages": package_status(),
        },
    }
    try:
        report["hardware"] = hardware_info()
        report["smoke_tests"] = smoke_tests(args.device)
    except Exception as exc:
        report["smoke_tests"] = {"status": "failed", "error_type": type(exc).__name__}
        # The exception text is shown locally, not persisted in the public report.
        print(f"Diagnostic error: {exc}")
    imports_ok = all(p["import_ok"] for p in report["software"]["packages"].values())
    success = imports_ok and report["smoke_tests"]["status"] == "passed"
    report["status"] = "passed" if success else "failed"
    rendered = json.dumps(report, indent=2, allow_nan=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(f"ENVIRONMENT CHECK: {'PASSED' if success else 'FAILED'}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
