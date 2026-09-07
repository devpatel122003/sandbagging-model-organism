"""
config/device.py
================

WHAT THIS DOES (plain language)
    This is the single place in the whole project that decides *which piece of
    hardware* the math runs on. Your Mac has a CPU (general-purpose) and a GPU
    (fast at doing thousands of multiplications at once). Some machines instead
    have an NVIDIA GPU. Code that says "cuda" or "cpu" directly is brittle: it
    breaks the moment you move to a different machine. So every script in this
    project asks *this file* instead, and this file works it out at runtime.

WHAT IT EXPECTS AS INPUT
    Nothing. It inspects the running machine.

WHAT IT PRODUCES
    get_device()   -> a device string for PyTorch: "mps", "cuda", or "cpu".
    get_backend()  -> the preferred compute stack: "mlx", "torch", or "cpu".
    DEVICE_INFO    -> a dict of everything we detected, safe to dump into a
                      results JSON file for reproducibility.

HOW LONG IT TAKES
    Well under a second. Detection runs once at import and is cached.

USAGE
    from config.device import get_device, DEVICE_INFO
    x = torch.randn(1024, 1024, device=get_device())
"""

from __future__ import annotations

import platform
import subprocess
from functools import lru_cache
from typing import Any, Dict, Optional

# --------------------------------------------------------------------------
# Low-level probes. Each is wrapped so that a missing library is never fatal:
# the project must still import cleanly on a machine with, say, no torch.
# --------------------------------------------------------------------------


def _sysctl(key: str) -> Optional[str]:
    """Read a macOS kernel parameter (e.g. total RAM). Returns None elsewhere."""
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _torch_info() -> Dict[str, Any]:
    """Ask PyTorch what accelerators it can actually reach."""
    info: Dict[str, Any] = {
        "torch_available": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_device_name": None,
        "cuda_version": None,
        "mps_available": False,
        "mps_built": False,
    }
    try:
        import torch  # noqa: PLC0415  (deliberately lazy: keep import optional)
    except ImportError:
        return info

    info["torch_available"] = True
    info["torch_version"] = torch.__version__

    # CUDA = NVIDIA's GPU compute platform.
    try:
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except (AssertionError, RuntimeError):
        pass

    # MPS = Metal Performance Shaders, Apple's GPU compute backend.
    try:
        info["mps_built"] = bool(torch.backends.mps.is_built())
        info["mps_available"] = bool(torch.backends.mps.is_available())
    except AttributeError:
        pass

    return info


def _mlx_info() -> Dict[str, Any]:
    """MLX is Apple's own array framework, built for unified memory."""
    info: Dict[str, Any] = {"mlx_available": False, "mlx_version": None}
    try:
        import mlx.core as mx  # noqa: PLC0415
    except ImportError:
        return info
    info["mlx_available"] = True
    info["mlx_version"] = getattr(mx, "__version__", "unknown")
    return info


# --------------------------------------------------------------------------
# Assembled detection
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _detect() -> Dict[str, Any]:
    machine = platform.machine()          # "arm64" on Apple Silicon
    system = platform.system()            # "Darwin" on macOS
    is_apple_silicon = system == "Darwin" and machine == "arm64"

    mem_bytes = _sysctl("hw.memsize")
    total_ram_gb = round(int(mem_bytes) / (1024**3), 1) if mem_bytes else None

    info: Dict[str, Any] = {
        "os": system,
        "os_release": platform.release(),
        "mac_version": platform.mac_ver()[0] or None,
        "arch": machine,
        "python_version": platform.python_version(),
        "chip": _sysctl("machdep.cpu.brand_string"),
        "cpu_cores_physical": int(_sysctl("hw.physicalcpu") or 0) or None,
        "cpu_cores_logical": int(_sysctl("hw.logicalcpu") or 0) or None,
        "total_ram_gb": total_ram_gb,
        "is_apple_silicon": is_apple_silicon,
        # On Apple Silicon, CPU and GPU share one memory pool ("unified
        # memory"), so GPU-addressable memory is effectively total RAM.
        "unified_memory": is_apple_silicon,
    }
    info.update(_torch_info())
    info.update(_mlx_info())

    # ---- Decide the device string. Order of preference: CUDA, MPS, CPU. ----
    if info["cuda_available"]:
        info["device"] = "cuda"
        info["accelerator"] = "nvidia-cuda"
    elif info["mps_available"]:
        info["device"] = "mps"
        info["accelerator"] = "apple-metal"
    else:
        info["device"] = "cpu"
        info["accelerator"] = "cpu-only"

    # ---- Decide the preferred training stack. ----
    if info["mlx_available"] and is_apple_silicon:
        info["backend"] = "mlx"
    elif info["torch_available"]:
        info["backend"] = "torch"
    else:
        info["backend"] = "cpu"

    return info


def get_device() -> str:
    """Return the PyTorch device string for this machine: mps / cuda / cpu.

    This is the ONLY sanctioned way to choose a device in this project.
    Do not hardcode "cuda" or "cpu" anywhere else.
    """
    return _detect()["device"]


def get_backend() -> str:
    """Return the preferred compute stack: "mlx", "torch", or "cpu"."""
    return _detect()["backend"]


def get_torch_device():
    """Return an actual ``torch.device`` object (convenience wrapper)."""
    import torch  # noqa: PLC0415

    return torch.device(get_device())


def describe() -> str:
    """Human-readable one-paragraph summary, for logs and script banners."""
    d = _detect()
    ram = f"{d['total_ram_gb']} GB" if d["total_ram_gb"] else "unknown RAM"
    mem_kind = "unified memory" if d["unified_memory"] else "system RAM"
    return (
        f"{d['chip'] or d['arch']} | {d['os']} {d['mac_version'] or d['os_release']} | "
        f"{d['cpu_cores_logical'] or '?'} CPU cores | {ram} {mem_kind} | "
        f"accelerator={d['accelerator']} | torch device='{d['device']}' | "
        f"backend={d['backend']}"
    )


#: Frozen snapshot of the detection results. Dump this into every results JSON
#: so an experiment can always be traced back to the hardware that ran it.
DEVICE_INFO: Dict[str, Any] = dict(_detect())


if __name__ == "__main__":
    import json

    print(describe())
    print()
    print(json.dumps(DEVICE_INFO, indent=2, sort_keys=True))
