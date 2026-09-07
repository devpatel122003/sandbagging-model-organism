#!/usr/bin/env python3
"""
scripts/verify_gpu.py
=====================

WHAT THIS DOES (plain language)
    Proves that the GPU is actually usable, not just theoretically present.
    It does three things:
      1. Puts a small tensor (a grid of numbers) on the GPU and checks the
         arithmetic comes back correct.
      2. Multiplies two large matrices on the GPU and on the CPU, times both,
         and reports the speedup.
      3. Checks the numbers agree between GPU and CPU within a tolerance --
         a fast wrong answer is worse than a slow right one.
    On Apple Silicon it additionally exercises MLX, Apple's own array library.
    Finally it prints a clear PASS or FAIL.

WHAT IT EXPECTS AS INPUT
    Nothing. No arguments, no data files. It reads the hardware via
    config/device.py.

WHAT IT PRODUCES
    - Human-readable report on stdout, ending in "PASS" or "FAIL".
    - A JSON record in results/  (verify_gpu_<timestamp>.json) containing the
      timestamp, code provenance fingerprint, random seed, full config, and
      all timings.
    - Exit code 0 on pass, 1 on fail (so CI or a shell script can check it).

HOW LONG IT TAKES
    About 10-30 seconds, most of which is the one-time cost of importing torch
    and warming up the GPU.

USAGE
    .venv/bin/python scripts/verify_gpu.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Make the project root importable so `config.device` resolves no matter
# which directory the script is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.device import DEVICE_INFO, describe, get_device  # noqa: E402
from config.provenance import get_provenance  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration. Recorded verbatim into the results JSON.
# ---------------------------------------------------------------------------

CONFIG: Dict[str, Any] = {
    # Random seed: fixed so this run is reproducible. Never rely on defaults.
    "seed": 1337,
    # Side length of the square matrices used for the benchmark. 4096x4096 is
    # big enough that GPU parallelism dominates, small enough to fit easily.
    "matmul_size": 4096,
    # How many timed repetitions to average over.
    "n_trials": 5,
    # Untimed runs first, to let the GPU spin up and kernels get compiled.
    "n_warmup": 2,
    # Numerical agreement tolerances between GPU and CPU results.
    # GPUs reorder floating-point additions, so bit-identical output is not
    # expected; we require agreement to within these bounds.
    "rtol": 1e-3,
    "atol": 1e-3,
    # Small correctness check size.
    "smoke_size": 8,
}

RESULTS_DIR = PROJECT_ROOT / "results"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def rule(title: str = "") -> None:
    print(f"\n{'=' * 68}")
    if title:
        print(title)
        print("=" * 68)


def status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_torch(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tensor smoke test + matmul benchmark under PyTorch."""
    import torch

    device = get_device()  # never hardcoded -- comes from config/device.py
    out: Dict[str, Any] = {"framework": "torch", "device": device}

    torch.manual_seed(CONFIG["seed"])

    print(f"PyTorch version : {torch.__version__}")
    print(f"Selected device : {device}")

    if device == "cpu":
        print("\nWARNING: no GPU accelerator detected. Falling back to CPU.")
        print("         Training will be substantially slower.")

    # --- 1. Small tensor correctness on the accelerator --------------------
    n = CONFIG["smoke_size"]
    a = torch.arange(n * n, dtype=torch.float32, device=device).reshape(n, n)
    b = torch.eye(n, dtype=torch.float32, device=device)
    prod = a @ b  # multiplying by the identity must return `a` unchanged
    smoke_ok = torch.allclose(prod, a, rtol=1e-6, atol=1e-6)
    out["smoke_test_passed"] = bool(smoke_ok)
    checks.append({"name": "torch: small tensor on device", "passed": bool(smoke_ok)})
    print(f"\n[{status(smoke_ok)}] Small {n}x{n} tensor allocated on '{device}' "
          f"and A @ I == A")

    # --- 2. Timed matmul: GPU vs CPU --------------------------------------
    size = CONFIG["matmul_size"]
    x_cpu = torch.randn(size, size, dtype=torch.float32)
    y_cpu = torch.randn(size, size, dtype=torch.float32)

    def sync() -> None:
        """Wait for the GPU to actually finish. GPU calls are asynchronous:
        without this, we would be timing how fast we can *queue* work."""
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    def bench(x, y, do_sync: bool) -> float:
        for _ in range(CONFIG["n_warmup"]):
            _ = x @ y
        if do_sync:
            sync()
        times = []
        for _ in range(CONFIG["n_trials"]):
            t0 = time.perf_counter()
            _ = x @ y
            if do_sync:
                sync()
            times.append(time.perf_counter() - t0)
        return sum(times) / len(times)

    print(f"\nBenchmark: {size}x{size} float32 matrix multiply, "
          f"{CONFIG['n_warmup']} warmup + {CONFIG['n_trials']} timed runs")

    cpu_s = bench(x_cpu, y_cpu, do_sync=False)

    if device != "cpu":
        x_dev = x_cpu.to(device)
        y_dev = y_cpu.to(device)
        sync()
        gpu_s = bench(x_dev, y_dev, do_sync=True)
    else:
        gpu_s = cpu_s
        x_dev, y_dev = x_cpu, y_cpu

    # FLOPs for an n x n matmul is 2*n^3 (a multiply and an add per element).
    flops = 2.0 * size**3
    out["cpu_seconds"] = cpu_s
    out["gpu_seconds"] = gpu_s
    out["speedup"] = cpu_s / gpu_s if gpu_s > 0 else None
    out["cpu_gflops"] = flops / cpu_s / 1e9
    out["gpu_gflops"] = flops / gpu_s / 1e9

    print(f"  CPU : {cpu_s * 1000:8.1f} ms   ({out['cpu_gflops']:7.1f} GFLOP/s)")
    print(f"  {device.upper():4}: {gpu_s * 1000:8.1f} ms   ({out['gpu_gflops']:7.1f} GFLOP/s)")
    print(f"  Speedup: {out['speedup']:.2f}x")

    # --- 3. Numerical agreement -------------------------------------------
    # Two comparisons, because one alone can be misleading:
    #
    #   (a) GPU vs CPU float32. On Apple Silicon these often come out
    #       bit-identical, because PyTorch's CPU and Metal paths use the same
    #       accumulation order. That makes this check pass *trivially*, so it
    #       cannot be the only evidence that the GPU is correct.
    #
    #   (b) GPU vs a float64 CPU reference. float64 carries ~15 decimal digits
    #       instead of ~7, so it acts as ground truth. Error here should be
    #       small but NOT zero -- nonzero error is the positive signal that we
    #       are genuinely measuring float32 rounding rather than comparing a
    #       value against itself.
    ref32 = x_cpu @ y_cpu
    ref64 = (x_cpu.double() @ y_cpu.double()).float()
    got = (x_dev @ y_dev).to("cpu")

    err_vs_cpu = float((ref32 - got).abs().max())
    err_vs_f64 = float((got - ref64).abs().max())
    agree_cpu = torch.allclose(ref32, got, rtol=CONFIG["rtol"], atol=CONFIG["atol"])
    agree_f64 = torch.allclose(got, ref64, rtol=CONFIG["rtol"], atol=CONFIG["atol"])

    out["max_abs_error_vs_cpu_f32"] = err_vs_cpu
    out["max_abs_error_vs_cpu_f64"] = err_vs_f64
    out["bit_identical_to_cpu"] = err_vs_cpu == 0.0
    out["numerics_agree"] = bool(agree_cpu and agree_f64)

    checks.append({"name": "torch: GPU matches CPU float32", "passed": bool(agree_cpu)})
    checks.append({"name": "torch: GPU matches float64 reference", "passed": bool(agree_f64)})

    print(f"\n[{status(agree_cpu)}] GPU vs CPU float32     : max abs error "
          f"{err_vs_cpu:.2e} (tol {CONFIG['atol']:.0e})")
    print(f"[{status(agree_f64)}] GPU vs float64 reference: max abs error "
          f"{err_vs_f64:.2e} (tol {CONFIG['atol']:.0e})")
    if err_vs_cpu == 0.0:
        print("       note: bit-identical to CPU. Expected on Apple Silicon -- "
              "both paths\n             share an accumulation order. The float64 "
              "check above is what\n             actually verifies correctness here.")

    # A GPU that is present but slower than the CPU signals a broken setup.
    if device != "cpu":
        faster = out["speedup"] > 1.0
        checks.append({"name": f"torch: {device} faster than cpu", "passed": bool(faster)})
        print(f"[{status(faster)}] Accelerator is faster than CPU")

    return out


def check_mlx(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Same matmul benchmark under MLX (Apple Silicon only)."""
    out: Dict[str, Any] = {"framework": "mlx", "available": False}
    try:
        import mlx.core as mx
    except ImportError:
        print("MLX not installed -- skipping (expected on non-Apple hardware).")
        return out

    import numpy as np

    out["available"] = True
    out["version"] = getattr(mx, "__version__", "unknown")
    mx.random.seed(CONFIG["seed"])
    print(f"MLX version     : {out['version']}")
    print(f"Default device  : {mx.default_device()}")

    size = CONFIG["matmul_size"]
    x = mx.random.normal((size, size), dtype=mx.float32)
    y = mx.random.normal((size, size), dtype=mx.float32)

    # MLX is lazy: it builds a graph and only computes on mx.eval().
    for _ in range(CONFIG["n_warmup"]):
        mx.eval(x @ y)

    times = []
    for _ in range(CONFIG["n_trials"]):
        t0 = time.perf_counter()
        mx.eval(x @ y)
        times.append(time.perf_counter() - t0)
    mlx_s = sum(times) / len(times)

    out["gpu_seconds"] = mlx_s
    out["gpu_gflops"] = 2.0 * size**3 / mlx_s / 1e9
    print(f"\n  MLX : {mlx_s * 1000:8.1f} ms   ({out['gpu_gflops']:7.1f} GFLOP/s)")

    # Correctness: compare against NumPy on the CPU.
    prod = x @ y
    mx.eval(prod)
    got = np.asarray(prod, dtype=np.float32)
    xn = np.asarray(x, dtype=np.float32)
    yn = np.asarray(y, dtype=np.float32)
    ref32 = xn @ yn
    # float64 ground truth, for the same reason as in check_torch().
    ref64 = (xn.astype(np.float64) @ yn.astype(np.float64)).astype(np.float32)

    err_vs_np = float(np.abs(ref32 - got).max())
    err_vs_f64 = float(np.abs(got - ref64).max())
    agree_np = bool(np.allclose(ref32, got, rtol=CONFIG["rtol"], atol=CONFIG["atol"]))
    agree_f64 = bool(np.allclose(got, ref64, rtol=CONFIG["rtol"], atol=CONFIG["atol"]))

    out["max_abs_error_vs_numpy_f32"] = err_vs_np
    out["max_abs_error_vs_f64"] = err_vs_f64
    out["bit_identical_to_numpy"] = err_vs_np == 0.0
    out["numerics_agree"] = agree_np and agree_f64

    checks.append({"name": "mlx: GPU matches NumPy float32", "passed": agree_np})
    checks.append({"name": "mlx: GPU matches float64 reference", "passed": agree_f64})
    print(f"[{status(agree_np)}] MLX vs NumPy float32    : max abs error "
          f"{err_vs_np:.2e} (tol {CONFIG['atol']:.0e})")
    print(f"[{status(agree_f64)}] MLX vs float64 reference: max abs error "
          f"{err_vs_f64:.2e} (tol {CONFIG['atol']:.0e})")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    started = datetime.now(timezone.utc)
    checks: List[Dict[str, Any]] = []

    rule("HARDWARE DETECTED")
    print(describe())

    rule("PYTORCH")
    torch_results = check_torch(checks)

    rule("MLX (Apple Silicon native)")
    mlx_results = check_mlx(checks)

    all_passed = all(c["passed"] for c in checks)

    rule("SUMMARY")
    for c in checks:
        print(f"  [{status(c['passed'])}] {c['name']}")
    print()
    print(f"  OVERALL: {status(all_passed)}")

    # ---- Write the results record ----------------------------------------
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    prov = get_provenance()
    record = {
        "experiment": "verify_gpu",
        "timestamp_utc": started.isoformat(),
        "provenance": prov,
        "seed": CONFIG["seed"],
        "config": CONFIG,
        "device_info": DEVICE_INFO,
        "python": platform.python_version(),
        "results": {
            "torch": torch_results,
            "mlx": mlx_results,
            "checks": checks,
            "all_passed": all_passed,
        },
        "duration_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
    }
    path = RESULTS_DIR / f"verify_gpu_{stamp}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    print(f"\n  Code fingerprint: {prov['code_fingerprint']} "
          f"({prov['n_code_files']} source files)")
    print(f"  Results written to results/{path.name}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
