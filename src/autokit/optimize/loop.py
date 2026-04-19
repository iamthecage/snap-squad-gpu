"""Core optimization loop — edit-bench-keep/revert cycle."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BenchResult:
    time_us: float
    correctness: bool = True
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class LoopConfig:
    budget: int = 50
    warmup_runs: int = 3
    bench_runs: int = 10
    min_improvement: float = 0.01  # 1% threshold to keep a variant
    workspace: Path = field(default_factory=lambda: Path("workspace"))


def benchmark_kernel(
    kernel_path: Path,
    sizes: list[int],
    dtype: str = "fp16",
    compile_cmd: list[str] | None = None,
    bench_runs: int = 10,
) -> BenchResult:
    """Benchmark a single kernel file.

    For Triton kernels: runs the .py file directly.
    For HIP kernels: compiles with hipcc, then runs.
    """
    suffix = kernel_path.suffix.lower()

    if suffix in (".py",):
        return _bench_triton(kernel_path, sizes, dtype, bench_runs)
    if suffix in (".hip", ".cpp"):
        return _bench_hip(kernel_path, sizes, dtype, compile_cmd, bench_runs)
    return BenchResult(time_us=0, correctness=False, error=f"Unknown suffix: {suffix}")


def _bench_triton(kernel_path: Path, sizes: list[int], dtype: str, bench_runs: int) -> BenchResult:
    """Benchmark a Triton kernel via direct Python execution."""
    # Generate a bench harness that imports and times the kernel
    size = sizes[0] if sizes else 1024
    harness = f"""
import time
import torch
import sys
sys.path.insert(0, '{kernel_path.parent}')

# Try to import the kernel module
spec_name = '{kernel_path.stem}'
import importlib.util
spec = importlib.util.spec_from_file_location(spec_name, '{kernel_path}')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# Find the main kernel function (heuristic: first callable with 'kernel' in name, or first callable)
kernel_fn = None
for name in dir(mod):
    obj = getattr(mod, name)
    if callable(obj) and not name.startswith('_'):
        if 'kernel' in name.lower() or kernel_fn is None:
            kernel_fn = obj

if kernel_fn is None:
    print("ERROR:no_kernel_found")
    sys.exit(1)

dtype_map = {{'fp16': torch.float16, 'fp32': torch.float32, 'bf16': torch.bfloat16}}
dt = dtype_map.get('{dtype}', torch.float16)
N = {size}

# Create test tensors (GEMM-like: NxN)
a = torch.randn(N, N, dtype=dt, device='cuda')
b = torch.randn(N, N, dtype=dt, device='cuda')

# Warmup
for _ in range(3):
    try:
        kernel_fn(a, b)
    except Exception:
        kernel_fn(a, b, torch.empty(N, N, dtype=dt, device='cuda'))

torch.cuda.synchronize()

# Benchmark
times = []
for _ in range({bench_runs}):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        kernel_fn(a, b)
    except Exception:
        kernel_fn(a, b, torch.empty(N, N, dtype=dt, device='cuda'))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    times.append((t1 - t0) * 1e6)

avg = sum(times) / len(times)
print(f"TIME_US:{{avg:.2f}}")
"""
    result = subprocess.run(
        ["python3", "-c", harness],
        capture_output=True,
        text=True,
        timeout=120,
        env={"PATH": "/opt/rocm/bin:/usr/bin:/bin", "HOME": str(Path.home())},
    )

    if result.returncode != 0:
        return BenchResult(time_us=0, correctness=False, error=result.stderr[:500])

    for line in result.stdout.splitlines():
        if line.startswith("TIME_US:"):
            return BenchResult(time_us=float(line.split(":")[1]))

    return BenchResult(time_us=0, correctness=False, error="No timing output")


def _bench_hip(
    kernel_path: Path,
    sizes: list[int],
    dtype: str,
    compile_cmd: list[str] | None,
    bench_runs: int,
) -> BenchResult:
    """Compile and benchmark a HIP kernel."""
    binary = kernel_path.parent / kernel_path.stem

    # Compile
    if compile_cmd:
        cmd = compile_cmd
    else:
        cmd = [
            "hipcc",
            "-O2",
            "--offload-arch=gfx1201",
            "-o",
            str(binary),
            str(kernel_path),
        ]

    comp = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if comp.returncode != 0:
        return BenchResult(
            time_us=0, correctness=False, error=f"Compile failed: {comp.stderr[:500]}"
        )

    # Run
    size_arg = str(sizes[0]) if sizes else "1024"
    run = subprocess.run(
        [str(binary), size_arg],
        capture_output=True,
        text=True,
        timeout=60,
    )

    if run.returncode != 0:
        return BenchResult(time_us=0, correctness=False, error=f"Run failed: {run.stderr[:500]}")

    # Parse timing from output (look for TIME_US: or time_us: or us:)
    for line in run.stdout.splitlines():
        line_lower = line.lower()
        for prefix in ["time_us:", "time:", "elapsed:", "us:"]:
            if prefix in line_lower:
                try:
                    val = line_lower.split(prefix)[1].strip().split()[0]
                    return BenchResult(time_us=float(val))
                except (ValueError, IndexError):
                    pass

    return BenchResult(time_us=0, error="No timing in output")


def save_variant(
    kernel_path: Path,
    workspace: Path,
    variant_id: str,
) -> Path:
    """Save a kernel variant to the workspace for later comparison."""
    variant_dir = workspace / "variants"
    variant_dir.mkdir(parents=True, exist_ok=True)

    dest = variant_dir / f"{kernel_path.stem}_v{variant_id}{kernel_path.suffix}"
    shutil.copy2(kernel_path, dest)
    return dest
