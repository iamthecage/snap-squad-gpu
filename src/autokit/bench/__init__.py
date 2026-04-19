"""Benchmark wrappers — run GPU benchmarks and return structured results.

autokit wraps rocblas-bench, hipblaslt-bench, and hipcc for agents to call.
autokit runs what it's told; agents decide what to benchmark.
"""

from __future__ import annotations

from autokit.bench.hipblaslt import run_hipblaslt_bench
from autokit.bench.hipcc import compile_hip
from autokit.bench.rocblas import run_rocblas_bench

__all__ = ["compile_hip", "run_hipblaslt_bench", "run_rocblas_bench"]
