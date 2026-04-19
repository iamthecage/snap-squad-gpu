"""Wrapper for rocblas-bench — run benchmarks, parse CSV output."""

from __future__ import annotations

import csv
import io
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RocBLASResult:
    """Parsed result from a rocblas-bench run."""

    command: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    exit_code: int = 0
    stderr: str = ""

    @property
    def success(self) -> bool:
        return self.exit_code == 0

    def best_time_us(self) -> float | None:
        """Return the best (minimum) rocblas-Gflops-us if available."""
        times = []
        for row in self.rows:
            for key in ("rocblas-Gflops", "rocblas-us", "us_gpu"):
                val = row.get(key)
                if val is not None:
                    try:
                        times.append(float(val))
                    except (ValueError, TypeError):
                        pass
        return min(times) if times else None


def find_rocblas_bench() -> Path | None:
    """Locate rocblas-bench in standard ROCm paths."""
    candidates = [
        Path("/opt/rocm/bin/rocblas-bench"),
        Path("/usr/bin/rocblas-bench"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def run_rocblas_bench(
    args: list[str],
    *,
    solution_index: int | None = None,
    timeout: int = 120,
) -> RocBLASResult:
    """Run rocblas-bench with given arguments and parse the output.

    Args:
        args: Arguments to pass to rocblas-bench (e.g. ['-f', 'gemm_ex', '-m', '4096'])
        solution_index: If set, adds --solution_index flag
        timeout: Subprocess timeout in seconds
    """
    bench = find_rocblas_bench()
    if bench is None:
        return RocBLASResult(exit_code=1, stderr="rocblas-bench not found")

    cmd = [str(bench)] + list(args)
    if solution_index is not None:
        cmd.extend(["--solution_index", str(solution_index)])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return RocBLASResult(command=cmd, exit_code=124, stderr=f"Timed out after {timeout}s")

    rows = _parse_csv_output(result.stdout)

    return RocBLASResult(
        command=cmd,
        rows=rows,
        exit_code=result.returncode,
        stderr=result.stderr if result.returncode != 0 else "",
    )


def _parse_csv_output(stdout: str) -> list[dict[str, Any]]:
    """Parse rocblas-bench CSV output into list of dicts."""
    # rocblas-bench prints CSV with a header line, sometimes preceded by info lines
    lines = stdout.strip().splitlines()

    # Find the header line (contains commas and known column names)
    header_idx = None
    for i, line in enumerate(lines):
        if "," in line and any(col in line for col in ("rocblas-Gflops", "us_gpu", "transA")):
            header_idx = i
            break

    if header_idx is None:
        return []

    csv_text = "\n".join(lines[header_idx:])
    reader = csv.DictReader(io.StringIO(csv_text))
    rows = []
    for row in reader:
        cleaned = {}
        for k, v in row.items():
            k = k.strip()
            if v is not None:
                v = v.strip()
                try:
                    cleaned[k] = float(v) if "." in v else int(v)
                except (ValueError, TypeError):
                    cleaned[k] = v
            else:
                cleaned[k] = None
        rows.append(cleaned)

    return rows
