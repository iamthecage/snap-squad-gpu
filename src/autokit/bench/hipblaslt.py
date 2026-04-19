"""Wrapper for hipblaslt-bench — run benchmarks, parse output."""

from __future__ import annotations

import csv
import io
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class HipBLASLtResult:
    """Parsed result from a hipblaslt-bench run."""

    command: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    exit_code: int = 0
    stderr: str = ""

    @property
    def success(self) -> bool:
        return self.exit_code == 0


def find_hipblaslt_bench() -> Path | None:
    """Locate hipblaslt-bench in standard ROCm paths."""
    candidates = [
        Path("/opt/rocm/bin/hipblaslt-bench"),
        Path("/usr/bin/hipblaslt-bench"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def run_hipblaslt_bench(
    args: list[str],
    *,
    algo_method: str | None = None,
    solution_index: int | None = None,
    print_kernel_info: bool = False,
    timeout: int = 300,
) -> HipBLASLtResult:
    """Run hipblaslt-bench with given arguments and parse output.

    Args:
        args: Arguments to pass (e.g. ['-m', '4096', '-n', '4096', '-k', '4096'])
        algo_method: Override --algo_method (e.g. 'all', 'index', 'heuristic')
        solution_index: If set, adds --solution_index flag
        print_kernel_info: If set, adds --print_kernel_info
        timeout: Subprocess timeout in seconds
    """
    bench = find_hipblaslt_bench()
    if bench is None:
        return HipBLASLtResult(exit_code=1, stderr="hipblaslt-bench not found")

    cmd = [str(bench)] + list(args)
    if algo_method:
        cmd.extend(["--algo_method", algo_method])
    if solution_index is not None:
        cmd.extend(["--solution_index", str(solution_index)])
    if print_kernel_info:
        cmd.append("--print_kernel_info")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return HipBLASLtResult(command=cmd, exit_code=124, stderr=f"Timed out after {timeout}s")

    rows = _parse_output(result.stdout)

    return HipBLASLtResult(
        command=cmd,
        rows=rows,
        exit_code=result.returncode,
        stderr=result.stderr if result.returncode != 0 else "",
    )


def _parse_output(stdout: str) -> list[dict[str, Any]]:
    """Parse hipblaslt-bench output into list of dicts."""
    lines = stdout.strip().splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        if "," in line and any(col in line for col in ("hipblaslt-Gflops", "us_gpu", "transA")):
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
