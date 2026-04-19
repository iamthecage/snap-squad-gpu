"""rocBLAS / Tensile backend — solution discovery and benchmarking."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from autokit.config import ROCBLAS_LIBRARY, detect_tools
from autokit.library.base import LibraryBackend


class RocBLASBackend(LibraryBackend):
    """Backend for rocBLAS (Tensile) solution benchmarking.

    Discovers installed solutions from /opt/rocm/lib/rocblas/library/
    and benchmarks them via rocblas-bench.
    """

    def __init__(self, library_path: Path | None = None):
        self.library_path = library_path or ROCBLAS_LIBRARY
        tools = detect_tools()
        self.bench_path = tools.rocblas_bench

    @property
    def name(self) -> str:
        return "rocblas"

    def find_solutions(self, problem: str) -> dict[str, Any]:
        """Find solutions matching a problem via rocblas-bench --solution_index."""
        if not self.bench_path:
            return {"library": self.name, "status": "error", "error": "rocblas-bench not found"}

        # Parse problem into arguments
        args = _parse_rocblas_problem(problem)
        if not args:
            return {"library": self.name, "status": "error", "error": f"Cannot parse: {problem}"}

        # Use rocblas-bench with --list_solutions to enumerate
        cmd = [str(self.bench_path)] + args + ["--list_solutions"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        solutions = []
        for line in result.stdout.splitlines():
            line = line.strip()
            # Typical output: "Solution index N: <name>"
            m = re.match(r"Solution\s+(?:index\s+)?(\d+)\s*:?\s*(.*)", line)
            if m:
                solutions.append(
                    {
                        "id": int(m.group(1)),
                        "name": m.group(2).strip() or f"solution_{m.group(1)}",
                        "status": "available",
                    }
                )

        return {
            "library": self.name,
            "problem": problem,
            "status": "ok",
            "solutions": solutions,
        }

    def benchmark_solution(self, problem: str, solution_id: str | int, **kwargs) -> dict[str, Any]:
        """Benchmark a specific Tensile solution for a problem."""
        if not self.bench_path:
            return {"status": "error", "error": "rocblas-bench not found"}

        args = _parse_rocblas_problem(problem)
        if not args:
            return {"status": "error", "error": f"Cannot parse: {problem}"}

        iters = kwargs.get("iters", 100)
        cmd = [
            str(self.bench_path),
            *args,
            "--solution_index",
            str(solution_id),
            "--iters",
            str(iters),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return _parse_bench_output(result, solution_id)

    def benchmark_all(self, problem: str, **kwargs) -> dict[str, Any]:
        """Benchmark multiple solutions for a problem and rank them.

        For gemm problems, uses gemm_ex with --solution_index to sweep solutions.
        """
        if not self.bench_path:
            return {"library": self.name, "status": "error", "error": "rocblas-bench not found"}

        args = _parse_rocblas_problem(problem)
        if not args:
            return {"library": self.name, "status": "error", "error": f"Cannot parse: {problem}"}

        # If using gemm, upgrade to gemm_ex for solution_index support
        for i, a in enumerate(args):
            if a == "gemm" and (i == 0 or args[i - 1] == "-f"):
                args[i] = "gemm_ex"

        iters = kwargs.get("iters", 20)
        max_solutions = kwargs.get("max_solutions", 10)

        all_results = []
        for sol_idx in range(max_solutions):
            cmd = [
                str(self.bench_path),
                *args,
                "--algo",
                "0",
                "--solution_index",
                str(sol_idx),
                "--iters",
                str(iters),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            parsed = _parse_bench_csv(result.stdout)
            if parsed:
                parsed[0]["solution_index"] = sol_idx
                parsed[0]["name"] = f"solution_{sol_idx}"
                all_results.append(parsed[0])

        # Sort by time
        all_results.sort(key=lambda s: s.get("time_us", float("inf")))

        return {
            "library": self.name,
            "problem": problem,
            "status": "ok",
            "solutions": all_results,
        }

    def get_summary(self) -> dict[str, Any]:
        """Summary of installed rocBLAS library."""
        if not self.library_path.is_dir():
            return {
                "library": self.name,
                "status": "error",
                "error": f"Library path not found: {self.library_path}",
            }

        dat_files = list(self.library_path.glob("*.dat"))
        co_files = list(self.library_path.glob("*.co"))
        hsaco_files = list(self.library_path.glob("*.hsaco"))

        # Detect architectures from filenames
        archs = set()
        for f in co_files + hsaco_files:
            for arch in re.findall(r"gfx\w+", f.name):
                archs.add(arch)

        return {
            "library": self.name,
            "path": str(self.library_path),
            "status": "ok",
            "dat_files": len(dat_files),
            "code_objects": len(co_files) + len(hsaco_files),
            "architectures": sorted(archs),
            "solutions": [],  # populated by find_solutions
        }

    def get_coverage(self) -> dict[str, Any]:
        """Coverage report — how many solutions per architecture."""
        summary = self.get_summary()
        if summary.get("status") != "ok":
            return summary

        arch_counts: dict[str, int] = {}
        for f in self.library_path.glob("*.co"):
            for arch in re.findall(r"gfx\w+", f.name):
                arch_counts[arch] = arch_counts.get(arch, 0) + 1

        summary["arch_coverage"] = arch_counts
        return summary


def _parse_rocblas_problem(problem: str) -> list[str] | None:
    """Parse a rocblas problem string into CLI arguments.

    Accepts either:
    - Full rocblas-bench args: "-f gemm -m 4096 -n 4096 -k 4096 --a_type f16"
    - Shorthand: "gemm -m 4096 -n 4096 -k 4096 --a_type f16"
    """
    parts = problem.strip().split()
    if not parts:
        return None

    # If first token is a function name without -, prepend -f
    if parts[0] and not parts[0].startswith("-"):
        parts = ["-f"] + parts

    return parts


def _parse_bench_output(
    result: subprocess.CompletedProcess, solution_id: str | int
) -> dict[str, Any]:
    """Parse rocblas-bench output for a single solution."""
    if result.returncode != 0:
        return {
            "status": "error",
            "error": result.stderr.strip()[:500],
            "solution_id": solution_id,
        }

    # Parse CSV header + data row from rocblas-bench output
    parsed = _parse_bench_csv(result.stdout)
    if parsed:
        parsed[0]["solution_id"] = solution_id
        return {"status": "ok", **parsed[0]}

    return {
        "status": "ok",
        "solution_id": solution_id,
        "raw_output": result.stdout.strip()[:500],
    }


def _parse_bench_csv(output: str) -> list[dict[str, Any]]:
    """Parse rocblas-bench CSV output into structured records."""
    lines = output.strip().splitlines()

    # Find the CSV header line (contains "transA" or "rocblas-Gflops")
    header_idx = None
    for i, line in enumerate(lines):
        if "rocblas-Gflops" in line or "us," in line:
            header_idx = i
            break

    if header_idx is None:
        return []

    headers = [h.strip() for h in lines[header_idx].split(",")]
    results = []

    for line in lines[header_idx + 1 :]:
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(headers):
            continue

        record: dict[str, Any] = {}
        for h, v in zip(headers, values):
            try:
                record[h] = float(v)
            except ValueError:
                record[h] = v

        # Normalize to common format
        time_us = record.get("rocblas-us") or record.get("us")
        gflops = record.get("rocblas-Gflops") or record.get("Gflops")

        result = {
            "name": "solution",
            "status": "benchmarked",
        }
        if time_us is not None:
            result["time_us"] = float(time_us)
        if gflops is not None:
            result["tflops"] = float(gflops) / 1000.0

        result["raw"] = record
        results.append(result)

    return results
