"""hipBLASLt backend — solution benchmarking via hipblaslt-bench."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from autokit.config import HIPBLASLT_LIBRARY, detect_tools
from autokit.library.base import LibraryBackend


class HipBLASLtBackend(LibraryBackend):
    """Backend for hipBLASLt solution benchmarking."""

    def __init__(self, library_path: Path | None = None):
        self.library_path = library_path or HIPBLASLT_LIBRARY
        tools = detect_tools()
        self.bench_path = tools.hipblaslt_bench

    @property
    def name(self) -> str:
        return "hipblaslt"

    def find_solutions(self, problem: str) -> dict[str, Any]:
        """Find available solutions for a problem."""
        if not self.bench_path:
            return {"library": self.name, "status": "error", "error": "hipblaslt-bench not found"}

        args = _parse_hipblaslt_problem(problem)
        if not args:
            return {"library": self.name, "status": "error", "error": f"Cannot parse: {problem}"}

        # hipblaslt-bench --list_solutions
        cmd = [str(self.bench_path)] + args + ["--list_solutions"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        solutions = []
        for line in result.stdout.splitlines():
            line = line.strip()
            m = re.match(r"(\d+)\s*:?\s*(.*)", line)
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
        """Benchmark a specific hipBLASLt solution."""
        if not self.bench_path:
            return {"status": "error", "error": "hipblaslt-bench not found"}

        args = _parse_hipblaslt_problem(problem)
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

        if result.returncode != 0:
            return {
                "status": "error",
                "error": result.stderr.strip()[:500],
                "solution_id": solution_id,
            }

        parsed = _parse_bench_csv(result.stdout)
        if parsed:
            parsed[0]["solution_id"] = solution_id
            return {"status": "ok", **parsed[0]}

        return {"status": "ok", "solution_id": solution_id, "raw_output": result.stdout[:500]}

    def benchmark_all(self, problem: str, **kwargs) -> dict[str, Any]:
        """Benchmark all solutions for a problem."""
        if not self.bench_path:
            return {"library": self.name, "status": "error", "error": "hipblaslt-bench not found"}

        args = _parse_hipblaslt_problem(problem)
        if not args:
            return {"library": self.name, "status": "error", "error": f"Cannot parse: {problem}"}

        iters = kwargs.get("iters", 100)
        cmd = [str(self.bench_path)] + args + ["--iters", str(iters)]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        parsed = _parse_bench_csv(result.stdout)

        return {
            "library": self.name,
            "problem": problem,
            "status": "ok",
            "solutions": parsed,
        }

    def get_summary(self) -> dict[str, Any]:
        """Summary of installed hipBLASLt library."""
        if not self.library_path or not self.library_path.is_dir():
            return {
                "library": self.name,
                "status": "error",
                "error": f"Library path not found: {self.library_path}",
            }

        config_files = list(self.library_path.iterdir())
        return {
            "library": self.name,
            "path": str(self.library_path),
            "status": "ok",
            "config_files": len(config_files),
            "solutions": [],
        }

    def get_coverage(self) -> dict[str, Any]:
        return self.get_summary()


def _parse_hipblaslt_problem(problem: str) -> list[str] | None:
    """Parse a hipblaslt problem string into CLI arguments."""
    parts = problem.strip().split()
    if not parts:
        return None
    if parts[0] and not parts[0].startswith("-"):
        parts = ["-f"] + parts
    return parts


def _parse_bench_csv(output: str) -> list[dict[str, Any]]:
    """Parse hipblaslt-bench CSV output."""
    lines = output.strip().splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        if "hipblaslt-Gflops" in line or "us," in line or "Gflops" in line:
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

        time_us = record.get("hipblaslt-us") or record.get("us")
        gflops = record.get("hipblaslt-Gflops") or record.get("Gflops")

        result: dict[str, Any] = {"name": "solution", "status": "benchmarked"}
        if time_us is not None:
            result["time_us"] = float(time_us)
        if gflops is not None:
            result["tflops"] = float(gflops) / 1000.0
        result["raw"] = record
        results.append(result)

    return results
