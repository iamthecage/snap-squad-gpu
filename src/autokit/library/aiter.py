"""AITER backend — CSV config tuning and benchmarking."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from autokit.library.base import LibraryBackend


def _find_aiter_configs() -> Path | None:
    """Locate AITER config directory from pip-installed package."""
    try:
        import aiter  # type: ignore[import-untyped]

        pkg = Path(aiter.__file__).parent
        configs = pkg / "configs"
        if configs.is_dir():
            return configs
    except ImportError:
        pass
    return None


class AITERBackend(LibraryBackend):
    """Backend for AITER kernel configuration tuning.

    AITER stores tuned configurations as CSV files in aiter/configs/.
    Each CSV has columns: cu_num,M,N,K,q_dtype_w,kernelId,splitK,us,kernelName,tflops,bw,errRatio
    """

    def __init__(self, configs_path: Path | None = None):
        self.configs_path = configs_path or _find_aiter_configs()

    @property
    def name(self) -> str:
        return "aiter"

    def find_solutions(self, problem: str) -> dict[str, Any]:
        """Find tuned configurations matching a problem size."""
        if not self.configs_path or not self.configs_path.is_dir():
            return {"library": self.name, "status": "error", "error": "AITER configs not found"}

        params = _parse_aiter_problem(problem)
        if not params:
            return {"library": self.name, "status": "error", "error": f"Cannot parse: {problem}"}

        op_name = params.get("op", "")
        m, n, k = params.get("m"), params.get("n"), params.get("k")

        # Find matching CSV files
        matches: list[dict[str, Any]] = []
        for csv_file in self.configs_path.glob("*.csv"):
            if op_name and op_name.lower() not in csv_file.stem.lower():
                continue

            rows = _read_aiter_csv(csv_file)
            for row in rows:
                # Match on (M,N,K) if specified
                row_m = int(row.get("M", 0))
                row_n = int(row.get("N", 0))
                row_k = int(row.get("K", 0))

                if m and row_m != m:
                    continue
                if n and row_n != n:
                    continue
                if k and row_k != k:
                    continue

                matches.append(
                    {
                        "id": row.get("kernelId", "?"),
                        "name": row.get("kernelName", csv_file.stem),
                        "config_file": str(csv_file),
                        "m": row_m,
                        "n": row_n,
                        "k": row_k,
                        "split_k": int(row.get("splitK", 0)),
                        "time_us": float(row["us"]) if row.get("us") else None,
                        "tflops": float(row["tflops"]) if row.get("tflops") else None,
                        "status": "tuned",
                    }
                )

        return {
            "library": self.name,
            "problem": problem,
            "status": "ok",
            "solutions": matches,
        }

    def benchmark_solution(self, problem: str, solution_id: str | int, **kwargs) -> dict[str, Any]:
        """Benchmark a specific AITER kernel config.

        Note: AITER benchmarking requires the Python API — we can't just shell
        out to a bench binary. For now, return the stored timing from CSV.
        Full benchmark support requires importing aiter's bench utilities.
        """
        solutions = self.find_solutions(problem)
        for s in solutions.get("solutions", []):
            if str(s.get("id")) == str(solution_id):
                return {"status": "ok", **s}

        return {"status": "error", "error": f"Solution {solution_id} not found"}

    def benchmark_all(self, problem: str, **kwargs) -> dict[str, Any]:
        """Return all known benchmarks for a problem from CSV data."""
        return self.find_solutions(problem)

    def get_summary(self) -> dict[str, Any]:
        """Summary of AITER configs."""
        if not self.configs_path or not self.configs_path.is_dir():
            return {"library": self.name, "status": "error", "error": "AITER configs not found"}

        csv_files = list(self.configs_path.glob("*.csv"))
        total_entries = 0
        ops: list[str] = []

        for f in csv_files:
            rows = _read_aiter_csv(f)
            total_entries += len(rows)
            ops.append(f.stem)

        return {
            "library": self.name,
            "path": str(self.configs_path),
            "status": "ok",
            "config_files": len(csv_files),
            "total_tuned_entries": total_entries,
            "operations": sorted(ops),
            "solutions": [],
        }

    def get_coverage(self) -> dict[str, Any]:
        """Coverage report — operations and tuned problem sizes."""
        summary = self.get_summary()
        if summary.get("status") != "ok":
            return summary

        coverage: dict[str, dict[str, Any]] = {}
        for f in self.configs_path.glob("*.csv"):
            rows = _read_aiter_csv(f)
            sizes = set()
            for r in rows:
                sizes.add((int(r.get("M", 0)), int(r.get("N", 0)), int(r.get("K", 0))))
            coverage[f.stem] = {
                "tuned_entries": len(rows),
                "unique_sizes": len(sizes),
            }

        summary["coverage"] = coverage
        return summary


def _parse_aiter_problem(problem: str) -> dict[str, Any] | None:
    """Parse an AITER problem string.

    Formats:
    - "--op a8w8_gemm --m 1024 --n 8192 --k 4096"
    - "a8w8_gemm 1024 8192 4096"
    """
    parts = problem.strip().split()
    if not parts:
        return None

    params: dict[str, Any] = {}

    i = 0
    while i < len(parts):
        p = parts[i]
        if p == "--op" and i + 1 < len(parts):
            params["op"] = parts[i + 1]
            i += 2
        elif p == "--m" and i + 1 < len(parts):
            params["m"] = int(parts[i + 1])
            i += 2
        elif p == "--n" and i + 1 < len(parts):
            params["n"] = int(parts[i + 1])
            i += 2
        elif p == "--k" and i + 1 < len(parts):
            params["k"] = int(parts[i + 1])
            i += 2
        elif not p.startswith("-"):
            # Positional args: op M N K
            if "op" not in params:
                params["op"] = p
            elif "m" not in params:
                params["m"] = int(p)
            elif "n" not in params:
                params["n"] = int(p)
            elif "k" not in params:
                params["k"] = int(p)
            i += 1
        else:
            i += 1

    return params or None


def _read_aiter_csv(path: Path) -> list[dict[str, str]]:
    """Read an AITER tuning CSV, handling common formatting issues."""
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            return [row for row in reader if any(row.values())]
    except Exception:
        return []
