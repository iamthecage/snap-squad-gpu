"""Library optimization — benchmark and select best configurations."""

from __future__ import annotations

from typing import Any


def optimize_library_config(
    library_name: str,
    problem: str,
    budget: int = 50,
    workspace: str = "workspace",
) -> dict[str, Any]:
    """Benchmark all solutions for a library problem, return the best.

    For rocBLAS/hipBLASLt: runs bench tool across all solution IDs.
    For AITER: reads CSV configs and reports best known timing.
    For CK: directs to kernel-level optimization.
    """
    if library_name == "rocblas":
        from autokit.library.rocblas import RocBLASBackend

        backend = RocBLASBackend()
    elif library_name == "hipblaslt":
        from autokit.library.hipblaslt import HipBLASLtBackend

        backend = HipBLASLtBackend()
    elif library_name == "aiter":
        from autokit.library.aiter import AITERBackend

        backend = AITERBackend()
    elif library_name == "ck":
        from autokit.library.ck import CKBackend

        backend = CKBackend()
    else:
        return {"status": "error", "error": f"Unknown library: {library_name}"}

    # Run the benchmark sweep
    result = backend.best_solution(problem)

    if result.get("status") == "ok" and result.get("best"):
        best = result["best"]
        all_solutions = result.get("all_solutions", [])

        # Compute speedup vs worst solution (shows range of performance)
        worst = max(
            (s for s in all_solutions if s.get("time_us")),
            key=lambda s: s["time_us"],
            default=None,
        )

        return {
            "status": "ok",
            "library": library_name,
            "problem": problem,
            "baseline_us": worst["time_us"] if worst else None,
            "best_us": best.get("time_us"),
            "speedup": worst["time_us"] / best["time_us"] if worst and best.get("time_us") else 1.0,
            "best_solution": best,
            "total_solutions": len(all_solutions),
            "iterations": len(all_solutions),
        }

    return {
        "status": result.get("status", "no_solutions"),
        "library": library_name,
        "problem": problem,
        "error": result.get("error", "No solutions found"),
    }
