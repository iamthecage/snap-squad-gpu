"""hipblaslt-bench solution sweep — find the best solution for a problem size."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from autokit.bench.hipblaslt import run_hipblaslt_bench


def sweep_hipblaslt_solutions(
    args: list[str],
    *,
    timeout: int = 600,
    output_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Sweep all hipblaslt solutions for a problem and return ranked results.

    Args:
        args: Problem arguments (e.g. ['-m', '4096', '-n', '4096', '-k', '4096', '-r', 'f16_r'])
        timeout: Overall timeout
        output_csv: Optional path to write solution CSV
    """
    result = run_hipblaslt_bench(
        args,
        algo_method="all",
        print_kernel_info=True,
        timeout=timeout,
    )

    if not result.success:
        return {
            "status": "error",
            "exit_code": result.exit_code,
            "stderr": result.stderr,
            "command": result.command,
        }

    # Sort by performance (Gflops descending, or time ascending)
    rows = result.rows
    sorted_rows = sorted(
        rows,
        key=lambda r: r.get("hipblaslt-Gflops", 0),
        reverse=True,
    )

    summary = {
        "status": "ok",
        "total_solutions": len(sorted_rows),
        "best": sorted_rows[0] if sorted_rows else None,
        "top_10": sorted_rows[:10],
        "all_solutions": sorted_rows,
    }

    if output_csv and sorted_rows:
        _write_csv(sorted_rows, Path(output_csv))
        summary["csv_path"] = str(output_csv)

    return summary


def _write_csv(rows: list[dict[str, Any]], path: Path):
    """Write solution rows to a CSV file."""
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
