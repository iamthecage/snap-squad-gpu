"""Kernel optimization — Triton/HIP edit-bench loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autokit.optimize.loop import LoopConfig, benchmark_kernel, save_variant
from autokit.state.tree import OptimizationTree


def optimize_kernel_file(
    kernel_file: str,
    dtype: str = "fp16",
    sizes: list[int] | None = None,
    budget: int = 50,
    workspace: str = "workspace",
) -> dict[str, Any]:
    """Run an optimization loop on a Triton or HIP kernel.

    This function establishes the baseline, then runs iterative
    benchmarking. In agent-driven mode, the agent calls this between
    edits. In standalone mode, it runs the baseline and reports.
    """
    kernel_path = Path(kernel_file).resolve()
    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)

    if sizes is None:
        sizes = [1024, 2048, 4096]

    config = LoopConfig(budget=budget, workspace=ws)
    tree = OptimizationTree(kernel_path.stem, ws)

    # Establish baseline
    baseline = benchmark_kernel(kernel_path, sizes, dtype, bench_runs=config.bench_runs)

    if baseline.error:
        return {
            "status": "error",
            "error": f"Baseline benchmark failed: {baseline.error}",
        }

    tree.add_variant(
        variant_id="baseline",
        time_us=baseline.time_us,
        parent_id=None,
        description="Original kernel",
    )

    # Save baseline copy
    baseline_copy = save_variant(kernel_path, ws, "baseline")

    return {
        "status": "baseline_established",
        "kernel": kernel_path.name,
        "baseline_us": baseline.time_us,
        "best_us": baseline.time_us,
        "speedup": 1.0,
        "iterations": 0,
        "workspace": str(ws),
        "tree": tree.to_dict(),
        "next_step": (
            "Baseline established. To optimize:\n"
            "  1. Edit the kernel file to improve performance\n"
            "  2. Run 'autokit optimize kernel <file>' again to benchmark\n"
            "  Or use the gpu-optimizers squad agents for AI-driven optimization."
        ),
    }


def benchmark_variant(
    kernel_file: str,
    variant_id: str,
    dtype: str = "fp16",
    sizes: list[int] | None = None,
    workspace: str = "workspace",
) -> dict[str, Any]:
    """Benchmark a kernel variant against the baseline."""
    kernel_path = Path(kernel_file).resolve()
    ws = Path(workspace)

    if sizes is None:
        sizes = [1024, 2048, 4096]

    tree = OptimizationTree(kernel_path.stem, ws)
    tree.load()

    baseline_time = tree.baseline_time()
    if baseline_time is None:
        return {"status": "error", "error": "No baseline found. Run optimize first."}

    # Benchmark the current file as a new variant
    result = benchmark_kernel(kernel_path, sizes, dtype)

    if result.error:
        tree.add_variant(
            variant_id=variant_id,
            time_us=0,
            parent_id=tree.best_variant_id(),
            description=f"Failed: {result.error}",
        )
        return {
            "status": "error",
            "error": result.error,
            "baseline_us": baseline_time,
        }

    speedup = baseline_time / result.time_us if result.time_us > 0 else 0
    improvement = (baseline_time - result.time_us) / baseline_time if baseline_time > 0 else 0

    tree.add_variant(
        variant_id=variant_id,
        time_us=result.time_us,
        parent_id=tree.best_variant_id(),
        description=f"Variant {variant_id}: {speedup:.2f}x",
    )

    # Save variant
    save_variant(kernel_path, ws, variant_id)

    # Keep or revert
    is_better = improvement > 0.01  # 1% threshold

    return {
        "status": "improved" if is_better else "no_improvement",
        "kernel": kernel_path.name,
        "variant_id": variant_id,
        "baseline_us": baseline_time,
        "variant_us": result.time_us,
        "best_us": min(result.time_us, tree.best_time()),
        "speedup": speedup,
        "improvement_pct": improvement * 100,
        "keep": is_better,
        "iterations": tree.variant_count(),
        "tree": tree.to_dict(),
    }
