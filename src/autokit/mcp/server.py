"""autokit MCP server — expose optimization tools to AI agents.

This is THE primary interface for snap-squad agents. Every tool returns
structured JSON. Agents decide what to do with the data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("autokit-mcp")


# ── System & Discovery ───────────────────────────────────────────────────


@mcp.tool()
def system_info() -> str:
    """Get GPU system information, available tools, and library paths."""
    from autokit.config import detect_system

    cfg = detect_system()
    return json.dumps(
        {
            "gpu": {
                "name": cfg.gpu.name,
                "arch": cfg.gpu.arch,
                "compute_units": cfg.gpu.compute_units,
                "memory_gb": cfg.gpu.memory_gb,
            },
            "tools": {
                name: str(getattr(cfg.tools, name))
                for name in [
                    "rocblas_bench",
                    "hipblaslt_bench",
                    "hipcc",
                    "metrix",
                    "kerncap",
                    "accordo",
                ]
                if getattr(cfg.tools, name)
            },
            "libraries": {
                name: str(getattr(cfg.libraries, name))
                for name in ["rocblas", "hipblaslt", "ck", "aiter_configs"]
                if getattr(cfg.libraries, name)
            },
        },
        indent=2,
    )


@mcp.tool()
def list_library_kernels(library_name: str, obj_file: str | None = None) -> str:
    """List kernel symbols in a library object file or scan a library directory.

    Args:
        library_name: Library name (rocblas, hipblaslt, etc.)
        obj_file: Optional specific .hsaco/.co file path. If not given, scans default library path.
    """
    from autokit.isa import list_kernels

    if obj_file:
        kernels = list_kernels(Path(obj_file))
        return json.dumps(
            [
                {
                    "name": k.name,
                    "size": k.size,
                    "vgpr": k.num_vgpr,
                    "sgpr": k.num_sgpr,
                    "macro_tile": k.macro_tile,
                    "vector_width": k.vector_width,
                }
                for k in kernels
            ],
            indent=2,
        )

    from autokit.profile.library_profiler import profile_library_solutions

    report = profile_library_solutions(library_name, coverage=True)
    return json.dumps(report, indent=2)


# ── ISA Services (for Specter) ───────────────────────────────────────────


@mcp.tool()
def disassemble_kernel(obj_file: str, kernel_name: str) -> str:
    """Disassemble a kernel and return raw instruction list with categories.

    Returns instruction mix, category counts, and register info. This is raw
    data — Specter does the analysis and interpretation.
    """
    from autokit.isa import analyze_kernel

    analysis = analyze_kernel(Path(obj_file), kernel_name)
    return json.dumps(
        {
            "kernel": analysis.kernel_name,
            "instruction_count": analysis.instruction_count,
            "category_counts": analysis.category_counts,
            "metrics": analysis.metrics,
            "instructions": [
                {
                    "addr": hex(i.address),
                    "opcode": i.opcode,
                    "operands": i.operands,
                    "category": i.category,
                }
                for i in analysis.instructions[:500]  # Cap for MCP response size
            ],
            "truncated": len(analysis.instructions) > 500,
        },
        indent=2,
    )


@mcp.tool()
def list_kernels(obj_file: str) -> str:
    """List all kernel symbols with metadata from an object file."""
    from autokit.isa import list_kernels as lk

    kernels = lk(Path(obj_file))
    return json.dumps(
        [
            {
                "name": k.name,
                "address": hex(k.address),
                "size": k.size,
                "vgpr": k.num_vgpr,
                "sgpr": k.num_sgpr,
                "agpr": k.num_agpr,
                "macro_tile": k.macro_tile,
                "vector_width": k.vector_width,
                "depth_u": k.depth_u,
            }
            for k in kernels
        ],
        indent=2,
    )


@mcp.tool()
def diff_kernels(
    obj_a: str,
    kernel_a: str,
    obj_b: str,
    kernel_b: str,
) -> str:
    """Compare instruction mix between two kernel objects.

    Returns category-by-category and metric-by-metric deltas.
    """
    from autokit.isa import diff_kernels as dk

    result = dk(Path(obj_a), kernel_a, Path(obj_b), kernel_b)
    return json.dumps(result, indent=2)


# ── Benchmark Services (for Forge + Recon) ───────────────────────────────


@mcp.tool()
def bench_rocblas(args: str) -> str:
    """Run rocblas-bench with given arguments and return structured results.

    Args:
        args: Space-separated arguments (e.g. '-f gemm_ex -m 4096 -n 4096 -k 4096 --a_type f16_r')
    """
    from autokit.bench.rocblas import run_rocblas_bench

    result = run_rocblas_bench(args.split())
    return json.dumps(
        {
            "status": "ok" if result.success else "error",
            "rows": result.rows,
            "stderr": result.stderr,
        },
        indent=2,
    )


@mcp.tool()
def bench_hipblaslt(args: str) -> str:
    """Run hipblaslt-bench with given arguments and return structured results.

    Args:
        args: Space-separated arguments (e.g. '-m 4096 -n 4096 -k 4096 -r f16_r')
    """
    from autokit.bench.hipblaslt import run_hipblaslt_bench

    result = run_hipblaslt_bench(args.split())
    return json.dumps(
        {
            "status": "ok" if result.success else "error",
            "rows": result.rows,
            "stderr": result.stderr,
        },
        indent=2,
    )


@mcp.tool()
def compile_hip(source_file: str, arch: str = "gfx1201", flags: str = "") -> str:
    """Compile a HIP source file to a GPU code object.

    Args:
        source_file: Path to .hip or .cpp source
        arch: GPU architecture (default: gfx1201)
        flags: Space-separated extra compiler flags
    """
    from autokit.bench.hipcc import compile_hip as ch

    flag_list = flags.split() if flags else None
    result = ch(source_file, arch=arch, flags=flag_list)
    return json.dumps(
        {
            "status": "ok" if result.success else "error",
            "output_path": str(result.output_path) if result.output_path else None,
            "exit_code": result.exit_code,
            "stderr": result.stderr,
        },
        indent=2,
    )


# ── Tuning Services (for Forge + Blueprint) ─────────────────────────────


@mcp.tool()
def tune_hipblaslt(args: str) -> str:
    """Sweep all hipblaslt solutions for a problem size and return ranked results.

    Args:
        args: Space-separated problem arguments (e.g. '-m 4096 -n 4096 -k 4096 -r f16_r')
    """
    from autokit.tune.hipblaslt_sweep import sweep_hipblaslt_solutions

    result = sweep_hipblaslt_solutions(args.split())
    # Return top 20 instead of all for MCP response size
    if result.get("all_solutions"):
        result["all_solutions"] = result["all_solutions"][:20]
    return json.dumps(result, indent=2)


# ── Validation Services (for Accord) ────────────────────────────────────


@mcp.tool()
def validate_kernel(kernel_dir: str, reference: str | None = None) -> str:
    """Validate kernel correctness via accordo. Returns pass/fail per stage.

    Args:
        kernel_dir: Path to isolated kernel directory
        reference: Optional reference kernel for comparison
    """
    from autokit.validate.checker import validate_kernel as vk

    result = vk(kernel_dir, reference=reference)
    return json.dumps(result, indent=2)


@mcp.tool()
def ab_compare(obj_a: str, obj_b: str, bench_args: str) -> str:
    """A/B compare two kernel objects by running the same benchmark on both.

    Args:
        obj_a: Path to first kernel object
        obj_b: Path to second kernel object
        bench_args: Benchmark arguments (used with rocblas-bench)
    """
    from autokit.bench.rocblas import run_rocblas_bench

    result_a = run_rocblas_bench(bench_args.split())
    result_b = run_rocblas_bench(bench_args.split())

    time_a = result_a.best_time_us()
    time_b = result_b.best_time_us()

    return json.dumps(
        {
            "obj_a": {"path": obj_a, "time_us": time_a, "rows": result_a.rows[:5]},
            "obj_b": {"path": obj_b, "time_us": time_b, "rows": result_b.rows[:5]},
            "speedup": round(time_a / time_b, 4) if time_a and time_b and time_b > 0 else None,
        },
        indent=2,
    )


# ── Profiling ────────────────────────────────────────────────────────────


@mcp.tool()
def profile_app(command: str, top_k: int = 10) -> str:
    """Profile a GPU application and rank kernels by execution time."""
    from autokit.profile.app_profiler import profile_application

    report = profile_application(command, top_k=top_k)
    return json.dumps(report, indent=2)


@mcp.tool()
def profile_library(library_name: str, problem: str | None = None, coverage: bool = False) -> str:
    """Check library solution coverage for a problem size."""
    from autokit.profile.library_profiler import profile_library_solutions

    report = profile_library_solutions(library_name, problem=problem, coverage=coverage)
    return json.dumps(report, indent=2)


# ── State Services (for Ledger + everyone) ───────────────────────────────


@mcp.tool()
def record_variant(
    kernel: str,
    parent: str,
    optimization: str,
    speedup: float,
    correctness: bool,
    workspace: str = "workspace",
) -> str:
    """Record an optimization variant in the state tree.

    Args:
        kernel: Kernel name
        parent: Parent variant ID (or 'baseline')
        optimization: Description of the optimization applied
        speedup: Measured speedup vs baseline
        correctness: Whether validation passed
        workspace: Workspace directory path
    """
    from autokit.state.tree import record_variant as rv

    result = rv(workspace, kernel, parent, optimization, speedup, correctness)
    return json.dumps(result, indent=2)


@mcp.tool()
def get_optimization_status(workspace: str = "workspace") -> str:
    """Show current optimization tree and progress."""
    from autokit.state.tree import load_state

    state = load_state(workspace)
    return json.dumps(state, indent=2)


@mcp.tool()
def get_journal(workspace: str = "workspace", last_n: int = 50) -> str:
    """Get recent optimization journal entries."""
    from autokit.state.journal import read_journal

    entries = read_journal(workspace, last_n=last_n)
    return json.dumps(entries, indent=2)


# ── Server entry point ───────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="autokit MCP server")
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "http"],
        help="Transport type (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port")
    parser.add_argument("--path", default="/autokit", help="HTTP endpoint path")
    args = parser.parse_args()

    if args.transport == "http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port, path=args.path)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
