"""autokit CLI — GPU kernel optimization orchestrator.

autokit is the hands: it disassembles, benchmarks, compiles, and validates.
The snap-squad agents are the brains: they decide what to optimize.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from autokit.config import detect_system

console = Console()


@click.group()
@click.version_option(package_name="autokit")
def main():
    """Autokit — GPU kernel optimization orchestrator for AMD ROCm."""


# ── autokit info ──────────────────────────────────────────────────────────


@main.command()
def info():
    """Show detected system configuration."""
    cfg = detect_system()

    console.print("\n[bold]GPU[/bold]")
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("Name", cfg.gpu.name)
    t.add_row("Architecture", cfg.gpu.arch)
    t.add_row("Compute Units", str(cfg.gpu.compute_units))
    t.add_row("Memory", f"{cfg.gpu.memory_gb} GB")
    console.print(t)

    console.print("\n[bold]Tools[/bold]")
    t = Table(show_header=False, box=None, padding=(0, 2))
    for name in [
        "rocblas_bench",
        "hipblaslt_bench",
        "hipcc",
        "rocminfo",
        "rocprof",
        "metrix",
        "kerncap",
        "accordo",
    ]:
        path = getattr(cfg.tools, name)
        status = f"[green]✓[/green] {path}" if path else "[red]✗[/red] not found"
        t.add_row(name.replace("_", "-"), status)
    console.print(t)

    console.print("\n[bold]Libraries[/bold]")
    t = Table(show_header=False, box=None, padding=(0, 2))
    for name in ["rocblas", "hipblaslt", "ck", "aiter_configs"]:
        path = getattr(cfg.libraries, name)
        status = f"[green]✓[/green] {path}" if path else "[dim]—[/dim]"
        t.add_row(name.replace("_", " "), status)
    console.print(t)

    # Check agent backends
    from autokit.agents import list_backends

    console.print("\n[bold]Agent Backends[/bold]")
    for name, avail in list_backends().items():
        status = "[green]✓[/green] available" if avail else "[red]✗[/red] not found"
        console.print(f"  {name:12s} {status}")

    # Check MCP endpoints
    from autokit.agents.endpoints import DEFAULT_ENDPOINTS, check_endpoint_health

    console.print("\n[bold]MCP Endpoints[/bold]")
    for name, ep in DEFAULT_ENDPOINTS.items():
        reachable = check_endpoint_health(ep, timeout=1.0)
        status = f"[green]✓[/green] {ep.http_url}" if reachable else f"[dim]✗ {ep.http_url}[/dim]"
        console.print(f"  {name:20s} {status}")
    console.print()


# ── autokit run <agent> ──────────────────────────────────────────────────


@main.command()
@click.argument(
    "agent",
    type=click.Choice(
        ["recon", "scalpel", "specter", "forge", "accord", "blueprint", "ledger"],
    ),
)
@click.argument("prompt")
@click.option("--model", default=None, help="Override model (e.g. claude-sonnet-4.6)")
@click.option("--timeout", default=600, type=int, help="Agent timeout in seconds")
@click.option("--max-continues", default=None, type=int, help="Max autopilot continuation rounds")
@click.option("--output", "-o", default=None, help="Write agent response to file")
@click.option("--backend", default=None, help="Agent backend (copilot, acp)")
def run(
    agent: str,
    prompt: str,
    model: str | None,
    timeout: int,
    max_continues: int | None,
    output: str | None,
    backend: str | None,
):
    """Invoke a snap-squad agent via the configured backend."""
    from autokit.agents import AgentConfig, get_backend

    try:
        be = get_backend(backend)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    console.print(f"[bold]Invoking agent:[/bold] {agent} (via {be.name})")
    console.print(f"[dim]Prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}[/dim]\n")

    config = AgentConfig(
        model=model,
        timeout=timeout,
        max_turns=max_continues,
    )

    result = be.invoke(agent, prompt, config)

    if result.success:
        response = result.response_text
        if output:
            Path(output).write_text(response)
            console.print(f"[green]Response written to {output}[/green]")
        else:
            console.print(response or "[dim]Agent returned no text.[/dim]")
    else:
        console.print(f"[red]Agent failed (exit {result.exit_code})[/red]")
        if result.stderr:
            console.print(f"[red]{result.stderr}[/red]")

    return result


# ── autokit analyze ──────────────────────────────────────────────────────


@main.group()
def analyze():
    """ISA disassembly and analysis (data only — agents interpret)."""


@analyze.command("kernel")
@click.argument("obj_file", type=click.Path(exists=True))
@click.option("--kernel", "-k", default=None, help="Specific kernel name")
@click.option("--output", "-o", default=None, help="Output JSON file")
def analyze_kernel_cmd(obj_file: str, kernel: str | None, output: str | None):
    """Disassemble and report raw ISA metrics for a kernel."""
    from autokit.isa import analyze_kernel, analyze_object

    obj_path = Path(obj_file)

    if kernel:
        analysis = analyze_kernel(obj_path, kernel)
        data = {
            "kernel": analysis.kernel_name,
            "instruction_count": analysis.instruction_count,
            "category_counts": analysis.category_counts,
            "metrics": analysis.metrics,
        }
    else:
        analyses = analyze_object(obj_path, max_kernels=5)
        data = {
            "file": str(obj_path),
            "kernels": [
                {
                    "kernel": a.kernel_name,
                    "instruction_count": a.instruction_count,
                    "category_counts": a.category_counts,
                    "metrics": a.metrics,
                }
                for a in analyses
            ],
        }

    if output:
        Path(output).write_text(json.dumps(data, indent=2))
        console.print(f"[green]Written to {output}[/green]")
    else:
        console.print(json.dumps(data, indent=2))


@analyze.command("list")
@click.argument("obj_file", type=click.Path(exists=True))
def analyze_list_cmd(obj_file: str):
    """List all kernels in an object file."""
    from autokit.isa import list_kernels

    kernels = list_kernels(Path(obj_file))
    if not kernels:
        console.print("[dim]No kernels found.[/dim]")
        return

    t = Table(title=f"Kernels in {Path(obj_file).name}")
    t.add_column("Name")
    t.add_column("Size", justify="right")
    t.add_column("VGPRs", justify="right")
    t.add_column("SGPRs", justify="right")
    t.add_column("Tile")

    for k in kernels:
        t.add_row(k.name, str(k.size), str(k.num_vgpr), str(k.num_sgpr), k.macro_tile or "—")
    console.print(t)


@analyze.command("diff")
@click.argument("obj_a", type=click.Path(exists=True))
@click.argument("obj_b", type=click.Path(exists=True))
@click.option("--kernel", "-k", required=True, help="Kernel name to compare")
@click.option("--output", "-o", default=None, help="Output JSON file")
def analyze_diff_cmd(obj_a: str, obj_b: str, kernel: str, output: str | None):
    """Compare ISA between two kernel objects."""
    from autokit.isa import diff_kernels

    result = diff_kernels(Path(obj_a), kernel, Path(obj_b), kernel)

    if output:
        Path(output).write_text(json.dumps(result, indent=2))
        console.print(f"[green]Written to {output}[/green]")
    else:
        console.print(json.dumps(result, indent=2))


# ── autokit bench ────────────────────────────────────────────────────────


@main.group()
def bench():
    """Run GPU benchmarks (rocblas-bench, hipblaslt-bench)."""


@bench.command("rocblas")
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
@click.option("--output", "-o", default=None, help="Output JSON file")
def bench_rocblas_cmd(args: tuple[str, ...], output: str | None):
    """Run rocblas-bench with given arguments."""
    from autokit.bench.rocblas import run_rocblas_bench

    result = run_rocblas_bench(list(args))
    data = {
        "status": "ok" if result.success else "error",
        "exit_code": result.exit_code,
        "rows": result.rows,
        "stderr": result.stderr,
    }

    if output:
        Path(output).write_text(json.dumps(data, indent=2))
        console.print(f"[green]Written to {output}[/green]")
    elif result.success and result.rows:
        t = Table(title="rocblas-bench results")
        cols = list(result.rows[0].keys())[:8]
        for col in cols:
            t.add_column(col, justify="right" if col != "transA" else "left")
        for row in result.rows[:20]:
            t.add_row(*[str(row.get(c, "")) for c in cols])
        console.print(t)
    else:
        console.print(f"[red]Exit {result.exit_code}: {result.stderr}[/red]")


@bench.command("hipblaslt")
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
@click.option("--output", "-o", default=None, help="Output JSON file")
def bench_hipblaslt_cmd(args: tuple[str, ...], output: str | None):
    """Run hipblaslt-bench with given arguments."""
    from autokit.bench.hipblaslt import run_hipblaslt_bench

    result = run_hipblaslt_bench(list(args))
    data = {
        "status": "ok" if result.success else "error",
        "exit_code": result.exit_code,
        "rows": result.rows,
        "stderr": result.stderr,
    }

    if output:
        Path(output).write_text(json.dumps(data, indent=2))
        console.print(f"[green]Written to {output}[/green]")
    elif result.success and result.rows:
        t = Table(title="hipblaslt-bench results")
        cols = list(result.rows[0].keys())[:8]
        for col in cols:
            t.add_column(col)
        for row in result.rows[:20]:
            t.add_row(*[str(row.get(c, "")) for c in cols])
        console.print(t)
    else:
        console.print(f"[red]Exit {result.exit_code}: {result.stderr}[/red]")


# ── autokit compile ──────────────────────────────────────────────────────


@main.command()
@click.argument("source", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, help="Output file path")
@click.option("--arch", default="gfx1201", help="GPU architecture")
@click.option("--flags", multiple=True, help="Additional compiler flags")
def compile(source: str, output: str | None, arch: str, flags: tuple[str, ...]):
    """Compile a HIP source file to a GPU code object."""
    from autokit.bench.hipcc import compile_hip

    result = compile_hip(source, output, arch=arch, flags=list(flags) if flags else None)
    if result.success:
        console.print(f"[green]✓ Compiled: {result.output_path}[/green]")
    else:
        console.print(f"[red]✗ Compilation failed (exit {result.exit_code})[/red]")
        if result.stderr:
            console.print(result.stderr)


# ── autokit tune ─────────────────────────────────────────────────────────


@main.group()
def tune():
    """Library-native tuning (solution sweeps, Tensile rebuilds)."""


@tune.command("hipblaslt")
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
@click.option("--output-csv", default=None, help="Write ranked solutions to CSV")
def tune_hipblaslt_cmd(args: tuple[str, ...], output_csv: str | None):
    """Sweep all hipblaslt solutions for a problem size."""
    from autokit.tune.hipblaslt_sweep import sweep_hipblaslt_solutions

    result = sweep_hipblaslt_solutions(list(args), output_csv=output_csv)
    if result.get("status") == "ok":
        total = result.get("total_solutions", 0)
        console.print(f"[green]Found {total} solutions[/green]")
        best = result.get("best")
        if best:
            console.print(f"  Best: {best.get('hipblaslt-Gflops', '?')} Gflops")
        if output_csv:
            console.print(f"  CSV: {output_csv}")
    else:
        console.print(f"[red]Sweep failed: {result.get('stderr', 'unknown')}[/red]")


@tune.command("tensile")
@click.argument("config", type=click.Path(exists=True))
@click.argument("output_dir")
@click.option("--arch", default="gfx1201", help="GPU architecture")
@click.option("--threads", default=4, type=int, help="Build parallelism")
def tune_tensile_cmd(config: str, output_dir: str, arch: str, threads: int):
    """Rebuild Tensile library from a config file."""
    from autokit.tune.tensile_rebuild import rebuild_tensile_library

    result = rebuild_tensile_library(config, output_dir, arch=arch, num_threads=threads)
    if result.success:
        console.print(f"[green]✓ Built to {result.output_dir}[/green]")
    else:
        console.print(f"[red]✗ Build failed (exit {result.exit_code})[/red]")
        if result.stderr:
            console.print(result.stderr[:500])


# ── autokit validate ─────────────────────────────────────────────────────


@main.command()
@click.argument("kernel_dir", type=click.Path(exists=True))
@click.option("--reference", default=None, help="Reference kernel for comparison")
def validate(kernel_dir: str, reference: str | None):
    """Validate kernel correctness via accordo."""
    from autokit.validate.checker import validate_kernel

    result = validate_kernel(kernel_dir, reference=reference)
    status = result.get("status", "unknown")
    if status == "pass":
        console.print("[green]✓ Validation passed[/green]")
    elif status == "error":
        console.print(f"[red]✗ Validation error: {result.get('error', 'unknown')}[/red]")
    else:
        console.print(f"[yellow]Validation: {status}[/yellow]")

    stages = result.get("stages", [])
    if stages:
        for s in stages:
            icon = "✓" if s.get("pass") else "✗"
            color = "green" if s.get("pass") else "red"
            console.print(f"  [{color}]{icon}[/{color}] {s.get('name', '?')}")


# ── autokit profile ──────────────────────────────────────────────────────


@main.group()
def profile():
    """Profile GPU applications or library configurations."""


@profile.command("app")
@click.argument("command")
@click.option("--top", "-k", default=10, help="Show top K kernels")
@click.option("--output", "-o", default=None, help="Output JSON file")
def profile_app(command: str, top: int, output: str | None):
    """Profile a GPU application and rank kernels by execution time."""
    from autokit.profile.app_profiler import profile_application

    report = profile_application(command, top_k=top)

    if output:
        Path(output).write_text(json.dumps(report, indent=2))
        console.print(f"[green]Report written to {output}[/green]")
    else:
        _print_profile_report(report)


@profile.command("library")
@click.argument("name", type=click.Choice(["rocblas", "hipblaslt", "aiter", "ck"]))
@click.option("--problem", "-p", default=None, help="Problem specification")
@click.option("--coverage", is_flag=True, help="Show solution coverage summary")
def profile_library(name: str, problem: str | None, coverage: bool):
    """Check library solution coverage for a problem size."""
    from autokit.profile.library_profiler import profile_library_solutions

    report = profile_library_solutions(name, problem=problem, coverage=coverage)
    _print_library_report(report)


# ── autokit status ───────────────────────────────────────────────────────


@main.command()
@click.option("--workspace", default="workspace", help="Workspace directory")
def status(workspace: str):
    """Show current optimization state."""
    from autokit.state.tree import load_state

    state = load_state(workspace)
    if not state:
        console.print("[dim]No optimization state found.[/dim]")
        return

    console.print(f"\n[bold]Optimization State[/bold] ({workspace}/)")
    for kernel_name, tree in state.items():
        variants = tree.get("variants", [])
        best = max(variants, key=lambda v: v.get("speedup", 1.0)) if variants else None
        status_str = f"[green]{best['speedup']:.2f}×[/green]" if best else "[dim]—[/dim]"
        console.print(f"  {kernel_name}: {len(variants)} variants, best {status_str}")
    console.print()


# ── Output formatters ────────────────────────────────────────────────────


def _print_profile_report(report: dict):
    console.print("\n[bold]Profile Report[/bold]")

    device = report.get("device", {})
    if device:
        console.print(f"  Device: {device.get('name', '?')} ({device.get('arch', '?')})")

    kernels = report.get("kernels", [])
    if not kernels:
        console.print("  [dim]No kernels found.[/dim]")
        return

    t = Table(title=f"Top {len(kernels)} Kernels")
    t.add_column("#", style="dim")
    t.add_column("Kernel")
    t.add_column("Time (µs)", justify="right")
    t.add_column("% Total", justify="right")

    for i, k in enumerate(kernels, 1):
        t.add_row(
            str(i),
            k.get("name", "?"),
            f"{k.get('time_us', 0):.1f}",
            f"{k.get('pct_total', 0):.1f}%",
        )
    console.print(t)
    console.print()


def _print_library_report(report: dict):
    console.print(f"\n[bold]Library: {report.get('library', '?')}[/bold]")

    if report.get("status") == "error":
        console.print(f"  [red]Error: {report.get('error')}[/red]\n")
        return

    path = report.get("path")
    if path:
        console.print(f"  Path: {path}")
    for key in ["dat_files", "code_objects", "config_files", "header_files", "total_tuned_entries"]:
        if key in report:
            console.print(f"  {key.replace('_', ' ').title()}: {report[key]}")

    archs = report.get("architectures")
    if archs:
        console.print(f"  Architectures: {', '.join(archs)}")

    console.print()
