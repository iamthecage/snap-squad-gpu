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


@analyze.command("report")
@click.argument("target", type=click.Path(exists=True))
@click.option("--kernel", "-k", default=None, help="Filter to kernels matching this substring")
@click.option("--workspace", "-w", default=None, help="Override workspace directory (default: ~/.autokit/reports/<backend>/<name>/)")
@click.option("--arch", default="gfx1201", help="GPU architecture")
@click.option("--output", "-o", default=None, help="Copy final report to this path")
def analyze_report_cmd(target: str, kernel: str | None, workspace: str | None, arch: str, output: str | None):
    """Analyze kernels in a .co file — exhaustive findings, resumable.

    Extracts the ELF, disassembles, classifies instructions, and generates
    comprehensive findings. Progress is saved after every kernel so
    interrupted runs can resume.

    Use -k to filter to a single kernel (substring match on kernel name).
    Without -k, all kernels in the .co are analyzed.

    Reports are stored persistently under ~/.autokit/reports/<backend>/<name>/
    and can be listed with `autokit analyze list-reports`.

    \b
    Examples:
      autokit analyze report /opt/rocm/lib/rocblas/library/TensileLibrary_...gfx1201.co
      autokit analyze report library.co -k MT64x64x16_MI16
      autokit analyze report kernel.co -w /tmp/my_analysis/
    """
    from autokit.analyze.report import AnalysisReport, default_workspace, detect_backend

    target_path = Path(target)
    if workspace is None:
        workspace = str(default_workspace(target))

    def progress(name: str, idx: int, total: int):
        short_name = name[:60] + "..." if len(name) > 60 else name
        console.print(f"  [{idx}/{total}] {short_name}")

    backend = detect_backend(target)
    console.print(f"[bold]Analyzing: {target_path.name}[/bold]")
    console.print(f"[dim]Backend: {backend}[/dim]")
    if kernel:
        console.print(f"[dim]Kernel filter: {kernel}[/dim]")
    console.print(f"[dim]Workspace: {workspace}[/dim]")
    console.print(f"[dim]Arch: {arch}[/dim]\n")

    report = AnalysisReport.create(target, workspace, arch=arch, kernel_filter=kernel)

    try:
        report_path = report.run(progress_cb=progress)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        console.print(f"[yellow]Progress saved. Resume with:[/yellow]")
        console.print(f"  autokit analyze resume {report.workspace}/report.json")
        raise SystemExit(1)

    # Print summary
    s = report.summary
    console.print(f"\n[bold green]Analysis complete[/bold green]")
    console.print(f"  Kernels: {s.get('analyzed', 0)}/{s.get('total_kernels', 0)} analyzed, {s.get('errored', 0)} errors")
    console.print(f"  Findings: {s.get('total_findings', 0)}")

    sev = s.get("severity_counts", {})
    if sev:
        parts = []
        for level in ("critical", "high", "medium", "low", "info"):
            count = sev.get(level, 0)
            if count:
                color = {"critical": "red", "high": "red", "medium": "yellow", "low": "dim", "info": "dim"}.get(level, "")
                parts.append(f"[{color}]{level}={count}[/{color}]")
        console.print(f"    {', '.join(parts)}")

    pgr0 = s.get("pgr0_count", 0)
    plr0 = s.get("plr0_count", 0)
    total = s.get("total_kernels", 1)
    if pgr0 or plr0:
        console.print(f"  Prefetch: {pgr0}/{total} kernels have PGR=0, {plr0}/{total} have PLR=0")

    console.print(f"\n  Report: {report_path}")

    if output:
        import shutil
        shutil.copy2(report_path, output)
        console.print(f"  Copied to: {output}")


@analyze.command("resume")
@click.argument("report_file", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, help="Copy final report to this path")
def analyze_resume_cmd(report_file: str, output: str | None):
    """Resume an interrupted analysis report.

    Picks up where the last run left off — only analyzes kernels that
    are still in 'pending' status.
    """
    from autokit.analyze.report import AnalysisReport

    report = AnalysisReport.load(report_file)
    pending = sum(1 for ke in report.kernels.values() if ke.status == "pending")
    if pending == 0:
        console.print(f"[green]All {report.total_kernels} kernels already analyzed.[/green]")
        console.print(f"  Report: {report_file}")
        return

    def progress(name: str, idx: int, total: int):
        short_name = name[:60] + "..." if len(name) > 60 else name
        console.print(f"  [{idx}/{total}] {short_name}")

    console.print(f"[bold]Resuming analysis: {Path(report.target).name}[/bold]")
    console.print(f"[dim]{pending} kernels remaining[/dim]\n")

    try:
        report_path = report.run(progress_cb=progress)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        console.print(f"[yellow]Progress saved. Resume again with:[/yellow]")
        console.print(f"  autokit analyze resume {report_file}")
        raise SystemExit(1)

    s = report.summary
    console.print(f"\n[bold green]Analysis complete[/bold green]")
    console.print(f"  Kernels: {s.get('analyzed', 0)}/{s.get('total_kernels', 0)}")
    console.print(f"  Findings: {s.get('total_findings', 0)}")
    console.print(f"  Report: {report_path}")

    if output:
        import shutil
        shutil.copy2(report_path, output)
        console.print(f"  Copied to: {output}")


@analyze.command("batch")
@click.argument("backend", type=click.Choice(["rocblas", "hipblaslt"]))
@click.option("--arch", default="gfx1201", help="GPU architecture")
def analyze_batch_cmd(backend: str, arch: str):
    """Analyze ALL .co files for a library backend.

    Discovers every .co file under the library's install path,
    runs a full report for each, and prints a summary table.

    \b
    Examples:
      autokit analyze batch rocblas
      autokit analyze batch rocblas --arch gfx1200
      autokit analyze batch hipblaslt
    """
    from autokit.analyze.report import AnalysisReport, default_workspace, library_co_paths

    co_files = library_co_paths(backend, arch)
    if not co_files:
        console.print(f"[red]No .co files found for {backend} (arch={arch})[/red]")
        raise SystemExit(1)

    console.print(f"[bold]Batch analysis: {backend}[/bold]")
    console.print(f"[dim]Found {len(co_files)} .co files for {arch}[/dim]\n")

    results: list[dict] = []
    for i, co_path in enumerate(co_files):
        console.print(f"[bold][{i + 1}/{len(co_files)}] {co_path.name}[/bold]")
        workspace = str(default_workspace(str(co_path)))

        try:
            report = AnalysisReport.create(str(co_path), workspace, arch=arch)
            report_path = report.run()
            s = report.summary
            results.append({
                "file": co_path.name,
                "status": "complete",
                "kernels": s.get("total_kernels", 0),
                "findings": s.get("total_findings", 0),
                "path": str(report_path),
            })
            console.print(f"  [green]{s.get('total_kernels', 0)} kernels, {s.get('total_findings', 0)} findings[/green]")
        except Exception as e:
            results.append({
                "file": co_path.name,
                "status": "error",
                "kernels": 0,
                "findings": 0,
                "error": str(e),
            })
            console.print(f"  [red]Error: {e}[/red]")

    # Summary table
    console.print(f"\n[bold]Batch Summary: {backend}[/bold]")
    t = Table()
    t.add_column("File")
    t.add_column("Status")
    t.add_column("Kernels", justify="right")
    t.add_column("Findings", justify="right")

    total_kernels = 0
    total_findings = 0
    for r in results:
        color = "green" if r["status"] == "complete" else "red"
        t.add_row(
            r["file"],
            f"[{color}]{r['status']}[/{color}]",
            str(r["kernels"]),
            str(r["findings"]),
        )
        total_kernels += r["kernels"]
        total_findings += r["findings"]

    t.add_row("", "[bold]TOTAL[/bold]", f"[bold]{total_kernels}[/bold]", f"[bold]{total_findings}[/bold]")
    console.print(t)


@analyze.command("list-reports")
@click.option("--backend", "-b", default=None, help="Filter by backend (rocblas, hipblaslt, etc.)")
def analyze_list_reports_cmd(backend: str | None):
    """List all stored analysis reports.

    Reports are stored under ~/.autokit/reports/<backend>/<name>/.
    """
    from autokit.analyze.report import list_reports, REPORTS_BASE

    reports = list_reports(backend)
    if not reports:
        console.print(f"[dim]No reports found in {REPORTS_BASE}[/dim]")
        return

    t = Table(title="Analysis Reports")
    t.add_column("Backend")
    t.add_column("Name")
    t.add_column("Status")
    t.add_column("Kernels", justify="right")
    t.add_column("Findings", justify="right")
    t.add_column("Updated")

    for r in reports:
        status = r.get("status", "?")
        color = {"complete": "green", "in_progress": "yellow", "corrupt": "red"}.get(status, "")
        analyzed = r.get("analyzed", 0)
        total = r.get("total_kernels", 0)
        t.add_row(
            r.get("backend", "?"),
            r.get("name", "?"),
            f"[{color}]{status}[/{color}]" if color else status,
            f"{analyzed}/{total}",
            str(r.get("findings", "")),
            r.get("updated_at", ""),
        )
    console.print(t)
    console.print(f"\n[dim]Reports dir: {REPORTS_BASE}[/dim]")


@analyze.command("show-report")
@click.argument("name")
@click.option("--backend", "-b", default=None, help="Backend (auto-detected if only one match)")
@click.option("--kernels", is_flag=True, help="Show per-kernel summary")
def analyze_show_report_cmd(name: str, backend: str | None, kernels: bool):
    """Show summary of a stored report by name.

    \b
    Examples:
      autokit analyze show-report B8B8_HPA_gfx1201
      autokit analyze show-report B8B8_HPA_gfx1201 --kernels
    """
    from autokit.analyze.report import list_reports, REPORTS_BASE

    reports = list_reports(backend)
    matches = [r for r in reports if r["name"] == name]
    if not matches:
        # Try substring match
        matches = [r for r in reports if name in r["name"]]
    if not matches:
        console.print(f"[red]No report matching '{name}'. Use `autokit analyze list-reports`.[/red]")
        raise SystemExit(1)
    if len(matches) > 1:
        console.print(f"[yellow]Multiple matches:[/yellow]")
        for m in matches:
            console.print(f"  {m['backend']}/{m['name']}")
        console.print("Specify --backend to disambiguate.")
        raise SystemExit(1)

    r = matches[0]
    data = json.loads(Path(r["path"]).read_text())
    s = data.get("summary", {})

    console.print(f"[bold]{r['backend']}/{r['name']}[/bold]")
    console.print(f"  Target: {data.get('target', '?')}")
    console.print(f"  Status: {data.get('status', '?')}")
    console.print(f"  Kernels: {s.get('analyzed', 0)}/{s.get('total_kernels', 0)}, {s.get('errored', 0)} errors")
    console.print(f"  Findings: {s.get('total_findings', 0)}")

    sev = s.get("severity_counts", {})
    if sev:
        parts = []
        for level in ("critical", "high", "medium", "low", "info"):
            count = sev.get(level, 0)
            if count:
                color = {"critical": "red", "high": "red", "medium": "yellow", "low": "dim", "info": "dim"}.get(level, "")
                parts.append(f"[{color}]{level}={count}[/{color}]")
        console.print(f"    {', '.join(parts)}")

    console.print(f"  Created: {data.get('created_at', '?')}")
    console.print(f"  Updated: {data.get('updated_at', '?')}")
    console.print(f"  Path: {r['path']}")

    if kernels:
        console.print()
        kt = Table(title="Kernels")
        kt.add_column("Kernel", max_width=60)
        kt.add_column("Instructions", justify="right")
        kt.add_column("VGPRs", justify="right")
        kt.add_column("Critical", justify="right")
        kt.add_column("High", justify="right")
        kt.add_column("Findings", justify="right")

        for kname, kdata in data.get("kernels", {}).items():
            fc = kdata.get("finding_counts", {})
            vgpr = kdata.get("profile", {}).get("vgpr_count", "?")
            short = kname[:58] + ".." if len(kname) > 60 else kname
            kt.add_row(
                short,
                str(kdata.get("instruction_count", "?")),
                str(vgpr),
                str(fc.get("critical", 0)),
                str(fc.get("high", 0)),
                str(len(kdata.get("findings", []))),
            )
        console.print(kt)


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


# ── autokit optimize ──────────────────────────────────────────────────────


@main.command()
@click.argument("target")
@click.option("--budget", default=50, type=int, help="Max optimization iterations")
@click.option("--workspace", default="workspace", help="Workspace directory for artifacts")
@click.option("--model", default=None, help="Override model (e.g. claude-sonnet-4.6)")
@click.option("--timeout", default=900, type=int, help="Agent timeout in seconds")
@click.option("--backend", default=None, help="Agent backend (copilot, acp)")
@click.option("--output", "-o", default=None, help="Write result JSON to file")
def optimize(
    target: str,
    budget: int,
    workspace: str,
    model: str | None,
    timeout: int,
    backend: str | None,
    output: str | None,
):
    """Optimize a GPU kernel, library config, or application.

    TARGET can be:

    \b
      - A .co/.hsaco file     → ISA-level kernel optimization
      - A .hip/.cpp file      → source-level kernel optimization
      - A library name        → library solution sweep (rocblas, hipblaslt, ck, aiter)
      - An app command        → full application optimization pipeline

    This dispatches to the Blueprint agent (pipeline orchestrator), which
    coordinates the full squad: Recon profiles, Scalpel extracts, Forge
    optimizes, Accord validates, Specter advises on ISA, Ledger records.

    Examples:

    \b
      autokit optimize kernel.co
      autokit optimize matmul.hip
      autokit optimize rocblas
      autokit optimize "./my_gpu_app --size 4096"
    """
    from autokit.agents import AgentConfig, get_backend

    try:
        be = get_backend(backend)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    # Build context-aware prompt for Blueprint
    target_path = Path(target)
    parts = [
        f"Optimize target: {target}",
        f"Budget: {budget} iterations",
        f"Workspace: {workspace}",
    ]

    if target_path.exists():
        suffix = target_path.suffix.lower()
        if suffix in (".co", ".hsaco"):
            from autokit.optimize.kernel_type import detect_kernel_type

            ktype = detect_kernel_type(target_path)
            parts.append(f"This is a GPU code object file ({suffix}), detected as: {ktype.kind} for {ktype.arch}.")
            parts.append("")
            parts.append(ktype.recipe)
            parts.append("")
            parts.append("After extraction, analyze the ISA, identify bottlenecks, and run the edit-bench loop.")
            if ktype.kind == "tensile":
                parts.append("Consult rdna4_kb/tensile-kernel-dispatch.md for kernarg layout and launch parameters.")
        elif suffix in (".hip", ".cpp", ".cu"):
            parts.append(f"This is a GPU source file ({suffix}).")
            parts.append("Profile, identify bottlenecks, and optimize the source.")
        elif suffix in (".py",):
            parts.append("This is a Python/Triton kernel file.")
            parts.append("Extract the kernel, profile, and optimize.")
        elif suffix in (".yaml", ".yml"):
            parts.append("This is a Tensile/library config file.")
            parts.append("Rebuild and benchmark the library with this config.")
        else:
            parts.append(f"Unknown file type ({suffix}). Profile and analyze it.")
    elif target in ("rocblas", "hipblaslt", "ck", "aiter"):
        parts.append(f"This is a library name. Sweep solutions for {target} and find the best config.")
    else:
        parts.append("This looks like an application command. Run the full pipeline:")
        parts.append("  1. Profile the app (Recon)")
        parts.append("  2. Rank kernels by Amdahl impact")
        parts.append("  3. Extract + optimize hot kernels (Scalpel → Forge)")
        parts.append("  4. Validate correctness (Accord)")

    prompt = "\n".join(parts)

    console.print(f"[bold]Dispatching to Blueprint (pipeline orchestrator)[/bold]")
    console.print(f"[dim]Target: {target}[/dim]")
    console.print(f"[dim]Budget: {budget} iterations[/dim]\n")

    config = AgentConfig(
        model=model,
        timeout=timeout,
        budget=budget,
    )

    result = be.invoke("blueprint", prompt, config)

    if result.success:
        response = result.response_text
        if output:
            Path(output).write_text(response)
            console.print(f"[green]Response written to {output}[/green]")
        else:
            console.print(response or "[dim]Agent returned no text.[/dim]")
    else:
        console.print(f"[red]Optimization failed (exit {result.exit_code})[/red]")
        if result.stderr:
            console.print(f"[red]{result.stderr}[/red]")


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
