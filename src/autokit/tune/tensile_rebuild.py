"""Tensile library rebuild wrapper."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TensileRebuildResult:
    """Result from running TensileCreateLibrary."""

    command: list[str]
    output_dir: Path | None = None
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""

    @property
    def success(self) -> bool:
        return self.exit_code == 0


def find_tensile_create_library() -> Path | None:
    """Locate TensileCreateLibrary script."""
    candidates = [
        Path("/opt/rocm/bin/TensileCreateLibrary"),
        Path("/usr/bin/TensileCreateLibrary"),
    ]
    # Also check pip-installed tensile
    try:
        import shutil

        p = shutil.which("TensileCreateLibrary")
        if p:
            candidates.insert(0, Path(p))
    except Exception:
        pass

    for p in candidates:
        if p.exists():
            return p
    return None


def rebuild_tensile_library(
    config: str | Path,
    output_dir: str | Path,
    *,
    arch: str = "gfx1201",
    code_object_version: str = "default",
    num_threads: int = 4,
    extra_args: list[str] | None = None,
    timeout: int = 1800,
) -> TensileRebuildResult:
    """Run TensileCreateLibrary to rebuild kernels from a config.

    Args:
        config: Path to Tensile YAML/config file
        output_dir: Output directory for built library
        arch: GPU architecture target
        code_object_version: Code object version
        num_threads: Build parallelism
        extra_args: Additional TensileCreateLibrary arguments
        timeout: Subprocess timeout in seconds
    """
    tcl = find_tensile_create_library()
    if tcl is None:
        return TensileRebuildResult(
            command=["TensileCreateLibrary"],
            exit_code=1,
            stderr="TensileCreateLibrary not found",
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(tcl),
        str(config),
        str(output_dir),
        f"--architecture={arch}",
        f"--num-threads={num_threads}",
    ]
    if code_object_version != "default":
        cmd.append(f"--code-object-version={code_object_version}")
    if extra_args:
        cmd.extend(extra_args)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return TensileRebuildResult(
            command=cmd,
            exit_code=124,
            stderr=f"Timed out after {timeout}s",
        )

    return TensileRebuildResult(
        command=cmd,
        output_dir=output_dir if result.returncode == 0 else None,
        exit_code=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
    )
