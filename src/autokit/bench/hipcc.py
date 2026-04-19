"""Wrapper for hipcc — compile HIP source to GPU objects."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CompileResult:
    """Result from compiling a HIP source file."""

    command: list[str]
    output_path: Path | None = None
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""

    @property
    def success(self) -> bool:
        return self.exit_code == 0 and self.output_path is not None and self.output_path.exists()


def find_hipcc() -> Path | None:
    """Locate hipcc in standard ROCm paths."""
    candidates = [
        Path("/opt/rocm/bin/hipcc"),
        Path("/usr/bin/hipcc"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def compile_hip(
    source: str | Path,
    output: str | Path | None = None,
    *,
    arch: str = "gfx1201",
    flags: list[str] | None = None,
    timeout: int = 120,
) -> CompileResult:
    """Compile a HIP source file to a GPU code object.

    Args:
        source: Path to .hip or .cpp source file
        output: Output path (defaults to <source_stem>.hsaco)
        arch: GPU architecture target
        flags: Additional compiler flags
        timeout: Subprocess timeout in seconds
    """
    hipcc = find_hipcc()
    if hipcc is None:
        return CompileResult(command=["hipcc"], exit_code=1, stderr="hipcc not found")

    source = Path(source)
    if output is None:
        output = source.with_suffix(".hsaco")
    output = Path(output)

    cmd = [
        str(hipcc),
        str(source),
        "-o",
        str(output),
        f"--offload-arch={arch}",
        "-fPIC",
        "--genco",
    ]
    if flags:
        cmd.extend(flags)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return CompileResult(command=cmd, exit_code=124, stderr=f"Timed out after {timeout}s")

    return CompileResult(
        command=cmd,
        output_path=output if result.returncode == 0 else None,
        exit_code=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
    )
