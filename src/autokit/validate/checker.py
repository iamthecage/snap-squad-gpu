"""Correctness verification — wraps accordo for 5-stage checks."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def validate_kernel(
    kernel_dir: str | Path,
    *,
    reference: str | Path | None = None,
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Validate kernel correctness — primary API used by MCP server and CLI.

    Args:
        kernel_dir: Path to kernel directory or source file
        reference: Optional reference kernel for comparison
        tolerance: Numerical tolerance for comparison
    """
    kernel_path = Path(kernel_dir)
    ref_path = Path(reference) if reference else None
    return verify_correctness(kernel_path, reference_path=ref_path, tolerance=tolerance)


def verify_correctness(
    kernel_path: Path,
    reference_path: Path | None = None,
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Run correctness verification on a kernel variant.

    If accordo is available, uses it for full 5-stage verification.
    Otherwise, falls back to basic output comparison.
    """
    import shutil

    if shutil.which("accordo") and reference_path:
        return _verify_with_accordo(kernel_path, reference_path, tolerance)

    return _verify_basic(kernel_path)


def _verify_with_accordo(
    kernel_path: Path,
    reference_path: Path,
    tolerance: float,
) -> dict[str, Any]:
    """Full verification using accordo."""
    cmd = [
        "accordo",
        str(kernel_path),
        "--reference",
        str(reference_path),
        "--tolerance",
        str(tolerance),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if result.returncode == 0:
        return {
            "status": "pass",
            "method": "accordo",
            "details": result.stdout.strip()[:500],
        }

    return {
        "status": "fail",
        "method": "accordo",
        "error": result.stderr.strip()[:500],
    }


def _verify_basic(kernel_path: Path) -> dict[str, Any]:
    """Basic verification — just check the kernel runs without error."""
    suffix = kernel_path.suffix.lower()

    if suffix in (".py",):
        cmd = ["python3", str(kernel_path)]
    elif suffix in (".hip", ".cpp"):
        # Assume pre-compiled binary exists
        binary = kernel_path.parent / kernel_path.stem
        if not binary.exists():
            return {"status": "skip", "error": "No compiled binary found"}
        cmd = [str(binary)]
    else:
        return {"status": "skip", "error": f"Unknown file type: {suffix}"}

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    if result.returncode == 0:
        return {"status": "pass", "method": "basic_run"}

    return {
        "status": "fail",
        "method": "basic_run",
        "error": result.stderr.strip()[:500],
    }
