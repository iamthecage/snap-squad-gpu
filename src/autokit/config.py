"""System detection — GPU architecture, available tools, library paths."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# Default ROCm paths (standard apt install)
ROCM_ROOT = Path("/opt/rocm")
ROCBLAS_LIBRARY = ROCM_ROOT / "lib" / "rocblas" / "library"
HIPBLASLT_LIBRARY = ROCM_ROOT / "lib" / "hipblaslt" / "library"
CK_INCLUDE = ROCM_ROOT / "include" / "ck"
ROCWMMA_INCLUDE = ROCM_ROOT / "include" / "rocwmma"


@dataclass
class GPUInfo:
    name: str = "Unknown"
    arch: str = "gfx000"
    compute_units: int = 0
    memory_gb: float = 0.0
    max_clock_mhz: int = 0


@dataclass
class ToolAvailability:
    rocblas_bench: Path | None = None
    hipblaslt_bench: Path | None = None
    hipcc: Path | None = None
    rocminfo: Path | None = None
    rocprof: Path | None = None
    metrix: Path | None = None
    kerncap: Path | None = None
    accordo: Path | None = None


@dataclass
class LibraryPaths:
    rocblas: Path | None = None
    hipblaslt: Path | None = None
    ck: Path | None = None
    aiter_configs: Path | None = None


@dataclass
class SystemConfig:
    gpu: GPUInfo = field(default_factory=GPUInfo)
    tools: ToolAvailability = field(default_factory=ToolAvailability)
    libraries: LibraryPaths = field(default_factory=LibraryPaths)


def _run_quiet(cmd: list[str], timeout: int = 10) -> str | None:
    """Run a command and return stdout, or None on failure."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def detect_gpu() -> GPUInfo:
    """Detect GPU via rocminfo."""
    out = _run_quiet(["rocminfo"])
    if not out:
        return GPUInfo()

    gpu = GPUInfo()
    in_agent = False
    for line in out.splitlines():
        stripped = line.strip()
        if "Agent " in stripped and "Agent " in line:
            in_agent = True
        if not in_agent:
            continue

        if stripped.startswith("Name:"):
            val = stripped.split(":", 1)[1].strip()
            # Match short arch names like "gfx1201", not ISA triples like "amdgcn-amd-amdhsa--gfx1201"
            if val.startswith("gfx") and "-" not in val:
                gpu.arch = val
        elif stripped.startswith("Marketing Name:") and gpu.arch != "gfx000":
            gpu.name = stripped.split(":", 1)[1].strip()
        elif "Compute Unit:" in stripped:
            try:
                gpu.compute_units = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif "Max Clock Freq" in stripped:
            try:
                val = stripped.split(":", 1)[1].strip().split("(")[0].strip()
                gpu.max_clock_mhz = int(val)
            except (ValueError, IndexError):
                pass
        elif stripped.startswith("Size:") and "KB" in stripped and gpu.arch != "gfx000":
            # Memory pool size in KB — take the largest GPU pool
            try:
                val = stripped.split(":", 1)[1].strip().split("(")[0].strip()
                kb = int(val)
                gb = round(kb / (1024 * 1024), 1)
                gpu.memory_gb = max(gpu.memory_gb, gb)
            except (ValueError, IndexError):
                pass

    return gpu


def detect_tools() -> ToolAvailability:
    """Detect which profiling/benchmarking tools are available."""
    tools = ToolAvailability()

    for name, attr in [
        ("rocblas-bench", "rocblas_bench"),
        ("hipblaslt-bench", "hipblaslt_bench"),
        ("hipcc", "hipcc"),
        ("rocminfo", "rocminfo"),
        ("rocprof", "rocprof"),
        ("metrix", "metrix"),
        ("kerncap", "kerncap"),
        ("accordo", "accordo"),
    ]:
        path = shutil.which(name)
        if path:
            setattr(tools, attr, Path(path))

    return tools


def detect_libraries() -> LibraryPaths:
    """Detect available ROCm library configs at default paths."""
    libs = LibraryPaths()

    if ROCBLAS_LIBRARY.is_dir():
        libs.rocblas = ROCBLAS_LIBRARY
    if HIPBLASLT_LIBRARY.is_dir():
        libs.hipblaslt = HIPBLASLT_LIBRARY
    if CK_INCLUDE.is_dir():
        libs.ck = CK_INCLUDE

    # AITER: check pip-installed location
    try:
        import aiter  # type: ignore[import-untyped]

        pkg_dir = Path(aiter.__file__).parent
        configs_dir = pkg_dir / "configs"
        if configs_dir.is_dir():
            libs.aiter_configs = configs_dir
    except ImportError:
        pass

    return libs


def detect_system() -> SystemConfig:
    """Full system detection — GPU, tools, and library paths."""
    return SystemConfig(
        gpu=detect_gpu(),
        tools=detect_tools(),
        libraries=detect_libraries(),
    )
