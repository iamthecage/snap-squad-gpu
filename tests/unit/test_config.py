"""Unit tests for system config detection."""

from __future__ import annotations

from autokit.config import (
    GPUInfo,
    LibraryPaths,
    SystemConfig,
    ToolAvailability,
    detect_gpu,
    detect_libraries,
    detect_system,
    detect_tools,
)


def test_gpu_info_defaults():
    gpu = GPUInfo()
    assert gpu.arch == "gfx000"
    assert gpu.compute_units == 0


def test_tool_availability_defaults():
    tools = ToolAvailability()
    assert tools.rocblas_bench is None
    assert tools.hipcc is None


def test_library_paths_defaults():
    libs = LibraryPaths()
    assert libs.rocblas is None


def test_system_config_defaults():
    cfg = SystemConfig()
    assert cfg.gpu.arch == "gfx000"
    assert cfg.tools.hipcc is None


def test_detect_gpu_returns_gpu_info():
    """detect_gpu should return a GPUInfo, even if rocminfo isn't available."""
    gpu = detect_gpu()
    assert isinstance(gpu, GPUInfo)
    assert isinstance(gpu.arch, str)


def test_detect_tools_returns_tool_availability():
    tools = detect_tools()
    assert isinstance(tools, ToolAvailability)


def test_detect_libraries_returns_library_paths():
    libs = detect_libraries()
    assert isinstance(libs, LibraryPaths)


def test_detect_system_returns_config():
    cfg = detect_system()
    assert isinstance(cfg, SystemConfig)
    assert isinstance(cfg.gpu, GPUInfo)
    assert isinstance(cfg.tools, ToolAvailability)
    assert isinstance(cfg.libraries, LibraryPaths)
