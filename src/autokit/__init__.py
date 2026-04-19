"""autokit — GPU kernel optimization orchestrator for AMD ROCm."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("autokit")
except PackageNotFoundError:
    __version__ = "0.0.0-dev"
