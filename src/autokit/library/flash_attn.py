"""flash-attention backend — CK backend configuration."""

from __future__ import annotations

from typing import Any

from autokit.library.base import LibraryBackend


class FlashAttnBackend(LibraryBackend):
    """Backend for flash-attention (CK-based on ROCm).

    Flash-attention on AMD uses Composable Kernel as the backend.
    Tuning is limited to: choosing dispatch parameters, head-dim
    specializations, and dropout config. The actual kernels are
    selected by the CK runtime.
    """

    @property
    def name(self) -> str:
        return "flash_attn"

    def find_solutions(self, problem: str) -> dict[str, Any]:
        """Check if flash-attention is available and report capabilities."""
        try:
            import flash_attn  # type: ignore[import-untyped]

            version = getattr(flash_attn, "__version__", "unknown")
            return {
                "library": self.name,
                "status": "ok",
                "version": version,
                "note": "Flash-attention tuning is via CK instance selection",
                "solutions": [],
            }
        except ImportError:
            return {
                "library": self.name,
                "status": "error",
                "error": "flash-attn not installed",
            }

    def benchmark_solution(self, problem: str, solution_id: str | int, **kwargs) -> dict[str, Any]:
        return {
            "status": "not_supported",
            "error": "Flash-attention tuning is done via CK backend selection",
        }

    def benchmark_all(self, problem: str, **kwargs) -> dict[str, Any]:
        return self.find_solutions(problem)

    def get_summary(self) -> dict[str, Any]:
        return self.find_solutions("")

    def get_coverage(self) -> dict[str, Any]:
        return self.find_solutions("")
