"""Composable Kernel backend — instance discovery (read-only for now)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autokit.config import CK_INCLUDE
from autokit.library.base import LibraryBackend


class CKBackend(LibraryBackend):
    """Backend for Composable Kernel (CK).

    CK is header-only with compile-time instance selection.
    This backend provides discovery and summary — actual tuning
    requires compiling + benchmarking CK instances, which is
    handled at the kernel optimization level.
    """

    def __init__(self, include_path: Path | None = None):
        self.include_path = include_path or CK_INCLUDE

    @property
    def name(self) -> str:
        return "ck"

    def find_solutions(self, problem: str) -> dict[str, Any]:
        """CK doesn't have runtime solutions — report available instances."""
        if not self.include_path or not self.include_path.is_dir():
            return {"library": self.name, "status": "error", "error": "CK headers not found"}

        # List available instance headers
        instances_dir = self.include_path / "tensor_operation" / "gpu" / "device" / "impl"
        if not instances_dir.is_dir():
            instances_dir = self.include_path

        headers = sorted(instances_dir.glob("*.hpp"))

        solutions = [
            {"name": h.stem, "path": str(h), "status": "compile-time"}
            for h in headers[:50]  # cap for display
        ]

        return {
            "library": self.name,
            "problem": problem,
            "status": "ok",
            "note": "CK uses compile-time instance selection. Use 'autokit optimize kernel' for CK tuning.",
            "solutions": solutions,
        }

    def benchmark_solution(self, problem: str, solution_id: str | int, **kwargs) -> dict[str, Any]:
        return {
            "status": "not_supported",
            "error": "CK requires compile-time instance selection. Use kernel optimization.",
        }

    def benchmark_all(self, problem: str, **kwargs) -> dict[str, Any]:
        return self.find_solutions(problem)

    def get_summary(self) -> dict[str, Any]:
        if not self.include_path or not self.include_path.is_dir():
            return {"library": self.name, "status": "error", "error": "CK headers not found"}

        hpp_count = len(list(self.include_path.rglob("*.hpp")))

        return {
            "library": self.name,
            "path": str(self.include_path),
            "status": "ok",
            "header_files": hpp_count,
            "note": "Header-only library — compile-time tuning",
            "solutions": [],
        }

    def get_coverage(self) -> dict[str, Any]:
        return self.get_summary()
