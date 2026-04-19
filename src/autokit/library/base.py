"""Abstract base class for library optimization backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LibraryBackend(ABC):
    """Base class for ROCm library optimization backends.

    Each backend knows how to:
    - Find existing solutions/configs for a problem size
    - Benchmark a solution
    - Return results in a standard format
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Library name (e.g., 'rocblas', 'hipblaslt')."""

    @abstractmethod
    def find_solutions(self, problem: str) -> dict[str, Any]:
        """Find available solutions for a problem specification."""

    @abstractmethod
    def benchmark_solution(self, problem: str, solution_id: str | int, **kwargs) -> dict[str, Any]:
        """Benchmark a single solution for a problem."""

    @abstractmethod
    def benchmark_all(self, problem: str, **kwargs) -> dict[str, Any]:
        """Benchmark all available solutions for a problem."""

    @abstractmethod
    def get_summary(self) -> dict[str, Any]:
        """Return a summary of the library's state."""

    @abstractmethod
    def get_coverage(self) -> dict[str, Any]:
        """Return solution coverage report."""

    def best_solution(self, problem: str, **kwargs) -> dict[str, Any]:
        """Find and benchmark all solutions, return the best."""
        results = self.benchmark_all(problem, **kwargs)
        solutions = results.get("solutions", [])
        if not solutions:
            return {"status": "no_solutions", "library": self.name}

        best = min(
            (s for s in solutions if s.get("time_us")),
            key=lambda s: s["time_us"],
            default=None,
        )
        return {
            "status": "ok",
            "library": self.name,
            "problem": problem,
            "best": best,
            "all_solutions": solutions,
        }
