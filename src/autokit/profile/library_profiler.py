"""Profile library solution coverage for a problem size."""

from __future__ import annotations

from typing import Any


def profile_library_solutions(
    library_name: str,
    problem: str | None = None,
    coverage: bool = False,
) -> dict[str, Any]:
    """Check which solutions exist for a library and problem size."""
    if library_name == "rocblas":
        from autokit.library.rocblas import RocBLASBackend

        backend = RocBLASBackend()
    elif library_name == "hipblaslt":
        from autokit.library.hipblaslt import HipBLASLtBackend

        backend = HipBLASLtBackend()
    elif library_name == "aiter":
        from autokit.library.aiter import AITERBackend

        backend = AITERBackend()
    elif library_name == "ck":
        from autokit.library.ck import CKBackend

        backend = CKBackend()
    else:
        return {
            "library": library_name,
            "status": "error",
            "error": f"Unknown library: {library_name}",
        }

    if coverage:
        return backend.get_coverage()

    if problem:
        return backend.find_solutions(problem)

    return backend.get_summary()
