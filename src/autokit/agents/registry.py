"""Backend registry — discover and select agent backends at runtime."""

from __future__ import annotations

from typing import Any

from autokit.agents.base import AgentBackend

_BACKENDS: dict[str, type[AgentBackend]] = {}


def register_backend(name: str, cls: type[AgentBackend]) -> None:
    """Register an agent backend by name."""
    _BACKENDS[name] = cls


def get_backend(name: str | None = None, **kwargs: Any) -> AgentBackend:
    """Get an agent backend instance.

    If name is None, returns the first available backend (preference order:
    copilot → acp → whatever else is registered).
    """
    _ensure_builtins_registered()

    if name:
        cls = _BACKENDS.get(name)
        if cls is None:
            available = ", ".join(_BACKENDS.keys())
            raise ValueError(f"Unknown backend '{name}'. Available: {available}")
        return cls(**kwargs)

    # Auto-detect: try backends in preference order
    preference = ["copilot", "acp"]
    for pref in preference:
        if pref in _BACKENDS:
            backend = _BACKENDS[pref](**kwargs)
            if backend.available():
                return backend

    # Fall back to first available
    for name, cls in _BACKENDS.items():
        backend = cls(**kwargs)
        if backend.available():
            return backend

    raise RuntimeError(
        "No agent backend available. Install GitHub Copilot CLI (gh copilot) "
        "or configure another backend."
    )


def list_backends() -> dict[str, bool]:
    """List registered backends and their availability."""
    _ensure_builtins_registered()
    result = {}
    for name, cls in _BACKENDS.items():
        try:
            backend = cls()
            result[name] = backend.available()
        except Exception:
            result[name] = False
    return result


def _ensure_builtins_registered():
    """Lazily register built-in backends."""
    if "copilot" not in _BACKENDS:
        from autokit.agents.copilot_backend import CopilotBackend

        register_backend("copilot", CopilotBackend)
    if "acp" not in _BACKENDS:
        from autokit.agents.acp_backend import ACPBackend

        register_backend("acp", ACPBackend)
