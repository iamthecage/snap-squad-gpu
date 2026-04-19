"""Agent invocation — backend-agnostic agent runtime abstraction.

autokit delegates reasoning to snap-squad agents (the brains) by invoking them
through a pluggable backend system. autokit itself is just the hands.

Backends:
  - CopilotBackend: GitHub Copilot CLI (first-class, default)
  - ACPBackend: Agent Client Protocol (stdio/TCP, multi-turn sessions)
  - (future) LiteLLMBackend, BedrockBackend, etc.

Tool access strategy (enterprise environments):
  Enterprise Copilot policies block --additional-mcp-config entirely.
  Instead, agents access IntelliKit tools via:
    1. Shell commands (autokit CLI, metrix, kerncap, etc.)
    2. HTTP POST to persistent MCP endpoints (curl to localhost:800x)
  The CopilotBackend injects endpoint URLs into agent prompts automatically.

Inspired by:
  - autokernel: filesystem+CLI contract, keep/revert, Amdahl scheduling
  - KernelMem: profiler-in-the-loop metrics injection, memory bank
  - acclaim: multi-level specialists, budget management, feedback loops
"""

from __future__ import annotations

from autokit.agents.base import AgentBackend, AgentConfig, AgentResult
from autokit.agents.registry import get_backend, list_backends, register_backend

__all__ = [
    "AgentBackend",
    "AgentConfig",
    "AgentResult",
    "get_backend",
    "list_backends",
    "register_backend",
]
