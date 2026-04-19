"""Base classes for agent backends — the contract all backends implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AgentResult:
    """Result from invoking an agent. Backend-agnostic."""

    agent: str
    exit_code: int
    output: list[dict[str, Any]] = field(default_factory=list)
    raw_text: str = ""
    stderr: str = ""
    # Metadata from the invocation
    backend: str = ""
    model_used: str = ""
    session_id: str = ""

    @property
    def success(self) -> bool:
        return self.exit_code == 0

    @property
    def response_text(self) -> str:
        """Extract the agent's text response from structured output."""
        texts = []
        for item in self.output:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or item.get("message")
                if text:
                    texts.append(str(text))
        return "\n".join(texts) if texts else self.raw_text

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "exit_code": self.exit_code,
            "success": self.success,
            "output": self.output,
            "raw_text": self.raw_text,
            "stderr": self.stderr,
            "backend": self.backend,
            "model_used": self.model_used,
            "session_id": self.session_id,
        }


@dataclass
class AgentConfig:
    """Configuration for an agent invocation. Backend-agnostic.

    Each backend interprets these fields according to its own capabilities.
    """

    model: str | None = None
    timeout: int = 600
    max_turns: int | None = None
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    extra_dirs: list[str] = field(default_factory=list)
    cwd: str | Path | None = None
    # Profiler-in-the-loop context (inspired by KernelMem)
    context: dict[str, Any] = field(default_factory=dict)
    # Budget control (inspired by acclaim)
    budget: int | None = None


class AgentBackend(ABC):
    """Abstract base for agent runtime backends.

    Concrete implementations:
      - CopilotBackend (copilot CLI subprocess)
      - ACPBackend (Agent Client Protocol, multi-turn)
      - (future) others
    """

    name: str = "base"

    @abstractmethod
    def available(self) -> bool:
        """Check whether this backend is usable in the current environment."""

    @abstractmethod
    def invoke(
        self,
        agent_name: str,
        prompt: str,
        config: AgentConfig | None = None,
    ) -> AgentResult:
        """Invoke an agent with a single prompt. Returns when the agent is done.

        This is the primary invocation mode — one prompt in, one result out.
        Suitable for most agent calls (Recon, Specter, Accord, Ledger).
        """

    def invoke_multi(
        self,
        agent_name: str,
        prompts: list[str],
        config: AgentConfig | None = None,
    ) -> list[AgentResult]:
        """Multi-turn invocation — send a sequence of prompts to a persistent session.

        Default implementation calls invoke() for each prompt independently.
        Backends with session support (ACP) override this for true multi-turn.
        """
        return [self.invoke(agent_name, p, config) for p in prompts]

    def supports_multi_turn(self) -> bool:
        """Whether this backend supports persistent multi-turn sessions."""
        return False

    def inject_metrics_context(
        self,
        prompt: str,
        metrics: dict[str, Any],
    ) -> str:
        """Inject profiler metrics into a prompt (KernelMem pattern).

        Agents make better decisions when they see hardware counter data
        directly in their prompt, not behind a tool call.
        """
        if not metrics:
            return prompt

        metrics_block = "## Hardware Profiler Metrics\n\n"
        for key, value in metrics.items():
            if isinstance(value, dict):
                metrics_block += f"### {key}\n"
                for k, v in value.items():
                    metrics_block += f"  {k}: {v}\n"
            else:
                metrics_block += f"  {key}: {value}\n"
        metrics_block += "\n"

        return f"{prompt}\n\n{metrics_block}"
