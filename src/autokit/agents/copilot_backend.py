"""Copilot CLI backend — invoke agents via `copilot -p` subprocess.

This is the default, first-class backend. It shells out to the GitHub
Copilot CLI for single-prompt, non-interactive agent invocations.

IMPORTANT: Enterprise Copilot policies block --additional-mcp-config entirely
(both stdio AND http transports). Instead of MCP config injection, we embed
tool endpoint URLs directly in the agent's prompt. Agents access tools via
shell commands (CLI) or curl to persistent HTTP MCP servers.

Flags reference (from docs.github.com/en/copilot/reference/copilot-cli-reference):
  -p PROMPT          Non-interactive prompt, exits after completion
  --agent NAME       Select custom agent
  --allow-all        All permissions (tools + paths + urls)
  --no-ask-user      Agent doesn't ask questions
  --output-format    json → JSONL output
  -s / --silent      Output only agent response
  --experimental     Enable autopilot mode
  --model MODEL      Override model
  --add-dir DIR      Allow extra directory access
  --max-autopilot-continues N    Limit continuation rounds
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

from autokit.agents.base import AgentBackend, AgentConfig, AgentResult

# Known snap-squad agent IDs
SQUAD_AGENTS = {
    "recon": "recon",
    "scalpel": "scalpel",
    "specter": "specter",
    "forge": "forge",
    "accord": "accord",
    "blueprint": "blueprint",
    "ledger": "ledger",
}


class CopilotBackend(AgentBackend):
    """GitHub Copilot CLI subprocess backend.

    Invokes snap-squad agents via `copilot -p` with full autonomy flags.
    Tool access is provided via:
      1. Shell commands (autokit CLI, metrix, kerncap, etc.) — always works
      2. HTTP endpoints (curl to localhost:800x) — for structured JSON responses
    MCP config injection is NOT used due to enterprise policy blocking.
    """

    name = "copilot"

    def __init__(self, inject_endpoints: bool = True):
        """Initialize the Copilot backend.

        Args:
            inject_endpoints: If True, append HTTP endpoint context to prompts
                so agents know how to reach IntelliKit MCP services.
        """
        self._inject_endpoints = inject_endpoints

    def available(self) -> bool:
        return shutil.which("copilot") is not None

    def invoke(
        self,
        agent_name: str,
        prompt: str,
        config: AgentConfig | None = None,
    ) -> AgentResult:
        cfg = config or AgentConfig()

        # Inject profiler metrics into prompt if provided
        if cfg.context:
            prompt = self.inject_metrics_context(prompt, cfg.context)

        # Inject tool endpoint URLs so agents know how to reach services
        if self._inject_endpoints:
            prompt = self._inject_tool_endpoints(prompt)

        agent_id = SQUAD_AGENTS.get(agent_name, agent_name)

        cmd = [
            "copilot",
            "-p",
            prompt,
            "--agent",
            agent_id,
            "--allow-all",
            "--no-ask-user",
            "--output-format",
            "json",
            "--silent",
            "--experimental",
        ]

        if cfg.model:
            cmd.extend(["--model", cfg.model])

        # NOTE: --additional-mcp-config is intentionally NOT used.
        # Enterprise Copilot policies block it entirely (both stdio and http).
        # Agents access tools via shell commands and HTTP endpoints instead.

        for d in cfg.extra_dirs:
            cmd.extend(["--add-dir", str(d)])

        if cfg.max_turns is not None:
            cmd.extend(["--max-autopilot-continues", str(cfg.max_turns)])

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=cfg.timeout,
                cwd=str(cfg.cwd) if cfg.cwd else None,
            )
        except subprocess.TimeoutExpired:
            return AgentResult(
                agent=agent_name,
                exit_code=124,
                backend=self.name,
                stderr=f"Agent timed out after {cfg.timeout}s",
            )
        except FileNotFoundError:
            return AgentResult(
                agent=agent_name,
                exit_code=127,
                backend=self.name,
                stderr="copilot binary not found in PATH",
            )

        output_lines = _parse_jsonl(result.stdout)

        return AgentResult(
            agent=agent_name,
            exit_code=result.returncode,
            output=output_lines,
            raw_text=result.stdout.strip(),
            stderr=result.stderr if result.returncode != 0 else "",
            backend=self.name,
            model_used=cfg.model or "",
        )

    def _inject_tool_endpoints(self, prompt: str) -> str:
        """Append tool endpoint context to the prompt.

        Tells agents how to access IntelliKit tools via HTTP or CLI,
        since MCP config injection is blocked by enterprise policy.
        """
        from autokit.agents.endpoints import format_endpoints_for_prompt

        endpoint_context = format_endpoints_for_prompt(include_curl_examples=False)
        return f"{prompt}\n\n{endpoint_context}"


def _parse_jsonl(stdout: str) -> list[dict[str, Any]]:
    """Parse JSONL output from Copilot CLI."""
    lines: list[dict[str, Any]] = []
    for line in stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:
            lines.append({"type": "text", "text": line})
    return lines
