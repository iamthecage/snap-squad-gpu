"""ACP backend — Agent Client Protocol for multi-turn agent sessions.

Uses the Agent Client Protocol (agentclientprotocol.com) for structured,
multi-turn conversations with agents. This enables:
  - Persistent sessions (Forge edit-bench loop)
  - Streaming output (real-time progress)
  - Granular tool permission control
  - Session resume

The ACP backend launches `copilot --acp --stdio` and communicates via
NDJSON on stdin/stdout following the JSON-RPC 2.0 spec.

Protocol reference: https://agentclientprotocol.com/protocol/overview
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from autokit.agents.base import AgentBackend, AgentConfig, AgentResult


class ACPBackend(AgentBackend):
    """Agent Client Protocol backend for multi-turn sessions."""

    name = "acp"

    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._session_id: str = ""
        self._msg_id: int = 0
        self._lock = threading.Lock()

    def available(self) -> bool:
        return shutil.which("copilot") is not None

    def supports_multi_turn(self) -> bool:
        return True

    def invoke(
        self,
        agent_name: str,
        prompt: str,
        config: AgentConfig | None = None,
    ) -> AgentResult:
        """Single-turn ACP invocation: start session, send prompt, close."""
        cfg = config or AgentConfig()

        if cfg.context:
            prompt = self.inject_metrics_context(prompt, cfg.context)

        try:
            self._start_process(cfg)
            self._initialize()
            self._create_session(cfg)
            result = self._send_prompt(agent_name, prompt, cfg)
            return result
        except Exception as e:
            return AgentResult(
                agent=agent_name,
                exit_code=1,
                backend=self.name,
                stderr=f"ACP error: {e}",
            )
        finally:
            self._stop_process()

    def invoke_multi(
        self,
        agent_name: str,
        prompts: list[str],
        config: AgentConfig | None = None,
    ) -> list[AgentResult]:
        """Multi-turn ACP invocation: persistent session across prompts."""
        cfg = config or AgentConfig()
        results = []

        try:
            self._start_process(cfg)
            self._initialize()
            self._create_session(cfg)

            for prompt in prompts:
                if cfg.context:
                    prompt = self.inject_metrics_context(prompt, cfg.context)
                result = self._send_prompt(agent_name, prompt, cfg)
                results.append(result)

                if not result.success:
                    break
        except Exception as e:
            results.append(
                AgentResult(
                    agent=agent_name,
                    exit_code=1,
                    backend=self.name,
                    stderr=f"ACP multi-turn error: {e}",
                )
            )
        finally:
            self._stop_process()

        return results

    # ── ACP Protocol Implementation ─────────────────────────────────────

    def _start_process(self, cfg: AgentConfig) -> None:
        """Launch copilot --acp --stdio subprocess."""
        cmd = ["copilot", "--acp", "--stdio"]
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(cfg.cwd) if cfg.cwd else None,
        )
        self._msg_id = 0

    def _stop_process(self) -> None:
        if self._process:
            try:
                self._process.stdin.close()
                self._process.wait(timeout=10)
            except Exception:
                self._process.kill()
            self._process = None
            self._session_id = ""

    def _send_rpc(self, method: str, params: dict | None = None) -> dict:
        """Send a JSON-RPC request and wait for the response."""
        with self._lock:
            self._msg_id += 1
            msg_id = self._msg_id

        request = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": method,
        }
        if params:
            request["params"] = params

        self._write(request)
        return self._read_response(msg_id)

    def _send_notification(self, method: str, params: dict | None = None) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        notification = {"jsonrpc": "2.0", "method": method}
        if params:
            notification["params"] = params
        self._write(notification)

    def _write(self, msg: dict) -> None:
        line = json.dumps(msg) + "\n"
        self._process.stdin.write(line)
        self._process.stdin.flush()

    def _read_response(self, expected_id: int, timeout: float = 300) -> dict:
        """Read lines until we get the response matching expected_id.

        Collects session/update notifications along the way.
        """
        updates: list[dict] = []

        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self._process.stdout.readline()
            if not line:
                break

            line = line.strip()
            if not line:
                continue

            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Is this the response we're waiting for?
            if msg.get("id") == expected_id:
                msg["_updates"] = updates
                return msg

            # It's a notification (no id) — collect it
            if "method" in msg and "id" not in msg:
                updates.append(msg)

        return {
            "error": {"code": -1, "message": "Timeout waiting for response"},
            "_updates": updates,
        }

    def _initialize(self) -> dict:
        """ACP initialize handshake."""
        return self._send_rpc(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": True, "writeTextFile": True},
                    "terminal": True,
                },
                "clientInfo": {
                    "name": "autokit",
                    "title": "autokit GPU Kernel Optimizer",
                    "version": "0.1.0",
                },
            },
        )

    def _create_session(self, cfg: AgentConfig) -> None:
        """ACP session/new — create a session with MCP servers."""
        mcp_servers = []
        base_config = self.build_mcp_config()
        for name, srv in base_config.get("mcpServers", {}).items():
            mcp_servers.append(
                {
                    "name": name,
                    "command": srv.get("command", ""),
                    "args": srv.get("args", []),
                    "env": [{"name": k, "value": v} for k, v in srv.get("env", {}).items()],
                }
            )
        for srv in cfg.mcp_servers:
            mcp_servers.append(srv)

        cwd = str(cfg.cwd) if cfg.cwd else str(Path.cwd())

        result = self._send_rpc(
            "session/new",
            {
                "cwd": cwd,
                "mcpServers": mcp_servers,
            },
        )

        self._session_id = result.get("result", {}).get("sessionId", "")

    def _send_prompt(
        self,
        agent_name: str,
        prompt: str,
        cfg: AgentConfig,
    ) -> AgentResult:
        """ACP session/prompt — send a prompt and collect the response."""
        result = self._send_rpc(
            "session/prompt",
            {
                "sessionId": self._session_id,
                "prompt": [{"type": "text", "text": prompt}],
            },
        )

        # Collect text from updates
        output_items: list[dict[str, Any]] = []
        for update in result.get("_updates", []):
            params = update.get("params", {})
            upd = params.get("update", {})
            session_update = upd.get("sessionUpdate", "")

            if session_update == "agent_message_chunk":
                content = upd.get("content", {})
                if content.get("type") == "text":
                    output_items.append({"type": "text", "text": content["text"]})

            elif session_update in ("tool_call", "tool_call_update"):
                output_items.append(
                    {
                        "type": "tool_call",
                        "tool_call_id": upd.get("toolCallId", ""),
                        "status": upd.get("status", ""),
                        "title": upd.get("title", ""),
                    }
                )

        # Check stop reason
        resp = result.get("result", {})
        stop_reason = resp.get("stopReason", "unknown")
        exit_code = 0 if stop_reason == "end_turn" else 1

        error = result.get("error")
        stderr = ""
        if error:
            exit_code = 1
            stderr = error.get("message", str(error))

        return AgentResult(
            agent=agent_name,
            exit_code=exit_code,
            output=output_items,
            raw_text="\n".join(
                item.get("text", "") for item in output_items if item.get("type") == "text"
            ),
            stderr=stderr,
            backend=self.name,
            model_used=cfg.model or "",
            session_id=self._session_id,
        )
