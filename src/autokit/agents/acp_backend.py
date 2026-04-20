"""ACP backend — Agent Client Protocol for multi-turn agent sessions.

Uses the Agent Client Protocol (agentclientprotocol.com) for structured,
multi-turn conversations with agents. This enables:
  - Persistent sessions (Forge edit-bench loop)
  - Streaming output (real-time progress)
  - Tool permission auto-granting
  - Session resume

The ACP backend launches `copilot --acp --stdio` and communicates via
NDJSON on stdin/stdout following the JSON-RPC 2.0 spec.

Protocol reference: https://agentclientprotocol.com/protocol/overview
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import threading
import uuid
from pathlib import Path
from typing import Any

from autokit.agents.base import AgentBackend, AgentConfig, AgentResult
from autokit.agents.copilot_backend import _find_copilot


class _Terminal:
    """Lightweight wrapper for a subprocess managed by terminal/* ACP methods."""

    def __init__(self, command: str, args: list[str], cwd: str | None, env: list[dict], output_limit: int | None):
        self.id = str(uuid.uuid4())
        full_cmd = [command] + args

        # Build environment
        proc_env = os.environ.copy()
        for ev in env:
            proc_env[ev["name"]] = ev["value"]

        self.process = subprocess.Popen(
            full_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=cwd,
            env=proc_env,
        )
        self.output_limit = output_limit
        self._output_buf: list[str] = []
        self._lock = threading.Lock()
        self._done = threading.Event()

        # Background reader thread
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        try:
            for line in self.process.stdout:
                with self._lock:
                    self._output_buf.append(line)
        finally:
            self._done.set()

    def get_output(self) -> tuple[str, bool]:
        """Return (output_text, truncated)."""
        with self._lock:
            text = "".join(self._output_buf)
        if self.output_limit and len(text.encode()) > self.output_limit:
            # Truncate from beginning
            encoded = text.encode()
            text = encoded[-self.output_limit:].decode(errors="replace")
            return text, True
        return text, False

    def exit_status(self) -> dict | None:
        rc = self.process.poll()
        if rc is None:
            return None
        return {"exitCode": rc, "signal": None}

    def wait(self, timeout: float = 300) -> dict:
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
        rc = self.process.poll()
        return {"exitCode": rc, "signal": None}

    def kill(self) -> None:
        try:
            self.process.kill()
        except ProcessLookupError:
            pass

    def release(self) -> None:
        self.kill()
        self.process.wait(timeout=5)


class ACPBackend(AgentBackend):
    """Agent Client Protocol backend for multi-turn sessions.

    Implements the ACP spec:
      1. initialize → negotiate protocol version + capabilities
      2. session/new → create session with cwd and MCP servers
      3. session/prompt → send user message, stream updates, handle
         permission requests, collect response
    """

    name = "acp"

    def __init__(self, verbose: bool = True):
        self._process: subprocess.Popen | None = None
        self._session_id: str = ""
        self._msg_id: int = 0
        self._lock = threading.Lock()
        self._verbose = verbose
        self._terminals: dict[str, _Terminal] = {}

    def available(self) -> bool:
        return _find_copilot() is not None

    def supports_multi_turn(self) -> bool:
        return True

    # ── Public API ───────────────────────────────────────────────────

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
            init_resp = self._initialize()
            if "error" in init_resp:
                raise RuntimeError(f"initialize failed: {init_resp['error']}")
            self._create_session(cfg)
            if not self._session_id:
                raise RuntimeError("session/new returned no sessionId")
            result = self._send_prompt(agent_name, prompt, cfg)
            return result
        except Exception as e:
            import traceback

            return AgentResult(
                agent=agent_name,
                exit_code=1,
                backend=self.name,
                stderr=f"ACP error: {e}\n{traceback.format_exc()}",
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

    # ── ACP Protocol Implementation ─────────────────────────────────

    def _start_process(self, cfg: AgentConfig) -> None:
        """Launch copilot --acp --stdio subprocess."""
        copilot_bin = _find_copilot()
        if not copilot_bin:
            raise RuntimeError(
                "copilot binary not found in PATH or "
                "~/.config/Code/User/globalStorage/github.copilot-chat/copilotCli/"
            )
        cmd = [copilot_bin, "--acp", "--stdio"]
        cwd = str(cfg.cwd) if cfg.cwd else None
        if cwd and not Path(cwd).is_dir():
            Path(cwd).mkdir(parents=True, exist_ok=True)

        self._log(f"Starting: {' '.join(cmd)}")
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
        )
        self._msg_id = 0

    def _stop_process(self) -> None:
        # Clean up any lingering terminals
        for term in self._terminals.values():
            try:
                term.release()
            except Exception:
                pass
        self._terminals.clear()

        if self._process:
            try:
                if self._process.stdin and not self._process.stdin.closed:
                    self._process.stdin.close()
                self._process.wait(timeout=10)
            except Exception:
                self._process.kill()
            self._process = None
            self._session_id = ""

    def _next_id(self) -> int:
        with self._lock:
            self._msg_id += 1
            return self._msg_id

    def _write(self, msg: dict) -> None:
        """Write a single NDJSON message to the agent's stdin."""
        line = json.dumps(msg, separators=(",", ":")) + "\n"
        self._process.stdin.write(line)
        self._process.stdin.flush()

    def _read_line(self, timeout: float = 300) -> dict | None:
        """Read one NDJSON line from stdout. Returns None on EOF/timeout."""
        import select

        # Use select for non-blocking read with timeout on Linux
        rlist, _, _ = select.select([self._process.stdout], [], [], timeout)
        if not rlist:
            return None

        line = self._process.stdout.readline()
        if not line:
            return None

        line = line.strip()
        if not line:
            return None

        try:
            return json.loads(line)
        except json.JSONDecodeError:
            self._log(f"  [warn] bad JSON: {line[:200]}")
            return None

    def _send_rpc(self, method: str, params: dict | None = None, timeout: int = 600) -> dict:
        """Send a JSON-RPC 2.0 request and wait for the matching response.

        While waiting, handles:
          - session/update notifications → streamed to console
          - session/request_permission requests → auto-allowed
          - other notifications → collected silently
        """
        msg_id = self._next_id()
        request: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": method,
        }
        if params:
            request["params"] = params

        self._log(f"  → {method} (id={msg_id})")
        self._write(request)

        deadline = time.monotonic() + timeout
        updates: list[dict] = []

        while time.monotonic() < deadline:
            msg = self._read_line(timeout=30)
            if msg is None:
                # Check if process died
                if self._process.poll() is not None:
                    stderr = self._process.stderr.read() if self._process.stderr else ""
                    return {
                        "error": {
                            "code": -1,
                            "message": f"Agent process exited ({self._process.returncode}): {stderr[:500]}",
                        },
                        "_updates": updates,
                    }
                continue

            # Case 1: This is the response to our request
            # A response has "id" matching ours AND ("result" or "error"), but NOT "method"
            if "id" in msg and msg["id"] == msg_id and "method" not in msg:
                msg["_updates"] = updates
                if "error" in msg:
                    self._log(f"  ← error: {msg['error']}")
                else:
                    self._log(f"  ← {method} response ok")
                return msg

            # Case 2: Agent sends a request TO US (has both "id" and "method")
            if "id" in msg and "method" in msg:
                self._handle_agent_request(msg)
                continue

            # Case 3: Notification from agent (no "id", has "method")
            if "method" in msg and "id" not in msg:
                self._handle_notification(msg)
                updates.append(msg)
                continue

            # Case 4: Response to something else (shouldn't happen in single-threaded)
            self._log(f"  [warn] unexpected msg: {json.dumps(msg)[:200]}")

        return {
            "error": {"code": -1, "message": "Timeout waiting for response"},
            "_updates": updates,
        }

    def _handle_agent_request(self, msg: dict) -> None:
        """Handle JSON-RPC requests FROM the agent TO the client.

        The main one is session/request_permission — we auto-allow everything
        since autokit runs in autonomous mode.
        """
        method = msg.get("method", "")
        req_id = msg["id"]
        params = msg.get("params", {})

        if method == "session/request_permission":
            # Auto-allow: pick the first "allow" option, or the first option
            options = params.get("options", [])
            allow_option = next(
                (o for o in options if "allow" in o.get("kind", "")),
                options[0] if options else {"optionId": "allow-once"},
            )
            option_id = allow_option.get("optionId", "allow-once")

            tool_call = params.get("toolCall", {})
            title = tool_call.get("title", "unknown operation")
            self._log(f"  [permission] auto-allowing: {title}")

            self._write({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "outcome": {
                        "outcome": "selected",
                        "optionId": option_id,
                    }
                },
            })

        elif method == "fs/read_text_file":
            # Agent wants to read a file from our filesystem
            filepath = params.get("path", "")
            self._log(f"  [fs/read] {filepath}")
            try:
                p = Path(filepath)
                content = p.read_text()
                start_line = params.get("line")
                limit = params.get("limit")
                if start_line is not None:
                    lines = content.splitlines(keepends=True)
                    start_idx = max(0, start_line - 1)
                    if limit:
                        lines = lines[start_idx : start_idx + limit]
                    else:
                        lines = lines[start_idx:]
                    content = "".join(lines)
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": content},
                })
            except Exception as e:
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -1, "message": str(e)},
                })

        elif method == "fs/write_text_file":
            # Agent wants to write a file
            filepath = params.get("path", "")
            content = params.get("content", "")
            self._log(f"  [fs/write] {filepath}")
            try:
                p = Path(filepath)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {},
                })
            except Exception as e:
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -1, "message": str(e)},
                })

        elif method == "terminal/create":
            command = params.get("command", "")
            args = params.get("args", [])
            cwd = params.get("cwd")
            env = params.get("env", [])
            output_limit = params.get("outputByteLimit")
            self._log(f"  [terminal/create] {command} {' '.join(args[:3])}")
            try:
                term = _Terminal(command, args, cwd, env, output_limit)
                self._terminals[term.id] = term
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"terminalId": term.id},
                })
            except Exception as e:
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -1, "message": str(e)},
                })

        elif method == "terminal/output":
            tid = params.get("terminalId", "")
            term = self._terminals.get(tid)
            if not term:
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Terminal not found: {tid}"},
                })
            else:
                output, truncated = term.get_output()
                result: dict[str, Any] = {"output": output, "truncated": truncated}
                es = term.exit_status()
                if es is not None:
                    result["exitStatus"] = es
                self._write({"jsonrpc": "2.0", "id": req_id, "result": result})

        elif method == "terminal/wait_for_exit":
            tid = params.get("terminalId", "")
            term = self._terminals.get(tid)
            if not term:
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Terminal not found: {tid}"},
                })
            else:
                status = term.wait(timeout=300)
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": status,
                })

        elif method == "terminal/kill":
            tid = params.get("terminalId", "")
            term = self._terminals.get(tid)
            if not term:
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Terminal not found: {tid}"},
                })
            else:
                term.kill()
                self._write({"jsonrpc": "2.0", "id": req_id, "result": {}})

        elif method == "terminal/release":
            tid = params.get("terminalId", "")
            term = self._terminals.pop(tid, None)
            if not term:
                self._write({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Terminal not found: {tid}"},
                })
            else:
                term.release()
                self._write({"jsonrpc": "2.0", "id": req_id, "result": {}})

        else:
            # Unknown request — respond with error so agent doesn't hang
            self._log(f"  [warn] unhandled agent request: {method}")
            self._write({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not supported: {method}"},
            })

    def _handle_notification(self, msg: dict) -> None:
        """Handle session/update notifications — stream progress to console."""
        method = msg.get("method", "")
        if method != "session/update":
            return

        params = msg.get("params", {})
        update = params.get("update", {})
        session_update = update.get("sessionUpdate", "")

        if session_update == "agent_message_chunk":
            content = update.get("content", {})
            text = content.get("text", "")
            if text and self._verbose:
                # Stream text to stderr so it appears in real-time
                sys.stderr.write(text)
                sys.stderr.flush()

        elif session_update == "tool_call":
            title = update.get("title", "")
            status = update.get("status", "pending")
            kind = update.get("kind", "")
            self._log(f"  [tool] {title} ({kind}) — {status}")

        elif session_update == "tool_call_update":
            tool_id = update.get("toolCallId", "")
            status = update.get("status", "")
            title = update.get("title", "")
            if status in ("completed", "failed"):
                self._log(f"  [tool] {title or tool_id} — {status}")

        elif session_update == "plan":
            entries = update.get("entries", [])
            if entries:
                self._log("  [plan]")
                for entry in entries[:10]:
                    content = entry.get("content", "")
                    status = entry.get("status", "")
                    self._log(f"    • {content} [{status}]")

    # ── Protocol Steps ───────────────────────────────────────────────

    def _initialize(self) -> dict:
        """ACP initialize handshake (protocol v1)."""
        self._log("Initializing ACP connection...")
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
        """ACP session/new — create a session with cwd and optional MCP servers."""
        mcp_servers = list(cfg.mcp_servers)
        cwd = str(cfg.cwd) if cfg.cwd else str(Path.cwd())

        self._log(f"Creating session (cwd={cwd}, mcp_servers={len(mcp_servers)})...")
        result = self._send_rpc(
            "session/new",
            {
                "cwd": cwd,
                "mcpServers": mcp_servers,
            },
        )

        self._session_id = result.get("result", {}).get("sessionId", "")
        if self._session_id:
            self._log(f"Session created: {self._session_id[:20]}...")
        else:
            error = result.get("error", {})
            raise RuntimeError(f"session/new failed: {error}")

    def _send_prompt(
        self,
        agent_name: str,
        prompt: str,
        cfg: AgentConfig,
    ) -> AgentResult:
        """ACP session/prompt — send prompt, stream updates, return result.

        Handles the full prompt turn lifecycle:
          1. Send session/prompt
          2. Receive session/update notifications (streamed to console)
          3. Auto-respond to session/request_permission
          4. Handle fs/read_text_file and fs/write_text_file requests
          5. Collect final response with stopReason
        """
        self._log(f"Sending prompt to {agent_name}...")
        if self._verbose:
            sys.stderr.write("\n")  # blank line before agent output

        prompt_timeout = max(cfg.timeout, 600)  # At least 10 min for prompt turns
        result = self._send_rpc(
            "session/prompt",
            {
                "sessionId": self._session_id,
                "prompt": [{"type": "text", "text": prompt}],
            },
            timeout=prompt_timeout,
        )

        if self._verbose:
            sys.stderr.write("\n")  # blank line after agent output

        # Collect text and tool calls from streamed updates
        output_items: list[dict[str, Any]] = []
        for update_msg in result.get("_updates", []):
            params = update_msg.get("params", {})
            upd = params.get("update", {})
            session_update = upd.get("sessionUpdate", "")

            if session_update == "agent_message_chunk":
                content = upd.get("content", {})
                if content.get("type") == "text":
                    output_items.append({"type": "text", "text": content["text"]})

            elif session_update in ("tool_call", "tool_call_update"):
                output_items.append({
                    "type": "tool_call",
                    "tool_call_id": upd.get("toolCallId", ""),
                    "status": upd.get("status", ""),
                    "title": upd.get("title", ""),
                })

        # Parse stop reason
        resp = result.get("result", {}) or {}
        stop_reason = resp.get("stopReason", "unknown")
        exit_code = 0 if stop_reason in ("end_turn", "max_tokens", "max_turn_requests") else 1

        # Debug: dump raw result when stopReason is unexpected
        if stop_reason == "unknown":
            self._log(f"  [debug] raw result: {json.dumps(result.get('result'))[:500]}")
            self._log(f"  [debug] result keys: {list(result.keys())}")

        error = result.get("error")
        stderr = ""
        if error:
            exit_code = 1
            stderr = error.get("message", str(error))

        raw_text = "".join(
            item.get("text", "") for item in output_items if item.get("type") == "text"
        )

        # If we got text output, treat as success even if:
        #   - stopReason is unknown (copilot CLI may not set it)
        #   - we timed out (agent was actively producing output)
        if exit_code == 1 and raw_text:
            self._log(f"  [note] stopReason={stop_reason} but got {len(raw_text)} chars of text, treating as success")
            exit_code = 0
            stderr = ""  # Clear timeout/unknown errors since we have useful output

        self._log(f"Turn complete: stopReason={stop_reason}, {len(output_items)} items, {len(raw_text)} chars")
        if stop_reason not in ("end_turn",) and not raw_text:
            self._log(f"  [debug] result keys: {list(result.keys())}")
            self._log(f"  [debug] result.result: {json.dumps(resp)[:300]}")

        return AgentResult(
            agent=agent_name,
            exit_code=exit_code,
            output=output_items,
            raw_text=raw_text,
            stderr=stderr,
            backend=self.name,
            model_used=cfg.model or "",
            session_id=self._session_id,
        )

    # ── Logging ──────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        """Print diagnostic info to stderr (visible in real-time)."""
        if self._verbose:
            sys.stderr.write(f"[acp] {msg}\n")
            sys.stderr.flush()
