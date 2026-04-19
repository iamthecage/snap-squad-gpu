"""Lightweight MCP-over-HTTP client for calling IntelliKit services.

When enterprise policy blocks Copilot CLI's --additional-mcp-config,
autokit calls MCP tools directly via HTTP POST (JSON-RPC 2.0) to the
persistent HTTP endpoints.

FastMCP's streamable-http transport requires:
  1. Initialize session (get mcp-session-id header)
  2. Send notifications/initialized
  3. Call tools with the session ID

This client handles the full session lifecycle transparently.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from autokit.agents.endpoints import ServiceEndpoint, load_endpoints

# Required headers for FastMCP streamable-http transport
MCP_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}

MCP_CLIENT_INFO = {
    "name": "autokit",
    "version": "0.1.0",
}


@dataclass
class MCPResponse:
    """Parsed response from an MCP tool call."""

    success: bool
    result: Any = None
    error: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPSession:
    """Active MCP session with a service."""

    service: str
    session_id: str
    url: str


class MCPClient:
    """HTTP client for calling MCP tools on IntelliKit services.

    Handles the full MCP streamable-http session lifecycle:
      1. Initialize session → get mcp-session-id
      2. Send initialized notification
      3. Call tools within the session

    Usage:
        client = MCPClient()
        resp = client.call("autokit-mcp", "system_info", {})
        if resp.success:
            print(resp.result)
    """

    def __init__(
        self,
        endpoints: dict[str, ServiceEndpoint] | None = None,
        timeout: float = 30.0,
    ):
        self.endpoints = endpoints or load_endpoints()
        self.timeout = timeout
        self._request_id = 0
        self._sessions: dict[str, MCPSession] = {}

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _post(
        self,
        url: str,
        payload: dict[str, Any],
        session_id: str | None = None,
        timeout: float | None = None,
    ) -> tuple[str, dict[str, str]]:
        """POST JSON-RPC to an MCP endpoint, return (body, response_headers)."""
        data = json.dumps(payload).encode("utf-8")
        headers = dict(MCP_HEADERS)
        if session_id:
            headers["Mcp-Session-Id"] = session_id

        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        resp = urllib.request.urlopen(req, timeout=timeout or self.timeout)

        # Extract response headers
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        body = resp.read().decode("utf-8")
        return body, resp_headers

    def _init_session(self, service: str) -> MCPSession | None:
        """Initialize an MCP session with a service."""
        ep = self.endpoints.get(service)
        if not ep:
            return None

        # Already have an active session
        if service in self._sessions:
            return self._sessions[service]

        try:
            # Step 1: Initialize
            payload = {
                "jsonrpc": "2.0",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": MCP_CLIENT_INFO,
                },
                "id": self._next_id(),
            }
            body, headers = self._post(ep.http_url, payload)
            session_id = headers.get("mcp-session-id", "")
            if not session_id:
                return None

            session = MCPSession(service=service, session_id=session_id, url=ep.http_url)

            # Step 2: Send initialized notification (no id, no response expected)
            notify = {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
            }
            self._post(ep.http_url, notify, session_id=session_id, timeout=5.0)

            self._sessions[service] = session
            return session

        except (urllib.error.URLError, OSError, TimeoutError):
            return None

    def call(
        self,
        service: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> MCPResponse:
        """Call an MCP tool on a service via HTTP POST.

        Handles session initialization automatically on first call.

        Args:
            service: Service name (e.g. 'autokit-mcp', 'metrix-mcp')
            tool_name: Tool name (e.g. 'system_info', 'disassemble_kernel')
            arguments: Tool arguments dict
            timeout: Override default timeout
        """
        ep = self.endpoints.get(service)
        if ep is None:
            return MCPResponse(
                success=False,
                error=f"Unknown service: {service}. Available: {list(self.endpoints.keys())}",
            )

        session = self._init_session(service)
        if session is None:
            return MCPResponse(
                success=False,
                error=f"Failed to initialize session with {service} at {ep.http_url}",
            )

        payload = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments or {},
            },
            "id": self._next_id(),
        }

        try:
            body, _ = self._post(
                session.url, payload, session_id=session.session_id, timeout=timeout
            )
            return _parse_mcp_response(body)

        except urllib.error.HTTPError as e:
            # Session may have expired — retry once
            if e.code in (400, 404):
                self._sessions.pop(service, None)
                session = self._init_session(service)
                if session:
                    try:
                        body, _ = self._post(
                            session.url, payload, session_id=session.session_id, timeout=timeout
                        )
                        return _parse_mcp_response(body)
                    except Exception:
                        pass
            return MCPResponse(
                success=False,
                error=f"HTTP {e.code}: {e.reason}",
                raw={"url": ep.http_url, "code": e.code},
            )
        except urllib.error.URLError as e:
            return MCPResponse(
                success=False,
                error=f"Connection failed: {e.reason} (is {service} running on {ep.http_url}?)",
            )
        except (OSError, TimeoutError) as e:
            return MCPResponse(
                success=False,
                error=f"Request failed: {e}",
            )

    def list_tools(self, service: str, timeout: float | None = None) -> MCPResponse:
        """List available tools on a service."""
        ep = self.endpoints.get(service)
        if ep is None:
            return MCPResponse(success=False, error=f"Unknown service: {service}")

        session = self._init_session(service)
        if session is None:
            return MCPResponse(
                success=False,
                error=f"Failed to initialize session with {service} at {ep.http_url}",
            )

        payload = {
            "jsonrpc": "2.0",
            "method": "tools/list",
            "id": self._next_id(),
        }

        try:
            body, _ = self._post(
                session.url, payload, session_id=session.session_id, timeout=timeout
            )
            return _parse_mcp_response(body)
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            return MCPResponse(success=False, error=str(e))

    def health_check(self) -> dict[str, bool]:
        """Check which services are reachable by attempting to initialize a session."""
        results = {}
        for name in self.endpoints:
            session = self._init_session(name)
            results[name] = session is not None
            # Clean up test sessions
            if session:
                self._sessions.pop(name, None)
        return results


def _parse_mcp_response(body: str) -> MCPResponse:
    """Parse MCP response — handles both SSE streams and direct JSON."""
    # FastMCP streamable-http returns SSE format: "data: {json}\n\n"
    # Try SSE format first (most common with streamable-http)
    for line in body.splitlines():
        if line.startswith("data: "):
            try:
                parsed = json.loads(line[6:])
                return _parse_jsonrpc(parsed)
            except json.JSONDecodeError:
                continue

    # Try direct JSON-RPC response
    try:
        parsed = json.loads(body)
        return _parse_jsonrpc(parsed)
    except json.JSONDecodeError:
        pass

    return MCPResponse(success=False, error=f"Could not parse response: {body[:200]}")


def _parse_jsonrpc(parsed: dict[str, Any]) -> MCPResponse:
    """Parse a JSON-RPC 2.0 response object."""
    if "result" in parsed:
        content = parsed["result"]
        # MCP tool results are in content[].text
        if isinstance(content, dict) and "content" in content:
            texts = []
            for item in content["content"]:
                if isinstance(item, dict) and item.get("type") == "text":
                    try:
                        texts.append(json.loads(item["text"]))
                    except (json.JSONDecodeError, TypeError):
                        texts.append(item["text"])
            return MCPResponse(
                success=True,
                result=texts[0] if len(texts) == 1 else texts,
                raw=parsed,
            )
        return MCPResponse(success=True, result=content, raw=parsed)
    if "error" in parsed:
        err = parsed["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        return MCPResponse(success=False, error=msg, raw=parsed)
    return MCPResponse(success=False, error=f"Unexpected response: {parsed}")
