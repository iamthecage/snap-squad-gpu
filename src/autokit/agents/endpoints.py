"""MCP service endpoint configuration.

Since enterprise Copilot policies block --additional-mcp-config entirely
(both stdio AND http), agents cannot use MCP tools through the standard
Copilot CLI MCP integration.

Workaround: MCP servers run as persistent HTTP services on localhost.
Agents call them directly via curl/fetch from their shell tool.
autokit calls them programmatically via the mcp_client module.

This module defines the endpoint registry that maps service names
to their HTTP URLs and CLI command equivalents.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any


@dataclass
class ServiceEndpoint:
    """A single IntelliKit MCP service endpoint."""

    name: str
    http_url: str
    cli_command: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "url": self.http_url}
        if self.cli_command:
            d["cli"] = self.cli_command
        if self.description:
            d["description"] = self.description
        return d


# Default port assignments (match user's systemd service definitions)
# Ports 8001-8006 match existing deployment; 8007-8010 are new services
DEFAULT_ENDPOINTS: dict[str, ServiceEndpoint] = {
    "metrix-mcp": ServiceEndpoint(
        name="metrix-mcp",
        http_url="http://localhost:8001/metrix",
        cli_command="metrix",
        description="GPU hardware counter profiling (profile kernels, list devices)",
    ),
    "kerncap-mcp": ServiceEndpoint(
        name="kerncap-mcp",
        http_url="http://localhost:8002/kerncap",
        cli_command="kerncap",
        description="Kernel extraction and isolation (profile, extract, replay)",
    ),
    "hip-docs-mcp": ServiceEndpoint(
        name="hip-docs-mcp",
        http_url="http://localhost:8003/rocm_mcp/hip_docs",
        cli_command=None,
        description="HIP documentation search",
    ),
    "hip-compiler-mcp": ServiceEndpoint(
        name="hip-compiler-mcp",
        http_url="http://localhost:8004/rocm_mcp/hip_compiler",
        cli_command="hipcc",
        description="HIP source compilation",
    ),
    "rocminfo-mcp": ServiceEndpoint(
        name="rocminfo-mcp",
        http_url="http://localhost:8005/rocm_mcp/rocminfo",
        cli_command="rocminfo",
        description="ROCm system information",
    ),
    "uprof-profiler-mcp": ServiceEndpoint(
        name="uprof-profiler-mcp",
        http_url="http://localhost:8006/uprof_mcp",
        cli_command=None,
        description="AMD uProf CPU profiling",
    ),
    "linex-mcp": ServiceEndpoint(
        name="linex-mcp",
        http_url="http://localhost:8007/linex",
        cli_command=None,
        description="Source-line level SQTT profiling",
    ),
    "nexus-mcp": ServiceEndpoint(
        name="nexus-mcp",
        http_url="http://localhost:8008/nexus",
        cli_command=None,
        description="HSA packet interception and analysis",
    ),
    "accordo-mcp": ServiceEndpoint(
        name="accordo-mcp",
        http_url="http://localhost:8009/accordo",
        cli_command="accordo",
        description="Kernel correctness validation",
    ),
    "autokit-mcp": ServiceEndpoint(
        name="autokit-mcp",
        http_url="http://localhost:8010/autokit",
        cli_command="autokit",
        description="GPU kernel optimization orchestrator (ISA, bench, tune, validate)",
    ),
}


def load_endpoints(
    override_file: str | None = None,
) -> dict[str, ServiceEndpoint]:
    """Load service endpoints, with optional overrides from environment or config.

    Override precedence:
      1. AUTOKIT_MCP_<SERVICE>_URL environment variables (highest)
      2. override_file (JSON/YAML config)
      3. DEFAULT_ENDPOINTS (lowest)

    Environment variable format:
      AUTOKIT_MCP_METRIX_URL=http://custom-host:9001/metrix
      AUTOKIT_MCP_KERNCAP_URL=http://custom-host:9002/kerncap
    """
    endpoints = dict(DEFAULT_ENDPOINTS)

    if override_file:
        from pathlib import Path

        cfg_path = Path(override_file)
        if cfg_path.exists():
            with open(cfg_path) as f:
                overrides = json.load(f)
            for name, url in overrides.items():
                if name in endpoints:
                    endpoints[name] = ServiceEndpoint(
                        name=endpoints[name].name,
                        http_url=url,
                        cli_command=endpoints[name].cli_command,
                        description=endpoints[name].description,
                    )

    # Environment overrides
    for key, ep in list(endpoints.items()):
        env_key = f"AUTOKIT_MCP_{key.replace('-', '_').upper()}_URL"
        env_url = os.environ.get(env_key)
        if env_url:
            endpoints[key] = ServiceEndpoint(
                name=ep.name,
                http_url=env_url,
                cli_command=ep.cli_command,
                description=ep.description,
            )

    return endpoints


def check_endpoint_health(endpoint: ServiceEndpoint, timeout: float = 2.0) -> bool:
    """Check if an HTTP MCP endpoint is reachable via MCP initialize handshake."""
    import urllib.error
    import urllib.request

    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "autokit-healthcheck", "version": "0.1.0"},
            },
            "id": 0,
        }
    ).encode("utf-8")

    try:
        req = urllib.request.Request(
            endpoint.http_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=timeout)
        # If we get a 200 with mcp-session-id, the service is alive
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return "mcp-session-id" in headers
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def format_endpoints_for_prompt(
    endpoints: dict[str, ServiceEndpoint] | None = None,
    include_curl_examples: bool = True,
) -> str:
    """Format endpoint information for injection into agent prompts.

    This tells agents how to call IntelliKit tools via HTTP when
    MCP config injection is blocked by enterprise policy.
    """
    if endpoints is None:
        endpoints = DEFAULT_ENDPOINTS

    lines = [
        "## Available IntelliKit Tool Endpoints",
        "",
        "These tools are available as HTTP MCP servers. Call them using curl or shell commands.",
        "Enterprise policy blocks MCP config injection, so use HTTP POST directly.",
        "",
        "| Service | URL | CLI Alternative |",
        "|---------|-----|-----------------|",
    ]

    for ep in endpoints.values():
        cli = f"`{ep.cli_command}`" if ep.cli_command else "—"
        lines.append(f"| {ep.name} | `{ep.http_url}` | {cli} |")

    if include_curl_examples:
        lines.extend(
            [
                "",
                "### Calling MCP tools via HTTP",
                "",
                "```bash",
                "# Call a tool (JSON-RPC 2.0 over HTTP POST)",
                "curl -s -X POST http://localhost:8010/autokit \\",
                "  -H 'Content-Type: application/json' \\",
                '  -d \'{"jsonrpc":"2.0","method":"tools/call","params":{"name":"system_info","arguments":{}},"id":1}\'',
                "```",
                "",
                "### Preferred: Use CLI commands directly via shell",
                "",
                "```bash",
                "# These are faster and don't require HTTP servers to be running",
                "autokit info                    # System detection",
                "autokit analyze kernel file.hsaco -k KernelName",
                "autokit bench rocblas -f gemm_ex -m 4096 -n 4096 -k 4096",
                "metrix profile app ./my_app     # Profile with metrix",
                "kerncap profile -- ./my_app     # Kernel extraction",
                "```",
            ]
        )

    return "\n".join(lines)
