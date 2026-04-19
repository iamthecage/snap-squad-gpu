"""Unit tests for MCP server entry point."""

from __future__ import annotations

from unittest.mock import patch


def test_mcp_server_import():
    """MCP server module should be importable."""
    from autokit.mcp import server

    assert hasattr(server, "main")
    assert hasattr(server, "mcp")


def test_mcp_tools_registered():
    """All expected MCP tools should be registered."""
    import asyncio

    from autokit.mcp.server import mcp

    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    expected = {
        "system_info",
        "profile_app",
        "profile_library",
        "list_library_kernels",
        "disassemble_kernel",
        "list_kernels",
        "diff_kernels",
        "bench_rocblas",
        "bench_hipblaslt",
        "compile_hip",
        "tune_hipblaslt",
        "validate_kernel",
        "ab_compare",
        "record_variant",
        "get_optimization_status",
        "get_journal",
    }
    assert expected.issubset(tool_names), f"Missing tools: {expected - tool_names}"


def test_main_stdio_transport():
    """main() with stdio transport should call mcp.run(transport='stdio')."""
    from autokit.mcp.server import main, mcp

    with patch.object(mcp, "run") as mock_run, patch("sys.argv", ["autokit-mcp"]):
        main()
        mock_run.assert_called_once_with(transport="stdio")


def test_main_http_transport():
    """main() with http transport should call mcp.run(transport='streamable-http', ...)."""
    from autokit.mcp.server import main, mcp

    with (
        patch.object(mcp, "run") as mock_run,
        patch("sys.argv", ["autokit-mcp", "--transport", "http", "--port", "9999"]),
    ):
        main()
        mock_run.assert_called_once_with(
            transport="streamable-http",
            host="127.0.0.1",
            port=9999,
            path="/autokit",
        )
