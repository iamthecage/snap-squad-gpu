"""Unit tests for autokit.agents — backend-agnostic agent system."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from autokit.agents.base import AgentBackend, AgentConfig, AgentResult
from autokit.agents.copilot_backend import CopilotBackend
from autokit.agents.endpoints import (
    DEFAULT_ENDPOINTS,
    ServiceEndpoint,
    format_endpoints_for_prompt,
    load_endpoints,
)
from autokit.agents.loop import (
    KernelTarget,
    LoopConfig,
    OptimizationLoop,
)
from autokit.agents.mcp_client import MCPClient, _parse_mcp_response
from autokit.agents.memory import MemoryBank
from autokit.agents.registry import get_backend, list_backends, register_backend

# ── AgentResult ──────────────────────────────────────────────────────


class TestAgentResult:
    def test_success_property(self):
        r = AgentResult(agent="test", exit_code=0)
        assert r.success is True
        r2 = AgentResult(agent="test", exit_code=1)
        assert r2.success is False

    def test_response_text_from_output(self):
        r = AgentResult(
            agent="test",
            exit_code=0,
            output=[{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}],
        )
        assert r.response_text == "hello\nworld"

    def test_response_text_fallback_raw(self):
        r = AgentResult(agent="test", exit_code=0, raw_text="raw output")
        assert r.response_text == "raw output"

    def test_to_dict(self):
        r = AgentResult(agent="specter", exit_code=0, backend="copilot")
        d = r.to_dict()
        assert d["agent"] == "specter"
        assert d["backend"] == "copilot"
        assert d["success"] is True


# ── AgentConfig ──────────────────────────────────────────────────────


class TestAgentConfig:
    def test_defaults(self):
        c = AgentConfig()
        assert c.model is None
        assert c.timeout == 600
        assert c.max_turns is None
        assert c.mcp_servers == []
        assert c.context == {}

    def test_custom_values(self):
        c = AgentConfig(model="o3", timeout=120, budget=50)
        assert c.model == "o3"
        assert c.timeout == 120
        assert c.budget == 50


# ── Registry ─────────────────────────────────────────────────────────


class TestRegistry:
    def test_list_backends(self):
        backends = list_backends()
        assert "copilot" in backends
        assert "acp" in backends

    def test_get_backend_by_name(self):
        be = get_backend("copilot")
        assert isinstance(be, CopilotBackend)

    def test_get_backend_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            get_backend("nonexistent")

    def test_register_custom_backend(self):
        class FakeBackend(AgentBackend):
            name = "fake"

            def available(self):
                return True

            def invoke(self, *a, **kw):
                return AgentResult(agent="x", exit_code=0)

        register_backend("fake", FakeBackend)
        be = get_backend("fake")
        assert isinstance(be, FakeBackend)


# ── CopilotBackend ───────────────────────────────────────────────────


class TestCopilotBackend:
    def test_available(self):
        be = CopilotBackend()
        # Should succeed since copilot is installed
        assert isinstance(be.available(), bool)

    @patch("subprocess.run")
    def test_invoke_basic(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"type":"text","text":"analysis complete"}\n',
            stderr="",
        )
        be = CopilotBackend()
        result = be.invoke("specter", "Analyze the ISA")

        assert result.success
        assert result.agent == "specter"
        assert result.backend == "copilot"
        assert len(result.output) == 1

        # Check command construction
        cmd = mock_run.call_args[0][0]
        assert "copilot" in cmd
        assert "--agent" in cmd
        assert "specter" in cmd
        assert "--allow-all" in cmd

    @patch("subprocess.run")
    def test_invoke_with_model(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        be = CopilotBackend()
        be.invoke("forge", "Optimize", AgentConfig(model="claude-sonnet-4.6"))
        cmd = mock_run.call_args[0][0]
        assert "--model" in cmd
        assert "claude-sonnet-4.6" in cmd

    @patch("subprocess.run", side_effect=FileNotFoundError)
    def test_invoke_missing_binary(self, mock_run):
        be = CopilotBackend()
        result = be.invoke("recon", "Profile")
        assert not result.success
        assert result.exit_code == 127

    @patch("subprocess.run", side_effect=__import__("subprocess").TimeoutExpired("copilot", 5))
    def test_invoke_timeout(self, mock_run):
        be = CopilotBackend()
        result = be.invoke("forge", "Optimize", AgentConfig(timeout=5))
        assert not result.success
        assert result.exit_code == 124

    @patch("subprocess.run")
    def test_no_mcp_config_injection(self, mock_run):
        """Verify --additional-mcp-config is NOT used (enterprise policy blocks it)."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        be = CopilotBackend()
        be.invoke("recon", "Profile the app")
        cmd = mock_run.call_args[0][0]
        assert "--additional-mcp-config" not in cmd

    @patch("subprocess.run")
    def test_endpoint_context_injected(self, mock_run):
        """Verify tool endpoint URLs are injected into the prompt."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        be = CopilotBackend(inject_endpoints=True)
        be.invoke("specter", "Analyze ISA")
        prompt = mock_run.call_args[0][0][2]  # -p <prompt>
        assert "IntelliKit Tool Endpoints" in prompt
        assert "localhost:8001" in prompt

    @patch("subprocess.run")
    def test_endpoint_injection_disabled(self, mock_run):
        """Verify endpoint injection can be disabled."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        be = CopilotBackend(inject_endpoints=False)
        be.invoke("specter", "Analyze ISA")
        prompt = mock_run.call_args[0][0][2]
        assert "IntelliKit Tool Endpoints" not in prompt


# ── Endpoints ────────────────────────────────────────────────────────


class TestEndpoints:
    def test_default_endpoints_exist(self):
        assert "metrix-mcp" in DEFAULT_ENDPOINTS
        assert "kerncap-mcp" in DEFAULT_ENDPOINTS
        assert "autokit-mcp" in DEFAULT_ENDPOINTS
        assert len(DEFAULT_ENDPOINTS) == 10

    def test_endpoint_dataclass(self):
        ep = ServiceEndpoint(
            name="test-mcp",
            http_url="http://localhost:9999/test",
            cli_command="test-cli",
            description="Test service",
        )
        d = ep.to_dict()
        assert d["name"] == "test-mcp"
        assert d["url"] == "http://localhost:9999/test"
        assert d["cli"] == "test-cli"

    def test_endpoint_to_dict_no_cli(self):
        ep = ServiceEndpoint(name="test-mcp", http_url="http://localhost:9999")
        d = ep.to_dict()
        assert "cli" not in d

    def test_format_endpoints_for_prompt(self):
        text = format_endpoints_for_prompt(include_curl_examples=True)
        assert "IntelliKit Tool Endpoints" in text
        assert "curl" in text
        assert "localhost:8001" in text
        assert "autokit info" in text

    def test_format_endpoints_no_curl(self):
        text = format_endpoints_for_prompt(include_curl_examples=False)
        assert "IntelliKit Tool Endpoints" in text
        # No curl examples block (the word "curl" may appear in description text)
        assert "### Calling MCP tools via HTTP" not in text
        assert "autokit info" not in text  # CLI examples are part of the curl block

    def test_load_endpoints_defaults(self):
        eps = load_endpoints()
        assert "metrix-mcp" in eps
        assert eps["metrix-mcp"].http_url == "http://localhost:8001/metrix"

    def test_load_endpoints_env_override(self):
        import os

        env_key = "AUTOKIT_MCP_METRIX_MCP_URL"
        old = os.environ.get(env_key)
        try:
            os.environ[env_key] = "http://custom:9001/metrix"
            eps = load_endpoints()
            assert eps["metrix-mcp"].http_url == "http://custom:9001/metrix"
        finally:
            if old is not None:
                os.environ[env_key] = old
            else:
                os.environ.pop(env_key, None)

    def test_load_endpoints_file_override(self, tmp_path):
        config = {"metrix-mcp": "http://remote:5000/metrix"}
        cfg_file = tmp_path / "endpoints.json"
        cfg_file.write_text(json.dumps(config))
        eps = load_endpoints(override_file=str(cfg_file))
        assert eps["metrix-mcp"].http_url == "http://remote:5000/metrix"
        # CLI command should be preserved
        assert eps["metrix-mcp"].cli_command == "metrix"


# ── MCP Client ───────────────────────────────────────────────────────


class TestMCPClient:
    def test_unknown_service(self):
        client = MCPClient()
        resp = client.call("nonexistent-mcp", "tool_name")
        assert not resp.success
        assert "Unknown service" in resp.error

    def test_parse_jsonrpc_result(self):
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "result": {"content": [{"type": "text", "text": '{"gpu": "gfx1201"}'}]},
                "id": 1,
            }
        )
        resp = _parse_mcp_response(body)
        assert resp.success
        assert resp.result == {"gpu": "gfx1201"}

    def test_parse_jsonrpc_error(self):
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "error": {"code": -32601, "message": "Method not found"},
                "id": 1,
            }
        )
        resp = _parse_mcp_response(body)
        assert not resp.success
        assert "Method not found" in resp.error

    def test_parse_sse_response(self):
        body = 'data: {"jsonrpc":"2.0","result":{"tools":[]},"id":1}\n'
        resp = _parse_mcp_response(body)
        assert resp.success

    def test_parse_plain_text_result(self):
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "result": {"content": [{"type": "text", "text": "plain text response"}]},
                "id": 1,
            }
        )
        resp = _parse_mcp_response(body)
        assert resp.success
        assert resp.result == "plain text response"

    @patch("urllib.request.urlopen")
    def test_call_success(self, mock_urlopen):
        """Test successful tool call with mocked session init + call."""
        # Mock both the init response (with session ID) and the tool call response
        init_resp = MagicMock()
        init_resp.read.return_value = b'data: {"jsonrpc":"2.0","id":1,"result":{}}\n\n'
        init_resp.getheaders.return_value = [("mcp-session-id", "test-session")]

        notify_resp = MagicMock()
        notify_resp.read.return_value = b""
        notify_resp.getheaders.return_value = []

        call_resp = MagicMock()
        call_resp.read.return_value = (
            b'data: {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"{\\"arch\\": \\"gfx1201\\"}"}]}}\n\n'
        )
        call_resp.getheaders.return_value = []

        mock_urlopen.side_effect = [init_resp, notify_resp, call_resp]

        client = MCPClient()
        resp = client.call("autokit-mcp", "system_info")
        assert resp.success
        assert resp.result == {"arch": "gfx1201"}

    @patch("urllib.request.urlopen")
    def test_call_connection_refused(self, mock_urlopen):
        import urllib.error

        mock_urlopen.side_effect = urllib.error.URLError("Connection refused")
        client = MCPClient()
        resp = client.call("autokit-mcp", "system_info")
        assert not resp.success
        assert "Failed to initialize session" in resp.error


# ── OptimizationLoop ─────────────────────────────────────────────────


class TestOptimizationLoop:
    def _make_loop(self, tmp_path):
        mock_backend = MagicMock(spec=AgentBackend)
        mock_backend.name = "mock"
        mock_backend.invoke.return_value = AgentResult(
            agent="forge",
            exit_code=0,
            output=[{"type": "text", "text": "Applied optimization"}],
        )
        return OptimizationLoop(
            backend=mock_backend,
            config=LoopConfig(max_experiments_per_kernel=3),
            workspace=tmp_path,
        )

    def test_amdahl_speedup_no_improvement(self, tmp_path):
        loop = self._make_loop(tmp_path)
        loop.targets = [
            KernelTarget("k1", "test.hsaco", pct_total=50, baseline_us=100, best_us=100),
        ]
        assert loop.estimate_aggregate_speedup() == pytest.approx(1.0, abs=0.01)

    def test_amdahl_speedup_with_improvement(self, tmp_path):
        loop = self._make_loop(tmp_path)
        loop.targets = [
            KernelTarget("k1", "test.hsaco", pct_total=50, baseline_us=100, best_us=50),
        ]
        # 50% of time made 2x faster → Amdahl: 1/(1 - 0.5*(1-0.5)) = 1/0.75 ≈ 1.333
        assert loop.estimate_aggregate_speedup() == pytest.approx(1.333, abs=0.01)

    def test_next_kernel_priority(self, tmp_path):
        loop = self._make_loop(tmp_path)
        loop.targets = [
            KernelTarget("low", "a.hsaco", pct_total=10, status="pending"),
            KernelTarget("high", "b.hsaco", pct_total=60, status="pending"),
            KernelTarget("mid", "c.hsaco", pct_total=30, status="pending"),
        ]
        assert loop.next_kernel().name == "high"

    def test_next_kernel_skips_done(self, tmp_path):
        loop = self._make_loop(tmp_path)
        loop.targets = [
            KernelTarget("done1", "a.hsaco", pct_total=60, status="done"),
            KernelTarget("ready", "b.hsaco", pct_total=30, status="pending"),
        ]
        assert loop.next_kernel().name == "ready"

    def test_keep_revert_correctness_fail(self, tmp_path):
        loop = self._make_loop(tmp_path)
        target = KernelTarget("k1", "a.hsaco", baseline_us=100)
        assert loop.decide_keep_or_revert(target, 50.0, correctness=False) == "reverted"
        assert target.consecutive_reverts == 1

    def test_keep_revert_improvement(self, tmp_path):
        loop = self._make_loop(tmp_path)
        target = KernelTarget("k1", "a.hsaco", baseline_us=100)
        assert loop.decide_keep_or_revert(target, 90.0, correctness=True) == "kept"
        assert target.consecutive_reverts == 0
        assert target.best_us == 90.0

    def test_keep_revert_no_improvement(self, tmp_path):
        loop = self._make_loop(tmp_path)
        target = KernelTarget("k1", "a.hsaco", baseline_us=100)
        assert loop.decide_keep_or_revert(target, 100.0, correctness=True) == "reverted"
        assert target.consecutive_reverts == 1

    def test_move_on_consecutive_reverts(self, tmp_path):
        loop = self._make_loop(tmp_path)
        target = KernelTarget("k1", "a.hsaco", consecutive_reverts=5)
        assert loop._should_move_on(target) is True

    def test_move_on_speedup_threshold(self, tmp_path):
        loop = self._make_loop(tmp_path)
        target = KernelTarget("k1", "a.hsaco", baseline_us=100, best_us=40)
        assert loop._should_move_on(target) is True  # 2.5x > 2.0 threshold

    def test_run_records_journal(self, tmp_path):
        loop = self._make_loop(tmp_path)
        loop.targets = [
            KernelTarget("k1", "a.hsaco", pct_total=50, status="pending"),
        ]
        results = loop.run()
        assert results["total_experiments"] == 3  # max_experiments_per_kernel
        # Journal file should exist
        assert (tmp_path / "journal.jsonl").exists()


# ── MemoryBank ───────────────────────────────────────────────────────


class TestMemoryBank:
    def test_record_and_load_variant(self, tmp_path):
        bank = MemoryBank(tmp_path)
        v = bank.record_variant(
            "kernel_A",
            "Add WMMA intrinsics",
            agent="forge",
            speedup=1.5,
            correctness=True,
            kept=True,
        )
        assert v.variant_id == "kernel_A-v0"
        assert v.kernel_name == "kernel_A"

        tree = bank.load_tree()
        assert "kernel_A" in tree
        assert len(tree["kernel_A"]) == 1

    def test_get_best_variant(self, tmp_path):
        bank = MemoryBank(tmp_path)
        bank.record_variant("k", "opt1", speedup=1.2, correctness=True, kept=True)
        bank.record_variant("k", "opt2", speedup=1.8, correctness=True, kept=True)
        bank.record_variant("k", "opt3", speedup=2.5, correctness=False, kept=False)

        best = bank.get_best_variant("k")
        assert best is not None
        assert best.speedup == 1.8  # opt3 has higher speedup but failed correctness

    def test_journal(self, tmp_path):
        bank = MemoryBank(tmp_path)
        bank.append_journal({"event": "start", "kernel": "k1"})
        bank.append_journal({"event": "end", "kernel": "k1"})

        entries = bank.read_journal()
        assert len(entries) == 2
        assert entries[0]["event"] == "start"

        last = bank.read_journal(last_n=1)
        assert len(last) == 1
        assert last[0]["event"] == "end"

    def test_baseline_save_load(self, tmp_path):
        bank = MemoryBank(tmp_path)
        analysis = {"instruction_count": 500, "valu_pct": 45}
        bank.save_baseline("k1", analysis)

        loaded = bank.load_baseline("k1")
        assert loaded == analysis

    def test_build_context(self, tmp_path):
        bank = MemoryBank(tmp_path)
        bank.save_baseline("k1", {"instruction_count": 100})
        bank.record_variant("k1", "opt1", agent="forge", speedup=1.3, correctness=True, kept=True)

        ctx = bank.build_context_for_agent("k1")
        assert ctx["kernel_name"] == "k1"
        assert ctx["baseline_isa"]["instruction_count"] == 100
        assert ctx["best_variant"]["speedup"] == 1.3

    def test_kernel_summary(self, tmp_path):
        bank = MemoryBank(tmp_path)
        bank.record_variant("k1", "opt1", agent="forge", kept=True)
        bank.record_variant("k1", "opt2", agent="specter", kept=False)

        summary = bank.get_kernel_summary("k1")
        assert summary["total_variants"] == 2
        assert summary["kept"] == 1
        assert summary["reverted"] == 1
        assert set(summary["agents_used"]) == {"forge", "specter"}
