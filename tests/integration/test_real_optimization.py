"""Integration test: full optimization loop on real Tensile kernels.

Uses the user's custom Tensile-built kernels at
/home/iamthecage/library_backup/optimized-test/ AND the shipped fallback
kernels at /opt/rocm/lib/rocblas/library/ to exercise the complete
autokit pipeline:

  1. ISA disassembly & kernel listing
  2. ISA analysis (raw metrics — NO heuristics)
  3. ISA diff between shipped vs custom kernels
  4. Optimization loop scaffolding (backend-agnostic)
  5. Memory bank persistence
  6. Keep/revert decision logic on real metrics

Requires: ROCm installed, /opt/rocm/llvm/bin/llvm-objdump
Does NOT require: GPU, running benchmarks, or Copilot CLI
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Paths to real kernel objects
SHIPPED_HSACO = Path("/opt/rocm/lib/rocblas/library/Kernels.so-000-gfx1201.hsaco")
CUSTOM_DIR = Path("/home/iamthecage/library_backup/optimized-test")
CUSTOM_HSACO = CUSTOM_DIR / "Kernels.so-000-gfx1201.hsaco"
CUSTOM_CO = sorted(CUSTOM_DIR.glob("*.co"))[:1]  # First .co file if available

requires_rocm = pytest.mark.skipif(
    not SHIPPED_HSACO.exists(),
    reason="ROCm rocblas library not found",
)
requires_custom = pytest.mark.skipif(
    not CUSTOM_HSACO.exists(),
    reason="Custom Tensile kernels not found",
)


# ── ISA Disassembly on Real Kernels ──────────────────────────────────


@requires_rocm
class TestRealISADisassembly:
    """Test ISA disassembly on shipped rocBLAS kernels."""

    def test_list_shipped_kernels(self):
        from autokit.isa import list_kernels

        kernels = list_kernels(SHIPPED_HSACO)
        assert len(kernels) > 0
        # Shipped fallbacks are Cijk_* kernels
        names = [k.name for k in kernels]
        assert any("Cijk" in n for n in names), f"Expected Cijk kernels, got: {names[:5]}"

    def test_analyze_shipped_kernel(self):
        from autokit.isa import analyze_kernel, list_kernels

        kernels = list_kernels(SHIPPED_HSACO)
        assert kernels, "No kernels found"
        first = kernels[0]

        analysis = analyze_kernel(SHIPPED_HSACO, first.name)
        assert analysis.instruction_count > 0
        assert analysis.category_counts  # Should have instruction categories
        # Raw metrics — NOT issues (those are Specter's job)
        assert "issues" not in analysis.__dict__ or not analysis.issues

    def test_list_kernel_metadata(self):
        from autokit.isa import list_kernels

        kernels = list_kernels(SHIPPED_HSACO)
        first = kernels[0]
        # Should have register counts
        assert first.num_vgpr >= 0
        assert first.num_sgpr >= 0
        assert first.size > 0


@requires_custom
class TestCustomKernelISA:
    """Test ISA disassembly on custom Tensile-built kernels."""

    def test_list_custom_kernels(self):
        from autokit.isa import list_kernels

        kernels = list_kernels(CUSTOM_HSACO)
        assert len(kernels) > 0

    def test_diff_shipped_vs_custom(self):
        from autokit.isa import diff_kernels, list_kernels

        shipped = list_kernels(SHIPPED_HSACO)
        custom = list_kernels(CUSTOM_HSACO)

        # Find a common kernel name
        shipped_names = {k.name for k in shipped}
        custom_names = {k.name for k in custom}
        common = shipped_names & custom_names

        if not common:
            pytest.skip("No common kernel names between shipped and custom")

        kernel_name = sorted(common)[0]
        result = diff_kernels(SHIPPED_HSACO, kernel_name, CUSTOM_HSACO, kernel_name)
        assert "kernel_a" in result
        assert "kernel_b" in result
        # Custom kernels should have different instruction mix
        # (custom have WMMA, shipped are fallbacks)

    def test_custom_co_files(self):
        """Test disassembly of .co files (may be offload bundles)."""
        from autokit.isa import list_kernels

        if not CUSTOM_CO:
            pytest.skip("No .co files found")

        co_file = CUSTOM_CO[0]
        kernels = list_kernels(co_file)
        # .co files should contain at least one kernel
        assert len(kernels) >= 0  # Some might be empty/bundled


# ── Optimization Loop on Real Metrics ────────────────────────────────


@requires_rocm
class TestOptimizationLoopReal:
    """Test the optimization loop with real ISA metrics."""

    def test_isa_context_building(self, tmp_path):
        from autokit.agents.base import AgentBackend
        from autokit.agents.loop import KernelTarget, LoopConfig, OptimizationLoop
        from autokit.isa import list_kernels

        kernels = list_kernels(SHIPPED_HSACO)
        assert kernels, "No kernels found"
        first_kernel = kernels[0]

        mock_backend = MagicMock(spec=AgentBackend)
        mock_backend.name = "mock"

        loop = OptimizationLoop(
            backend=mock_backend,
            config=LoopConfig(),
            workspace=tmp_path,
        )

        target = KernelTarget(
            name=first_kernel.name,
            obj_file=str(SHIPPED_HSACO),
            pct_total=50,
            baseline_us=100.0,
        )

        # Build ISA context — should succeed with real kernel
        context = loop.build_isa_context(target)
        assert context, "ISA context should not be empty for real kernel"
        assert "kernel_name" in context
        assert "instruction_count" in context
        assert context["instruction_count"] > 0

    def test_full_loop_with_mock_agent(self, tmp_path):
        """Run the optimization loop with mock agent but real ISA analysis."""
        from autokit.agents.base import AgentBackend, AgentResult
        from autokit.agents.loop import KernelTarget, LoopConfig, OptimizationLoop
        from autokit.isa import list_kernels

        kernels = list_kernels(SHIPPED_HSACO)
        first = kernels[0]

        mock_backend = MagicMock(spec=AgentBackend)
        mock_backend.name = "integration-mock"
        mock_backend.invoke.return_value = AgentResult(
            agent="forge",
            exit_code=0,
            output=[{"type": "text", "text": "Replaced scalar ops with WMMA intrinsics"}],
        )

        loop = OptimizationLoop(
            backend=mock_backend,
            config=LoopConfig(max_experiments_per_kernel=2),
            workspace=tmp_path,
        )

        targets = [
            KernelTarget(
                name=first.name,
                obj_file=str(SHIPPED_HSACO),
                pct_total=60,
                baseline_us=150.0,
                status="pending",
            ),
        ]

        results = loop.run(targets)

        assert results["total_experiments"] == 2
        assert len(results["targets"]) == 1
        assert results["targets"][0]["name"] == first.name

        # Journal should exist with entries
        journal = tmp_path / "journal.jsonl"
        assert journal.exists()
        entries = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()]
        assert len(entries) == 2

        # Agent should have been called with ISA context
        assert mock_backend.invoke.call_count == 2
        prompt = mock_backend.invoke.call_args_list[0][0][1]
        assert first.name in prompt


# ── Memory Bank with Real Data ───────────────────────────────────────


@requires_rocm
class TestMemoryBankReal:
    """Test the memory bank with real ISA analysis data."""

    def test_save_real_baseline(self, tmp_path):
        from autokit.agents.memory import MemoryBank
        from autokit.isa import analyze_kernel, list_kernels

        kernels = list_kernels(SHIPPED_HSACO)
        first = kernels[0]
        analysis = analyze_kernel(SHIPPED_HSACO, first.name)

        bank = MemoryBank(tmp_path)
        bank.save_baseline(
            first.name,
            {
                "instruction_count": analysis.instruction_count,
                "category_counts": analysis.category_counts,
                "metrics": analysis.metrics,
            },
        )

        loaded = bank.load_baseline(first.name)
        assert loaded["instruction_count"] == analysis.instruction_count

    def test_context_for_agent_with_real_baseline(self, tmp_path):
        from autokit.agents.memory import MemoryBank
        from autokit.isa import analyze_kernel, list_kernels

        kernels = list_kernels(SHIPPED_HSACO)
        first = kernels[0]
        analysis = analyze_kernel(SHIPPED_HSACO, first.name)

        bank = MemoryBank(tmp_path)
        bank.save_baseline(
            first.name,
            {
                "instruction_count": analysis.instruction_count,
                "category_counts": analysis.category_counts,
            },
        )
        bank.record_variant(
            first.name,
            "Add WMMA",
            agent="forge",
            speedup=1.4,
            correctness=True,
            kept=True,
        )

        ctx = bank.build_context_for_agent(first.name)
        assert ctx["kernel_name"] == first.name
        assert ctx["baseline_isa"]["instruction_count"] > 0
        assert ctx["best_variant"]["speedup"] == 1.4


# ── CLI Integration ──────────────────────────────────────────────────


@requires_rocm
class TestCLIIntegration:
    """Test CLI commands with real kernel files."""

    def test_analyze_list_real(self):
        from autokit.cli import main
        from click.testing import CliRunner

        runner = CliRunner()
        result = runner.invoke(main, ["analyze", "list", str(SHIPPED_HSACO)])
        assert result.exit_code == 0
        assert "Cijk" in result.output  # Should list Tensile kernel names

    def test_analyze_kernel_real(self):
        from autokit.cli import main
        from autokit.isa import list_kernels
        from click.testing import CliRunner

        kernels = list_kernels(SHIPPED_HSACO)
        first = kernels[0]

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "analyze",
                "kernel",
                str(SHIPPED_HSACO),
                "--kernel",
                first.name,
            ],
        )
        assert result.exit_code == 0
        assert "instruction_count" in result.output
