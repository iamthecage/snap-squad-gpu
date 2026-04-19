"""Unit tests for autokit CLI parsing."""

from __future__ import annotations

from autokit.cli import main
from click.testing import CliRunner

runner = CliRunner()


def test_cli_help():
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "GPU kernel optimization orchestrator" in result.output


def test_cli_info_help():
    result = runner.invoke(main, ["info", "--help"])
    assert result.exit_code == 0
    assert "detected system" in result.output.lower() or "configuration" in result.output.lower()


def test_cli_profile_help():
    result = runner.invoke(main, ["profile", "--help"])
    assert result.exit_code == 0
    assert "app" in result.output
    assert "library" in result.output


def test_cli_run_help():
    result = runner.invoke(main, ["run", "--help"])
    assert result.exit_code == 0
    assert "agent" in result.output.lower()


def test_cli_analyze_help():
    result = runner.invoke(main, ["analyze", "--help"])
    assert result.exit_code == 0
    assert "kernel" in result.output
    assert "list" in result.output
    assert "diff" in result.output


def test_cli_bench_help():
    result = runner.invoke(main, ["bench", "--help"])
    assert result.exit_code == 0
    assert "rocblas" in result.output
    assert "hipblaslt" in result.output


def test_cli_compile_help():
    result = runner.invoke(main, ["compile", "--help"])
    assert result.exit_code == 0
    assert "--arch" in result.output


def test_cli_tune_help():
    result = runner.invoke(main, ["tune", "--help"])
    assert result.exit_code == 0
    assert "hipblaslt" in result.output
    assert "tensile" in result.output


def test_cli_validate_help():
    result = runner.invoke(main, ["validate", "--help"])
    assert result.exit_code == 0


def test_cli_status_help():
    result = runner.invoke(main, ["status", "--help"])
    assert result.exit_code == 0


def test_profile_app_help():
    result = runner.invoke(main, ["profile", "app", "--help"])
    assert result.exit_code == 0
    assert "--top" in result.output


def test_profile_library_help():
    result = runner.invoke(main, ["profile", "library", "--help"])
    assert result.exit_code == 0
    assert "rocblas" in result.output


def test_analyze_kernel_help():
    result = runner.invoke(main, ["analyze", "kernel", "--help"])
    assert result.exit_code == 0
    assert "--kernel" in result.output


def test_analyze_diff_help():
    result = runner.invoke(main, ["analyze", "diff", "--help"])
    assert result.exit_code == 0
    assert "--kernel" in result.output


def test_bench_rocblas_help():
    result = runner.invoke(main, ["bench", "rocblas", "--help"])
    assert result.exit_code == 0


def test_bench_hipblaslt_help():
    result = runner.invoke(main, ["bench", "hipblaslt", "--help"])
    assert result.exit_code == 0
