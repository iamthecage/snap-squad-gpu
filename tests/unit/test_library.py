"""Unit tests for library backends."""

from __future__ import annotations

import tempfile
from pathlib import Path

from autokit.library.aiter import AITERBackend, _parse_aiter_problem, _read_aiter_csv
from autokit.library.ck import CKBackend
from autokit.library.rocblas import _parse_bench_csv, _parse_rocblas_problem


def test_parse_rocblas_problem_full():
    args = _parse_rocblas_problem("-f gemm -m 4096 -n 4096 -k 4096 --a_type f16")
    assert args == ["-f", "gemm", "-m", "4096", "-n", "4096", "-k", "4096", "--a_type", "f16"]


def test_parse_rocblas_problem_shorthand():
    args = _parse_rocblas_problem("gemm -m 1024 -n 2048 -k 512")
    assert args[0] == "-f"
    assert args[1] == "gemm"


def test_parse_rocblas_problem_empty():
    assert _parse_rocblas_problem("") is None


def test_parse_bench_csv():
    csv_output = """N,transA,transB,M,N,K,alpha,lda,beta,ldb,ldc,rocblas-Gflops,rocblas-us
1,N,N,4096,4096,4096,1.0,4096,0.0,4096,4096,1234.5,111.2
"""
    results = _parse_bench_csv(csv_output)
    assert len(results) == 1
    assert results[0]["time_us"] == 111.2
    assert results[0]["tflops"] == 1234.5 / 1000.0


def test_parse_aiter_problem_named():
    params = _parse_aiter_problem("--op a8w8_gemm --m 1024 --n 8192 --k 4096")
    assert params["op"] == "a8w8_gemm"
    assert params["m"] == 1024
    assert params["n"] == 8192


def test_parse_aiter_problem_positional():
    params = _parse_aiter_problem("a8w8_gemm 1024 8192 4096")
    assert params["op"] == "a8w8_gemm"
    assert params["m"] == 1024


def test_read_aiter_csv():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("cu_num,M,N,K,q_dtype_w,kernelId,splitK,us,kernelName,tflops,bw,errRatio\n")
        f.write("120,1024,8192,4096,fp16,42,1,55.3,a8w8_kernel,12.5,100.0,0.001\n")
        f.flush()

        rows = _read_aiter_csv(Path(f.name))
        assert len(rows) == 1
        assert rows[0]["M"] == "1024"
        assert rows[0]["kernelId"] == "42"


def test_ck_backend_summary():
    """CK backend should work even without CK installed (graceful)."""
    backend = CKBackend(include_path=Path("/nonexistent"))
    summary = backend.get_summary()
    assert summary["status"] == "error"


def test_aiter_backend_no_configs():
    """AITER backend handles missing configs gracefully."""
    backend = AITERBackend(configs_path=Path("/nonexistent"))
    summary = backend.get_summary()
    assert summary["status"] == "error"
