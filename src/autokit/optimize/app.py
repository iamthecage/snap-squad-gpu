"""Application-level optimization — profile → classify → optimize."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autokit.profile.app_profiler import profile_application


def optimize_application(
    command: str,
    top_k: int = 5,
    budget: int = 50,
    workspace: str = "workspace",
) -> dict[str, Any]:
    """Profile an application and optimize its hottest kernels.

    Steps:
    1. Profile the app with metrix
    2. Classify each hot kernel (library vs custom)
    3. For library kernels → optimize library config
    4. For custom kernels with source → extract + optimize
    5. Report overall speedup via Amdahl's law
    """
    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)

    # Step 1: Profile
    report = profile_application(command, top_k=top_k)

    if report.get("status") != "ok":
        return {
            "status": "error",
            "error": f"Profiling failed: {report.get('error', 'unknown')}",
        }

    kernels = report.get("kernels", [])
    if not kernels:
        return {"status": "error", "error": "No kernels found in profile"}

    total_time = report.get("total_time_us", 0)

    # Step 2: Classify and optimize each kernel
    results = []
    optimized_time = 0.0

    for kernel in kernels[:top_k]:
        name = kernel.get("name", "unknown")
        time_us = kernel.get("time_us", 0)
        classification = _classify_kernel(name)

        entry = {
            "name": name,
            "original_time_us": time_us,
            "classification": classification,
            "optimized_time_us": time_us,  # default: no change
            "action": "none",
        }

        if classification == "rocblas":
            entry["action"] = "library_sweep"
            entry["note"] = (
                "rocBLAS kernel — use 'autokit optimize library rocblas' for solution sweep"
            )
        elif classification == "hipblaslt":
            entry["action"] = "library_sweep"
            entry["note"] = "hipBLASLt kernel — use 'autokit optimize library hipblaslt'"
        elif classification == "triton":
            entry["action"] = "kernel_optimize"
            entry["note"] = "Triton kernel — use 'autokit optimize kernel' with source file"
        elif classification == "custom_hip":
            entry["action"] = "kernel_optimize"
            entry["note"] = "Custom HIP kernel — extract source with kerncap, then optimize"
        else:
            entry["action"] = "report_only"
            entry["note"] = "Runtime/system kernel — no direct optimization available"

        optimized_time += entry["optimized_time_us"]
        results.append(entry)

    # Amdahl's law: remaining (non-top-k) time is unchanged
    remaining_time = total_time - sum(k.get("time_us", 0) for k in kernels[:top_k])

    return {
        "status": "profiled",
        "command": command,
        "total_time_us": total_time,
        "optimizable_time_us": total_time - remaining_time,
        "baseline_us": total_time,
        "best_us": total_time,  # No optimization done yet
        "speedup": 1.0,
        "iterations": 0,
        "kernels": results,
        "next_steps": [
            f"Profiled {len(kernels)} kernels from '{command}'",
            f"Top {min(top_k, len(results))} kernels account for {(total_time - remaining_time) / total_time * 100:.1f}% of total time"
            if total_time > 0
            else "No timing data",
            "Run the suggested 'autokit optimize library/kernel' commands for each kernel",
        ],
    }


def _classify_kernel(name: str) -> str:
    """Classify a kernel by name to determine optimization strategy."""
    name_lower = name.lower()

    # rocBLAS / Tensile patterns
    if any(p in name_lower for p in ["tensile", "rocblas", "cijk_", "sgemm", "hgemm", "dgemm"]):
        return "rocblas"

    # hipBLASLt patterns
    if any(p in name_lower for p in ["hipblaslt", "hipblas_lt"]):
        return "hipblaslt"

    # Triton patterns
    if any(p in name_lower for p in ["triton", "_kernel_", "tt_"]):
        return "triton"

    # CK patterns
    if any(p in name_lower for p in ["composable_kernel", "ck_", "device_gemm"]):
        return "ck"

    # AITER patterns
    if any(p in name_lower for p in ["aiter", "a8w8", "w8a8"]):
        return "aiter"

    # flash-attention patterns
    if any(p in name_lower for p in ["flash_attn", "flash_fwd", "flash_bwd"]):
        return "flash_attn"

    # HIP runtime
    if any(p in name_lower for p in ["fillbuffer", "__amd_rocclr", "hip_"]):
        return "runtime"

    return "custom_hip"
