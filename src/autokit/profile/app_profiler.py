"""Profile GPU applications using metrix."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def profile_application(
    command: str,
    top_k: int = 10,
    profile_type: str = "quick",
) -> dict[str, Any]:
    """Profile a GPU application and return a structured report.

    Uses metrix CLI under the hood. Falls back to time-only if the
    requested profile type has unsupported metrics for the current GPU.
    """
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = f.name

    # Build metrix command
    cmd = ["metrix", "profile"]
    if profile_type != "quick":
        cmd += ["--profile", profile_type]
    cmd += ["--top", str(top_k), "--output", out_path, command]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        # Retry with time-only if counters are unsupported
        if "Unknown metric" in result.stderr:
            cmd = [
                "metrix",
                "profile",
                "--time-only",
                "--top",
                str(top_k),
                "--output",
                out_path,
                command,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        return {
            "status": "error",
            "error": result.stderr.strip(),
            "device": {},
            "kernels": [],
        }

    # Parse metrix output
    try:
        with open(out_path) as f:
            raw = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return {"status": "error", "error": "Failed to parse metrix output", "kernels": []}
    finally:
        Path(out_path).unlink(missing_ok=True)

    return _parse_metrix_report(raw, top_k)


def _parse_metrix_report(raw: dict, top_k: int) -> dict[str, Any]:
    """Convert metrix JSON output to autokit's profile report format."""
    from autokit.config import detect_gpu

    gpu = detect_gpu()

    kernels: list[dict[str, Any]] = []
    total_time = 0.0

    for dispatch_key, data in raw.items():
        # Extract kernel name from dispatch key (format: "dispatch_N:kernel_name")
        parts = dispatch_key.split(":", 1)
        name = parts[1] if len(parts) > 1 else dispatch_key

        # Skip runtime fills
        if "fillBuffer" in name or "__amd_rocclr" in name:
            continue

        dur = data.get("duration_us", {})
        avg_us = dur.get("avg", 0.0)
        total_time += avg_us

        metrics = data.get("metrics", {})
        l2_hit = metrics.get("memory.l2_hit_rate", {}).get("avg")
        gpu_util = metrics.get("compute.gpu_utilization", {}).get("avg")

        kernel = {
            "name": name,
            "dispatch_key": dispatch_key,
            "time_us": avg_us,
            "time_min_us": dur.get("min", avg_us),
            "time_max_us": dur.get("max", avg_us),
            "metrics": {},
        }

        if l2_hit is not None:
            kernel["metrics"]["l2_hit_rate"] = l2_hit
        if gpu_util is not None:
            kernel["metrics"]["gpu_utilization"] = gpu_util

        kernels.append(kernel)

    # Sort by time, compute percentages, classify bottleneck
    kernels.sort(key=lambda k: k["time_us"], reverse=True)

    for k in kernels:
        k["pct_total"] = (k["time_us"] / total_time * 100) if total_time > 0 else 0.0
        k["bottleneck"] = _classify_bottleneck(k)

    return {
        "status": "ok",
        "device": {
            "name": gpu.name,
            "arch": gpu.arch,
            "compute_units": gpu.compute_units,
        },
        "total_time_us": total_time,
        "kernels": kernels[:top_k],
    }


def _classify_bottleneck(kernel: dict) -> str:
    """Classify kernel bottleneck based on available metrics.

    With limited counters (RDNA4 currently only has gpu_utilization and
    l2_hit_rate), we use heuristics. More precise classification will be
    possible as more metrix counters are added for gfx1201.
    """
    metrics = kernel.get("metrics", {})
    l2_hit = metrics.get("l2_hit_rate")

    # If we have very low L2 hit rate, likely memory-bound (streaming)
    if l2_hit is not None and l2_hit < 20.0:
        return "memory-bound"

    # Default to unknown when we lack sufficient counters
    return "unknown"
