"""Structured profile report output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report(report: dict[str, Any], path: str | Path) -> None:
    """Write a profile report to JSON."""
    with open(path, "w") as f:
        json.dump(report, f, indent=2)


def load_report(path: str | Path) -> dict[str, Any]:
    """Load a profile report from JSON."""
    with open(path) as f:
        return json.load(f)
