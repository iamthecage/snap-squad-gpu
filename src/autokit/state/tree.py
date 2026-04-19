"""Optimization tree — track variant genealogy and results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Variant:
    variant_id: str
    time_us: float
    parent_id: str | None = None
    description: str = ""
    speedup: float = 1.0


class OptimizationTree:
    """Tracks kernel optimization variants in a tree structure.

    Each variant has a parent (the variant it was derived from),
    a benchmark time, and optional metadata. The tree persists
    to a JSON file in the workspace directory.
    """

    def __init__(self, kernel_name: str, workspace: Path):
        self.kernel_name = kernel_name
        self.workspace = workspace
        self.variants: list[Variant] = []
        self._state_file = workspace / f"{kernel_name}_tree.json"
        self.load()

    def load(self):
        """Load tree state from disk."""
        if self._state_file.exists():
            try:
                data = json.loads(self._state_file.read_text())
                self.variants = [Variant(**v) for v in data.get("variants", [])]
            except (json.JSONDecodeError, TypeError):
                self.variants = []

    def save(self):
        """Persist tree state to disk."""
        self.workspace.mkdir(parents=True, exist_ok=True)
        data = {
            "kernel_name": self.kernel_name,
            "variants": [
                {
                    "variant_id": v.variant_id,
                    "time_us": v.time_us,
                    "parent_id": v.parent_id,
                    "description": v.description,
                    "speedup": v.speedup,
                }
                for v in self.variants
            ],
        }
        self._state_file.write_text(json.dumps(data, indent=2))

    def add_variant(
        self,
        variant_id: str,
        time_us: float,
        parent_id: str | None = None,
        description: str = "",
    ):
        """Add a new variant to the tree."""
        baseline_t = self.baseline_time()
        speedup = baseline_t / time_us if baseline_t and time_us > 0 else 1.0

        self.variants.append(
            Variant(
                variant_id=variant_id,
                time_us=time_us,
                parent_id=parent_id,
                description=description,
                speedup=speedup,
            )
        )
        self.save()

    def baseline_time(self) -> float | None:
        """Return the baseline (first variant) time."""
        for v in self.variants:
            if v.variant_id == "baseline":
                return v.time_us
        return self.variants[0].time_us if self.variants else None

    def best_time(self) -> float:
        """Return the best (lowest) time across all variants."""
        times = [v.time_us for v in self.variants if v.time_us > 0]
        return min(times) if times else 0.0

    def best_variant_id(self) -> str | None:
        """Return the variant_id of the best variant."""
        best = None
        best_time = float("inf")
        for v in self.variants:
            if 0 < v.time_us < best_time:
                best_time = v.time_us
                best = v.variant_id
        return best

    def variant_count(self) -> int:
        return len(self.variants)

    def to_dict(self) -> dict[str, Any]:
        """Return tree as a dict for JSON serialization."""
        return {
            "kernel_name": self.kernel_name,
            "variant_count": len(self.variants),
            "baseline_us": self.baseline_time(),
            "best_us": self.best_time(),
            "best_speedup": (
                self.baseline_time() / self.best_time()
                if self.baseline_time() and self.best_time() > 0
                else 1.0
            ),
            "variants": [
                {
                    "variant_id": v.variant_id,
                    "time_us": v.time_us,
                    "speedup": v.speedup,
                    "description": v.description,
                }
                for v in self.variants
            ],
        }


def load_state(workspace: str) -> dict[str, Any]:
    """Load all optimization trees from a workspace."""
    ws = Path(workspace)
    if not ws.is_dir():
        return {}

    trees = {}
    for f in ws.glob("*_tree.json"):
        try:
            data = json.loads(f.read_text())
            name = data.get("kernel_name", f.stem)
            trees[name] = data
        except (json.JSONDecodeError, TypeError):
            pass

    return trees
