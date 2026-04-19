"""Optimization memory bank — cross-session learning persistence.

Inspired by KernelMem's optimization_tree.json genealogy and per-kernel
history tracking. Enables agents to learn from prior optimization
attempts across sessions.

Data lives in workspace/.autokit/ and persists across CLI/MCP invocations.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Variant:
    """A single kernel variant in the optimization tree."""

    variant_id: str
    kernel_name: str
    parent_id: str | None = None
    optimization: str = ""  # What was done
    agent: str = ""
    speedup: float | None = None
    correctness: bool = False
    kept: bool = False
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


class MemoryBank:
    """Per-workspace optimization memory for cross-session learning.

    Structure:
      workspace/.autokit/
        optimization_tree.json   — full genealogy of all variants
        journal.jsonl            — append-only experiment log
        kernels/
          <kernel_name>/
            baseline.json        — original ISA analysis
            best.json            — best-known variant
            history.json         — per-kernel optimization history
    """

    def __init__(self, workspace: str | Path = "."):
        self.workspace = Path(workspace)
        self.root = self.workspace / ".autokit"
        self.root.mkdir(parents=True, exist_ok=True)
        self._tree_path = self.root / "optimization_tree.json"
        self._journal_path = self.root / "journal.jsonl"

    # ── Optimization Tree ────────────────────────────────────────────

    def load_tree(self) -> dict[str, list[Variant]]:
        """Load the full optimization tree. Keyed by kernel name."""
        if not self._tree_path.exists():
            return {}
        try:
            with open(self._tree_path) as f:
                data = json.load(f)
            tree = {}
            for kernel, variants in data.items():
                tree[kernel] = [Variant(**v) if isinstance(v, dict) else v for v in variants]
            return tree
        except (json.JSONDecodeError, KeyError):
            return {}

    def save_tree(self, tree: dict[str, list[Variant]]) -> None:
        """Save the optimization tree."""
        data = {}
        for kernel, variants in tree.items():
            data[kernel] = [
                {
                    "variant_id": v.variant_id,
                    "kernel_name": v.kernel_name,
                    "parent_id": v.parent_id,
                    "optimization": v.optimization,
                    "agent": v.agent,
                    "speedup": v.speedup,
                    "correctness": v.correctness,
                    "kept": v.kept,
                    "timestamp": v.timestamp,
                    "metadata": v.metadata,
                }
                for v in variants
            ]
        with open(self._tree_path, "w") as f:
            json.dump(data, f, indent=2)

    def record_variant(
        self,
        kernel_name: str,
        optimization: str,
        agent: str = "",
        parent_id: str | None = None,
        speedup: float | None = None,
        correctness: bool = False,
        kept: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> Variant:
        """Record a new variant in the optimization tree."""
        tree = self.load_tree()
        kernel_variants = tree.get(kernel_name, [])

        variant_id = f"{kernel_name}-v{len(kernel_variants)}"
        variant = Variant(
            variant_id=variant_id,
            kernel_name=kernel_name,
            parent_id=parent_id,
            optimization=optimization,
            agent=agent,
            speedup=speedup,
            correctness=correctness,
            kept=kept,
            metadata=metadata or {},
        )

        kernel_variants.append(variant)
        tree[kernel_name] = kernel_variants
        self.save_tree(tree)

        # Also record in kernel-specific history
        self._record_kernel_history(kernel_name, variant)

        return variant

    def get_best_variant(self, kernel_name: str) -> Variant | None:
        """Get the best-performing variant for a kernel."""
        tree = self.load_tree()
        variants = tree.get(kernel_name, [])
        best = None
        for v in variants:
            if v.kept and v.correctness:
                if best is None or (v.speedup or 0) > (best.speedup or 0):
                    best = v
        return best

    def get_kernel_summary(self, kernel_name: str) -> dict[str, Any]:
        """Get a summary of all optimization attempts for a kernel."""
        tree = self.load_tree()
        variants = tree.get(kernel_name, [])
        return {
            "kernel_name": kernel_name,
            "total_variants": len(variants),
            "kept": sum(1 for v in variants if v.kept),
            "reverted": sum(1 for v in variants if not v.kept),
            "best_speedup": max(
                (v.speedup for v in variants if v.speedup is not None),
                default=None,
            ),
            "agents_used": list({v.agent for v in variants if v.agent}),
            "optimizations_tried": [v.optimization for v in variants],
        }

    # ── Journal ──────────────────────────────────────────────────────

    def append_journal(self, entry: dict[str, Any]) -> None:
        """Append an entry to the JSONL journal."""
        entry.setdefault("timestamp", time.time())
        with open(self._journal_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def read_journal(self, last_n: int | None = None) -> list[dict[str, Any]]:
        """Read journal entries."""
        if not self._journal_path.exists():
            return []
        entries = []
        with open(self._journal_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if last_n:
            entries = entries[-last_n:]
        return entries

    # ── Per-Kernel History ───────────────────────────────────────────

    def _kernel_dir(self, kernel_name: str) -> Path:
        safe_name = kernel_name.replace("/", "_").replace("\\", "_")
        d = self.root / "kernels" / safe_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_baseline(self, kernel_name: str, analysis: dict[str, Any]) -> None:
        """Save baseline ISA analysis for a kernel."""
        path = self._kernel_dir(kernel_name) / "baseline.json"
        with open(path, "w") as f:
            json.dump(analysis, f, indent=2)

    def load_baseline(self, kernel_name: str) -> dict[str, Any] | None:
        """Load baseline ISA analysis."""
        path = self._kernel_dir(kernel_name) / "baseline.json"
        if not path.exists():
            return None
        try:
            with open(path) as f:
                return json.load(f)
        except json.JSONDecodeError:
            return None

    def _record_kernel_history(self, kernel_name: str, variant: Variant) -> None:
        """Append to per-kernel history."""
        path = self._kernel_dir(kernel_name) / "history.json"
        history = []
        if path.exists():
            try:
                with open(path) as f:
                    history = json.load(f)
            except (json.JSONDecodeError, KeyError):
                history = []

        history.append(
            {
                "variant_id": variant.variant_id,
                "optimization": variant.optimization,
                "agent": variant.agent,
                "speedup": variant.speedup,
                "correctness": variant.correctness,
                "kept": variant.kept,
                "timestamp": variant.timestamp,
            }
        )

        with open(path, "w") as f:
            json.dump(history, f, indent=2)

    # ── Context for Agents ───────────────────────────────────────────

    def build_context_for_agent(self, kernel_name: str) -> dict[str, Any]:
        """Build a context dict that can be injected into agent prompts.

        This gives agents access to prior optimization history so they
        can learn from what worked and what didn't.
        """
        baseline = self.load_baseline(kernel_name) or {}
        summary = self.get_kernel_summary(kernel_name)
        best = self.get_best_variant(kernel_name)

        context = {
            "kernel_name": kernel_name,
            "baseline_isa": baseline,
            "optimization_history": summary,
        }
        if best:
            context["best_variant"] = {
                "id": best.variant_id,
                "optimization": best.optimization,
                "speedup": best.speedup,
                "agent": best.agent,
            }

        return context
