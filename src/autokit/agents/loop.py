"""Optimization loop — the core edit→bench→verify cycle.

Borrows the best patterns from:
  - autokernel: keep/revert simplicity, Amdahl-based kernel scheduling
  - KernelMem: profiler-in-the-loop metrics injection, memory bank
  - acclaim: budget management, feedback loops, multi-level specialists

autokit's loop is agent-agnostic — it orchestrates the cycle and delegates
all optimization reasoning to whatever agents are available via the backend.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autokit.agents.base import AgentBackend, AgentConfig


@dataclass
class KernelTarget:
    """A kernel targeted for optimization."""

    name: str
    obj_file: str
    pct_total: float = 0.0  # % of total GPU time from profiling
    baseline_us: float | None = None
    best_us: float | None = None
    best_variant: str = "baseline"
    experiments: int = 0
    consecutive_reverts: int = 0
    status: str = "pending"  # pending, active, done, skipped


@dataclass
class LoopConfig:
    """Configuration for the optimization loop."""

    max_experiments_per_kernel: int = 20
    max_consecutive_reverts: int = 5
    speedup_threshold: float = 2.0
    timeout_per_kernel_minutes: int = 120
    pct_peak_threshold: float = 90.0
    # Budget: total agent invocations across all kernels
    total_budget: int | None = None
    # Feedback: inject ISA metrics into agent prompts
    inject_metrics: bool = True


@dataclass
class ExperimentRecord:
    """Record of a single optimization experiment."""

    kernel: str
    experiment_id: int
    agent: str
    hypothesis: str = ""
    status: str = ""  # kept, reverted, crashed, timeout
    baseline_us: float | None = None
    result_us: float | None = None
    speedup: float | None = None
    correctness: bool = False
    timestamp: float = field(default_factory=time.time)


class OptimizationLoop:
    """The optimization loop orchestrator.

    This is the heart of autokit — it runs the profile→analyze→optimize→
    bench→verify cycle, delegating all reasoning to agents.

    Flow:
      1. Profile → rank kernels by GPU time (Recon agent)
      2. For each kernel (Amdahl priority):
         a. Analyze ISA → get raw metrics (autokit.isa)
         b. Send metrics to agent (Specter) → get optimization strategy
         c. Apply optimization (Forge agent) → get modified kernel
         d. Benchmark (autokit.bench) → get timing
         e. Validate correctness (Accord agent via autokit.validate)
         f. Keep/Revert decision (strict rules, not agent's choice)
         g. Record result (Ledger)
         h. Check move-on criteria (Amdahl)
      3. Report aggregate speedup
    """

    def __init__(
        self,
        backend: AgentBackend,
        config: LoopConfig | None = None,
        workspace: str | Path = "workspace",
    ):
        self.backend = backend
        self.config = config or LoopConfig()
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.targets: list[KernelTarget] = []
        self.history: list[ExperimentRecord] = []
        self._budget_used = 0

    # ── Amdahl Scheduling ────────────────────────────────────────────

    def estimate_aggregate_speedup(self) -> float:
        """Estimate end-to-end speedup via Amdahl's law.

        S = 1 / (1 - Σ (f_i * (1 - 1/s_i)))

        where f_i = fraction of total time for kernel i,
              s_i = speedup achieved for kernel i.
        """
        remaining = 1.0
        for t in self.targets:
            if t.baseline_us and t.best_us and t.best_us < t.baseline_us and t.pct_total > 0:
                frac = t.pct_total / 100.0
                speedup = t.baseline_us / t.best_us
                remaining -= frac * (1.0 - 1.0 / speedup)

        return 1.0 / max(remaining, 0.01)

    def next_kernel(self) -> KernelTarget | None:
        """Get the highest-priority kernel that still needs work.

        Priority = pct_total (highest fraction of GPU time first).
        Skips kernels that are done or have hit move-on criteria.
        """
        for t in sorted(self.targets, key=lambda x: x.pct_total, reverse=True):
            if t.status in ("pending", "active"):
                if not self._should_move_on(t):
                    return t
                t.status = "done"
        return None

    def _should_move_on(self, target: KernelTarget) -> bool:
        """Determine if we should stop optimizing a kernel.

        Four criteria (from autokernel, first match wins):
          1. Consecutive reverts exceeded → no progress possible
          2. Peak performance reached → diminishing returns
          3. Time budget exceeded → resource limit
          4. Speedup threshold reached → good enough
        """
        cfg = self.config

        # 1. Plateau: too many consecutive failures
        if target.consecutive_reverts >= cfg.max_consecutive_reverts:
            return True

        # 2. Experiment budget per kernel
        if target.experiments >= cfg.max_experiments_per_kernel:
            return True

        # 3. Speedup threshold
        if target.baseline_us and target.best_us:
            speedup = target.baseline_us / target.best_us
            if speedup >= cfg.speedup_threshold:
                return True

        # 4. Global budget
        if cfg.total_budget and self._budget_used >= cfg.total_budget:
            return True

        return False

    # ── Keep/Revert Decision ─────────────────────────────────────────

    def decide_keep_or_revert(
        self,
        target: KernelTarget,
        result_us: float | None,
        correctness: bool,
    ) -> str:
        """Strict keep/revert logic — NOT the agent's decision.

        Rules (from autokernel):
          - If correctness FAIL → always revert
          - If correctness PASS and throughput improved ≥1% → keep
          - If correctness PASS and throughput same or worse → revert
        """
        if not correctness:
            target.consecutive_reverts += 1
            return "reverted"

        if result_us is None or target.baseline_us is None:
            target.consecutive_reverts += 1
            return "reverted"

        improvement = (target.baseline_us - result_us) / target.baseline_us
        if improvement >= 0.01:  # ≥1% improvement
            target.consecutive_reverts = 0
            if target.best_us is None or result_us < target.best_us:
                target.best_us = result_us
                target.best_variant = f"exp-{target.experiments}"
            return "kept"
        target.consecutive_reverts += 1
        return "reverted"

    # ── ISA Context Building ─────────────────────────────────────────

    def build_isa_context(self, target: KernelTarget) -> dict[str, Any]:
        """Build ISA metrics context for profiler-in-the-loop injection.

        KernelMem pattern: inject hardware metrics directly into the agent
        prompt so it can reason about the actual instruction mix.
        """
        try:
            from autokit.isa import analyze_kernel

            analysis = analyze_kernel(Path(target.obj_file), target.name)
            return {
                "kernel_name": target.name,
                "instruction_count": analysis.instruction_count,
                "category_counts": analysis.category_counts,
                "metrics": analysis.metrics,
            }
        except Exception:
            return {}

    # ── Experiment Execution ─────────────────────────────────────────

    def run_experiment(
        self,
        target: KernelTarget,
        agent_name: str = "forge",
        hypothesis: str = "",
    ) -> ExperimentRecord:
        """Run a single optimization experiment on a kernel.

        This is one iteration of the edit→bench→verify cycle.
        The agent decides WHAT to optimize; autokit decides if the
        result is KEPT or REVERTED.
        """
        target.status = "active"
        target.experiments += 1
        self._budget_used += 1

        record = ExperimentRecord(
            kernel=target.name,
            experiment_id=target.experiments,
            agent=agent_name,
            hypothesis=hypothesis,
            baseline_us=target.baseline_us,
        )

        # Build context with ISA metrics (KernelMem profiler-in-the-loop)
        context = {}
        if self.config.inject_metrics:
            context = self.build_isa_context(target)

        # Add experiment history as feedback (acclaim feedback loop)
        kernel_history = [h for h in self.history if h.kernel == target.name]
        if kernel_history:
            context["recent_experiments"] = [
                {
                    "id": h.experiment_id,
                    "hypothesis": h.hypothesis,
                    "status": h.status,
                    "speedup": h.speedup,
                }
                for h in kernel_history[-5:]
            ]

        # Invoke the agent
        prompt = self._build_optimization_prompt(target, hypothesis, context)
        agent_config = AgentConfig(
            context=context,
            cwd=self.workspace,
        )

        result = self.backend.invoke(agent_name, prompt, agent_config)
        record.status = "agent_failed" if not result.success else "pending_bench"

        if not result.success:
            record.status = "crashed"
            target.consecutive_reverts += 1
            self.history.append(record)
            self._save_journal(record)
            return record

        # TODO: In full implementation, agent modifies kernel file,
        # we benchmark with autokit.bench, validate with autokit.validate.
        # For now, record the agent's response.
        record.status = "agent_responded"
        self.history.append(record)
        self._save_journal(record)
        return record

    # ── Full Loop ────────────────────────────────────────────────────

    def run(self, targets: list[KernelTarget] | None = None) -> dict[str, Any]:
        """Run the complete optimization loop across all kernel targets.

        Returns aggregate results including Amdahl speedup estimate.
        """
        if targets:
            self.targets = targets

        results = []
        while True:
            target = self.next_kernel()
            if target is None:
                break

            record = self.run_experiment(target)
            results.append(record)

            # Check if we should continue
            if self._should_move_on(target):
                target.status = "done"

        return {
            "targets": [
                {
                    "name": t.name,
                    "status": t.status,
                    "experiments": t.experiments,
                    "baseline_us": t.baseline_us,
                    "best_us": t.best_us,
                    "speedup": (
                        round(t.baseline_us / t.best_us, 3) if t.baseline_us and t.best_us else None
                    ),
                }
                for t in self.targets
            ],
            "aggregate_speedup": round(self.estimate_aggregate_speedup(), 3),
            "total_experiments": sum(t.experiments for t in self.targets),
            "budget_used": self._budget_used,
        }

    # ── Helpers ──────────────────────────────────────────────────────

    def _build_optimization_prompt(
        self,
        target: KernelTarget,
        hypothesis: str,
        context: dict[str, Any],
    ) -> str:
        """Build the prompt for an optimization agent."""
        parts = [
            f"Optimize kernel '{target.name}' from {target.obj_file}.",
        ]

        if target.baseline_us:
            parts.append(f"Current baseline: {target.baseline_us:.1f} µs.")

        if target.best_us and target.best_us != target.baseline_us:
            speedup = target.baseline_us / target.best_us
            parts.append(f"Best so far: {target.best_us:.1f} µs ({speedup:.2f}× speedup).")

        if hypothesis:
            parts.append(f"Hypothesis to test: {hypothesis}")

        # ISA summary if available
        metrics = context.get("metrics", {})
        if metrics:
            parts.append("\nISA Analysis:")
            parts.append(f"  Instructions: {metrics.get('total_instructions', '?')}")
            parts.append(f"  VALU: {metrics.get('valu_count', 0)} ({metrics.get('valu_pct', 0)}%)")
            parts.append(f"  Waits: {metrics.get('wait_count', 0)} ({metrics.get('wait_pct', 0)}%)")
            parts.append(f"  WMMA: {metrics.get('wmma_count', 0)}")
            parts.append(f"  VGPRs: {metrics.get('vgpr_count', '?')}")

        # Recent experiment feedback
        recent = context.get("recent_experiments", [])
        if recent:
            parts.append("\nRecent experiments:")
            for exp in recent:
                parts.append(
                    f"  #{exp['id']}: {exp['hypothesis'][:60]} → {exp['status']}"
                    f" (speedup: {exp.get('speedup', '?')})"
                )

        return "\n".join(parts)

    def _save_journal(self, record: ExperimentRecord) -> None:
        """Append experiment to JSONL journal."""
        journal_path = self.workspace / "journal.jsonl"
        entry = {
            "kernel": record.kernel,
            "experiment_id": record.experiment_id,
            "agent": record.agent,
            "hypothesis": record.hypothesis,
            "status": record.status,
            "baseline_us": record.baseline_us,
            "result_us": record.result_us,
            "speedup": record.speedup,
            "correctness": record.correctness,
            "timestamp": record.timestamp,
        }
        with open(journal_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
