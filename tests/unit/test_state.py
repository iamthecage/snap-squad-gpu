"""Unit tests for optimization state tracking."""

from __future__ import annotations

import tempfile
from pathlib import Path

from autokit.state.journal import Journal
from autokit.state.tree import OptimizationTree, load_state


def test_optimization_tree_add_variant():
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        tree = OptimizationTree("test_kernel", ws)

        tree.add_variant("baseline", time_us=100.0, description="Original")
        tree.add_variant("v1", time_us=80.0, parent_id="baseline", description="Faster")

        assert tree.variant_count() == 2
        assert tree.baseline_time() == 100.0
        assert tree.best_time() == 80.0
        assert tree.best_variant_id() == "v1"


def test_optimization_tree_persistence():
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)

        tree1 = OptimizationTree("test_kernel", ws)
        tree1.add_variant("baseline", time_us=100.0)
        tree1.add_variant("v1", time_us=90.0, parent_id="baseline")

        # Load in new instance
        tree2 = OptimizationTree("test_kernel", ws)
        assert tree2.variant_count() == 2
        assert tree2.best_time() == 90.0


def test_optimization_tree_to_dict():
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        tree = OptimizationTree("my_gemm", ws)
        tree.add_variant("baseline", time_us=200.0)
        tree.add_variant("v1", time_us=100.0, parent_id="baseline")

        d = tree.to_dict()
        assert d["kernel_name"] == "my_gemm"
        assert d["variant_count"] == 2
        assert d["best_speedup"] == 2.0


def test_load_state_empty():
    with tempfile.TemporaryDirectory() as td:
        state = load_state(td)
        assert state == {}


def test_load_state_with_trees():
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        tree = OptimizationTree("kernel_a", ws)
        tree.add_variant("baseline", time_us=50.0)

        state = load_state(td)
        assert "kernel_a" in state


def test_journal_log_and_read():
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        journal = Journal(ws)

        journal.log("start", {"kernel": "my_gemm"})
        journal.log("benchmark", {"time_us": 100.0})

        entries = journal.read()
        assert len(entries) == 2
        assert entries[0]["event"] == "start"
        assert entries[1]["data"]["time_us"] == 100.0


def test_journal_read_last_n():
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        journal = Journal(ws)

        for i in range(10):
            journal.log(f"event_{i}")

        last_3 = journal.read(last_n=3)
        assert len(last_3) == 3
        assert last_3[0]["event"] == "event_7"
