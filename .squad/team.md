# GPU Kernel Optimizers

> A 7-agent squad that turns GPU profiling data into validated kernel optimizations. Profile → Extract → Optimize → Validate, powered by IntelliKit MCP servers.

## Coordinator

| Name | Role | Notes |
|------|------|-------|
| Squad | Coordinator | Routes work, enforces handoffs and reviewer gates. Does not generate domain artifacts. |

## Members

| Name | Role | Charter | Status |
|------|------|---------|--------|
| Recon | GPU Performance Analyst | `.squad/agents/recon/charter.md` | ✅ Active |
| Scalpel | Kernel Isolation Specialist | `.squad/agents/scalpel/charter.md` | ✅ Active |
| Forge | Kernel Optimization Engineer | `.squad/agents/forge/charter.md` | ✅ Active |
| Accord | Correctness & Regression Guard | `.squad/agents/accord/charter.md` | ✅ Active |
| Blueprint | Lead / Pipeline Orchestrator | `.squad/agents/blueprint/charter.md` | ✅ Active |
| Specter | ISA & Hardware Knowledge Specialist | `.squad/agents/specter/charter.md` | ✅ Active |
| Ledger | Optimization Historian | `.squad/agents/ledger/charter.md` | ✅ Active |
| Scribe | Session Logger | `.squad/agents/scribe/charter.md` | 📋 Silent |

## Coding Agent

<!-- copilot-auto-assign: false -->

| Name | Role | Charter | Status |
|------|------|---------|--------|
| @copilot | Coding Agent | — | 🤖 Coding Agent |

## Project Context

- **Owner:** unknown
- **Stack:** (configure after init)
- **Description:** Autonomous GPU kernel profiling, extraction, optimization, and validation — built for AMD RDNA4 and CDNA with IntelliKit MCP tooling.
- **Universe:** Kernel Forge
- **Created:** 2026-04-19
