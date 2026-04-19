# Routing Rules — GPU Kernel Optimizers

## Work Type → Agent

| Work Type | Agent | Examples |
|-----------|-------|---------|
| profiling | Recon | GPU profiling, hardware counter analysis, roofline modeling, bottleneck classification, occupancy analysis |
| extraction | Scalpel | Kernel isolation, reproducer creation, memory snapshots, HSA packet inspection, dispatch targeting |
| optimization | Forge | Kernel editing, performance tuning, the edit-bench-keep/revert loop, tile sizing, vectorization |
| validation | Accord | Correctness checks, regression testing, numerical accuracy, 5-stage verification, tolerance gates |
| architecture | Blueprint | Pipeline orchestration, kernel prioritization, Amdahl's law scheduling, optimization budget, move-on decisions |
| isa-analysis | Specter | Hardware specs, instruction throughput, register pressure, occupancy limits, ISA legality checks |
| history | Ledger | Optimization journal, kernel genealogy, progress tracking, memory bank, results aggregation |

## Routing Principles

1. **Eager by default** — dispatch agents who could usefully start work in parallel.
2. **"Spawn" means dispatch a sub-agent.** Use the `task` tool with `mode: "background"` to launch squad members as parallel sub-agents. Include the agent's charter from `.squad/agents/<name>/charter.md` in the dispatch prompt.
3. **Scribe always runs** after substantial work, dispatched in background. Never blocks.
4. **Quick facts → lead agent answers directly.** Don't dispatch for trivial questions.
5. **Two agents could handle it** → pick the one whose domain is the primary concern.
6. **Anticipate downstream.** Feature being built? Dispatch tester simultaneously as a background sub-agent.

## Automatic Secondary Routing

These triggers fire every session, regardless of user request:

| When this happens... | Also activate... |
|---------------------|-----------------|
| Implementation work | Testing review (Tester/equivalent) |
| User-visible behavior changes | Documentation update (DevRel/equivalent) |
| Prompt or agent changes | Eval baseline check (Evaluator/equivalent) |
| Significant trade-off or decision | Decision logging (any agent) |
| Meaningful milestone reached | Journal update (Scribe/equivalent) |

## Completion Routing Check

Before finishing, ask: **"Which squad roles should have touched this work but haven't?"**
Resolve those gaps or explicitly report them before ending the session.
