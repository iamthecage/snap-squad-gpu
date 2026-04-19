# MCP Integration — GPU Kernel Optimizers

MCP (Model Context Protocol) servers extend the squad with external tools.

## Available Skills

- **metrix-mcp** — GPU hardware counter profiling — bandwidth, cache hit rates, occupancy, instruction mix (IntelliKit)
- **kerncap-mcp** — Kernel extraction and isolation — profile, extract, validate, replay (IntelliKit)
- **linex-mcp** — Source-line SQTT profiling — cycle-level timing mapped to source lines (IntelliKit)
- **nexus-mcp** — HSA packet interception — kernel dispatch and memory operation capture (IntelliKit)
- **accordo-mcp** — Kernel validation — reference vs optimized output comparison (IntelliKit)
- **hip-compiler-mcp** — HIP compilation — compile and link GPU kernels (ROCm MCP)
- **hip-docs-mcp** — HIP API documentation — function signatures, usage patterns, migration guides (ROCm MCP)
- **rocminfo-mcp** — GPU device information — architecture, memory, compute units, clock speeds (ROCm MCP)
- **uprof-profiler-mcp** — AMD uProf CPU profiling — host-side performance analysis (IntelliKit)

## Config Locations

1. **Repository-level:** `.copilot/mcp-config.json`
2. **Workspace-level:** `.vscode/mcp.json`
3. **User-level:** `~/.copilot/mcp-config.json`
