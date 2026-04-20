# AutoKit — Comprehensive ROCm Optimization Checklist

> Master plan for everything autokit needs to analyze, report on, and optimize
> across the full ROCm stack. Checked items are implemented and tested.

---

## 1. rocBLAS (Tensile)

**What it is:** GEMM library. Tensile code-generates GPU kernels for each
(type × layout × arch) combination. Ships as precompiled `.co` bundles.

**Installed:** 82 `.co` files, 18 data types × up to 9 layout combos for gfx1201.

### 1.1 Analysis (ISA → Report)

- [x] CCOB bundle extraction (zstd + clang-offload-bundler)
- [x] Full disassembly (llvm-objdump)
- [x] Kernel boundary parsing (symbol-level)
- [x] Register metadata from ELF notes (vgpr, sgpr, spill counts)
- [x] Tensile kernel name → solution param parser (45+ params)
- [x] Instruction classifier (30+ subcategories, loop detection, wait analysis)
- [x] Findings engine (28 deterministic rules, evidence-backed)
- [x] Resumable analysis loop (checkpoint after each kernel)
- [x] Persistent report storage (~/.autokit/reports/rocblas/<name>/)
- [x] CLI: `autokit analyze report <.co>`
- [x] CLI: `autokit analyze resume <report.json>`
- [x] CLI: `autokit analyze list-reports`
- [x] CLI: `autokit analyze show-report <name>`
- [ ] Batch mode: analyze ALL 82 .co files in one command
- [ ] Diff mode: compare reports across ROCm versions
- [ ] Per-problem-size analysis (map kernel → Tensile logic YAML size ranges)

### 1.2 Data Types to Cover

All 18 types present on gfx1201. Analyzer already handles all of them (same
CCOB format, same Cijk naming convention), but need validation runs:

- [x] B8B8_HPA (bf8×bf8, accumulated in single) — 110 kernels, validated
- [ ] F8F8_HPA (fp8×fp8)
- [ ] B8F8_HPA (bf8×fp8 mixed)
- [ ] F8B8_HPA (fp8×bf8 mixed)
- [ ] B8H_HPA (bf8→half)
- [ ] F8H_HPA (fp8→half)
- [ ] B8S_HPA (bf8→single)
- [ ] F8S_HPA (fp8→single)
- [ ] BB_HPA (bf16×bf16)
- [ ] BS_HPA (bf16→single)
- [ ] HH (half×half)
- [ ] HH_HPA (half×half, accumulated in single)
- [ ] HS_HPA (half→single)
- [ ] SS (single×single)
- [ ] DD (double×double)
- [ ] CC (complex single)
- [ ] ZZ (complex double)
- [ ] I8I_HPA (int8→int32)

### 1.3 Optimization (Report → Tensile Rebuild)

- [ ] Report → Tensile solution YAML generator (translate findings to config)
- [ ] TensileCreateLibrary integration (rebuild .co from modified YAML)
- [ ] .co hot-swap (replace library file, validate with rocblas-bench)
- [ ] Benchmarking integration (rocblas-bench before/after comparison)
- [ ] Correctness validation (accordo: compare outputs numerically)

### 1.4 Key Tuning Knobs (from analysis findings)

- [ ] PrefetchGlobalRead (0→1→2) — currently 0 on ALL gfx1201 kernels
- [ ] PrefetchLocalRead (0→1→2) — currently 0 on ALL gfx1201 kernels
- [ ] MacroTile sizes (currently all 64×64; explore 32×32, 128×128, etc.)
- [ ] DepthU / unroll depth
- [ ] GlobalLoadVectorWidth A/B
- [ ] StoreVectorWidth
- [ ] WorkGroupMapping
- [ ] Scheduler (SN→SA/SB/SC/SD)
- [ ] GlobalSplitU (for small M,N / large K)
- [ ] StaggerU / StaggerUStride

---

## 2. hipBLASLt

**What it is:** Drop-in cuBLASLt replacement. Uses Tensile internally but
also has its own solution selection logic, grouped GEMMs, and epilogue fusion.

**Installed:** Not present as separate .co on this system (integrated in
libhipblaslt.so). Requires hipblaslt-bench for benchmarking.

### 2.1 Analysis

- [ ] Solution extraction from libhipblaslt.so (different bundling than rocBLAS)
- [ ] hipblaslt-bench profiling integration
- [ ] Grouped GEMM analysis (batched dispatch patterns)
- [ ] Epilogue fusion analysis (bias, activation, scaling)
- [ ] Find-db / perf-db parsing

### 2.2 Optimization

- [ ] Solution YAML modification (same Tensile backend as rocBLAS)
- [ ] Tuning database updates
- [ ] Correctness validation for grouped GEMMs

---

## 3. MIOpen

**What it is:** Deep learning primitives — convolution, batch norm, pooling,
activation, RNN, dropout, softmax, etc. Uses solver-based dispatch: each
problem is matched to the fastest solver via a find-db.

**Installed:** No .kdb files found — may need MIOpen to be exercised first
to populate the cache.

### 3.1 Analysis

- [ ] Solver enumeration (list all available solvers per problem type)
- [ ] Find-db parsing (~/.config/miopen/ or system db)
- [ ] Perf-db parsing (cached kernel timing data)
- [ ] Kernel extraction from solver dispatch (ASM or compiled .hsaco)
- [ ] ISA analysis for MIOpen kernels (same classifier, different naming)
- [ ] Convolution algorithm analysis (implicit GEMM, Winograd, FFT, direct)

### 3.2 Optimization

- [ ] Solver benchmarking (miopen-driver for each problem)
- [ ] Find-db manipulation (force specific solver selection)
- [ ] Custom solver tuning (modify assembly kernels where possible)
- [ ] Workspace size vs performance tradeoff analysis

---

## 4. Composable Kernel (CK)

**What it is:** Header-only template library for fused GPU kernels. Generates
highly optimized code through C++ template instantiation. Used by PyTorch,
vLLM, and others for fused attention, GEMM, elementwise ops.

### 4.1 Analysis

- [ ] CK instance enumeration (list all compiled template instantiations)
- [ ] Template parameter extraction (BlockSize, MPerBlock, NPerBlock, KPerBlock,
      pipeline version, etc.)
- [ ] ISA analysis of CK-generated kernels
- [ ] Pipeline stage analysis (prefetch depth, double buffering)
- [ ] Occupancy analysis from template params

### 4.2 Optimization

- [ ] Template parameter sweeping (generate and benchmark alternative configs)
- [ ] CK kernel selection optimization (best instance per problem size)
- [ ] Custom fused kernel generation

---

## 5. Triton (AMD)

**What it is:** Python-based GPU kernel compiler. Users write kernels in
Triton DSL, compiled to AMDGCN via Triton → TTIR → TTGIR → LLVM IR → ISA.

### 5.1 Analysis

- [ ] Triton cache extraction (~/.triton/cache/)
- [ ] TTIR/TTGIR intermediate representation analysis
- [ ] Compiled kernel ISA analysis (reuse existing classifier)
- [ ] Autotuning config extraction (@triton.autotune configs)
- [ ] Occupancy and register pressure from compiled kernels

### 5.2 Optimization

- [ ] Autotune config generation (num_warps, num_stages, BLOCK_M/N/K)
- [ ] Source-level suggestions (tl.load/tl.store vectorization, tl.dot configs)
- [ ] Cache warm-up / pre-compilation for target shapes

---

## 6. rocFFT

**What it is:** GPU-accelerated FFT library. Uses a plan-based system where
FFT plans are decomposed into sequences of kernel launches.

### 6.1 Analysis

- [ ] FFT plan decomposition analysis (which sub-kernels are launched)
- [ ] Kernel profiling per FFT stage
- [ ] Twiddle factor memory analysis
- [ ] Batch size vs occupancy analysis

### 6.2 Optimization

- [ ] Plan selection tuning (alternative decompositions)
- [ ] Batch size recommendations
- [ ] Real vs complex optimization opportunities

---

## 7. rocSOLVER

**What it is:** LAPACK on GPU — LU, QR, Cholesky, SVD, eigensolvers.
Internally calls rocBLAS for BLAS operations.

### 7.1 Analysis

- [ ] Decomposition algorithm profiling (which BLAS calls dominate)
- [ ] Panel factorization analysis (CPU vs GPU, batch size)
- [ ] Block size tuning analysis

### 7.2 Optimization

- [ ] Block size tuning for each decomposition
- [ ] Batched solver optimization
- [ ] rocBLAS kernel selection impact (indirect — via GEMM tuning)

---

## 8. rocSPARSE

**What it is:** Sparse linear algebra — SpMV, SpMM, SpGEMM, sparse
triangular solve, etc.

### 8.1 Analysis

- [ ] Format selection analysis (CSR, COO, ELL, BSR, HYB)
- [ ] SpMV kernel profiling per format
- [ ] Memory access pattern analysis (irregular access is the bottleneck)
- [ ] Fill ratio and density analysis for format recommendations

### 8.2 Optimization

- [ ] Format conversion recommendations based on sparsity pattern
- [ ] Block size tuning for BSR format
- [ ] Sparse × Dense GEMM optimization

---

## 9. RCCL (ROCm Communication Library)

**What it is:** NCCL equivalent for AMD — AllReduce, AllGather, Broadcast,
ReduceScatter for multi-GPU and multi-node.

### 9.1 Analysis

- [ ] Collective operation profiling (bandwidth, latency per op)
- [ ] Topology-aware analysis (which links are bottlenecks)
- [ ] Algorithm selection analysis (ring, tree, direct, MSCCL)
- [ ] Chunk size and pipeline depth analysis

### 9.2 Optimization

- [ ] Algorithm selection tuning (NCCL_ALGO, NCCL_PROTO env vars)
- [ ] Chunk size tuning
- [ ] MSCCL custom algorithm deployment

---

## 10. Custom HIP Kernels

**What it is:** User-written GPU kernels in HIP C++. The only path where
direct ISA editing is possible (user controls the source).

### 10.1 Analysis

- [x] kerncap: kernel extraction from running applications
- [x] nexus: ISA disassembly and source mapping
- [x] metrix: hardware counter profiling
- [x] linex: source-line-level cycle timing
- [x] accordo: correctness validation
- [ ] Occupancy calculator (registers, LDS, block size → waves)
- [ ] Memory coalescing analysis
- [ ] Bank conflict detection (LDS access pattern analysis)
- [ ] Divergence analysis (branch divergence in warps)

### 10.2 Optimization

- [ ] ISA-guided source suggestions (backed by linex data)
- [ ] Launch config optimization (grid/block dimensions)
- [ ] Shared memory usage optimization (padding, swizzling)
- [ ] Register pressure reduction suggestions

---

## 11. Application-Level Profiling

**What it is:** The top-level interception layer. Profile the whole app,
catch every kernel dispatch, rank by time, route to the right analyzer.

### 11.1 Profiling

- [ ] rocprofiler-sdk integration (kernel dispatch interception)
- [ ] HSA packet trace integration (via kerncap)
- [ ] Kernel dispatch ranking (cumulative wall time)
- [ ] Backend detection (which library launched each kernel)
- [ ] Call stack capture (where in user code each dispatch originates)

### 11.2 Routing

- [ ] Auto-detect Tensile kernels → rocBLAS analyzer
- [ ] Auto-detect hipBLASLt kernels → hipBLASLt analyzer
- [ ] Auto-detect MIOpen kernels → MIOpen analyzer
- [ ] Auto-detect CK kernels → CK analyzer
- [ ] Auto-detect Triton kernels → Triton analyzer
- [ ] Auto-detect custom HIP kernels → generic ISA analyzer
- [ ] Combined report: per-kernel findings + app-level optimization priority

### 11.3 Workflow

- [ ] One-command full-app analysis: `autokit profile <command>`
- [ ] Background analysis mode (profile → analyze → report, non-blocking)
- [ ] Incremental analysis (only re-analyze changed kernels)
- [ ] Report comparison across runs (regression detection)

---

## 12. Infrastructure & Tooling

### 12.1 Report System

- [x] Persistent report storage (~/.autokit/reports/)
- [x] Backend-aware directory structure
- [x] Resumable analysis (checkpoint after each kernel)
- [x] CLI listing and viewing
- [ ] Report versioning (detect when .co changes, re-analyze)
- [ ] Report export (HTML, PDF, or static site)
- [ ] Report diff (compare two reports side-by-side)
- [ ] Report search (find kernels by finding type, severity, param value)

### 12.2 Benchmarking

- [x] rocblas-bench integration (CLI wrapper)
- [ ] hipblaslt-bench integration
- [ ] MIOpen driver integration
- [ ] Custom kernel benchmarking (time a specific dispatch)
- [ ] A/B comparison framework (original vs optimized)
- [ ] Statistical significance testing (multiple runs, confidence intervals)

### 12.3 Correctness

- [x] accordo: numerical comparison (reference vs optimized)
- [ ] Tolerance-aware comparison per data type (fp8 needs wider tolerances)
- [ ] Regression testing (before/after optimization)
- [ ] Bit-exact mode for integer types

### 12.4 Multi-Arch

- [ ] gfx1200 (RDNA4, different .co set)
- [ ] gfx942 (MI300X, CDNA3 — different ISA, wave64, AGPRs)
- [ ] gfx90a (MI250X, CDNA2)
- [ ] Arch-specific finding rules (VOPD only on gfx11+, SWMMAC on gfx12+, etc.)
- [ ] Cross-arch report comparison

---

## Summary: What's Done vs What's Left

| Area | Done | Remaining | Priority |
|------|------|-----------|----------|
| rocBLAS Analysis | 12/15 | 3 | ✅ Core — nearly complete |
| rocBLAS Data Types | 1/18 | 17 | Low — analyzer handles all, need validation |
| rocBLAS Optimization | 0/5 | 5 | **HIGH — the payoff** |
| hipBLASLt | 0/8 | 8 | Medium — similar to rocBLAS |
| MIOpen | 0/10 | 10 | Medium — different optimization model |
| CK | 0/8 | 8 | Medium — big in vLLM/PyTorch |
| Triton | 0/8 | 8 | Medium — growing usage |
| rocFFT | 0/6 | 6 | Low |
| rocSOLVER | 0/6 | 6 | Low |
| rocSPARSE | 0/7 | 7 | Low |
| RCCL | 0/7 | 7 | Medium for multi-GPU |
| Custom HIP | 5/9 | 4 | Low — tools exist, need wiring |
| App-Level Profiling | 0/11 | 11 | **HIGH — the multiplier** |
| Infrastructure | 6/16 | 10 | **HIGH — needed by everything** |

**Critical path:** rocBLAS optimization loop (report → YAML → rebuild → bench → validate) + app-level profiling interception. Everything else builds on those two.
