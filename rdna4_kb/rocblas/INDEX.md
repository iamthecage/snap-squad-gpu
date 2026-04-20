# ROCm/Tensile Knowledge Base: Summary & Index

This folder contains a curated knowledge base for ROCm's rocBLAS and Tensile libraries, with a focus on kernel parameters, data types, configuration, and advanced usage. Each file provides focused documentation, reference, or tutorial content. Use this index to quickly locate topics or direct agents for context.

## Core Topics

- **beta_features.md** — Documentation of beta/experimental features in rocBLAS/Tensile.
- **datatypes.md** — Overview of supported data types and their usage.
- **enumerations.md** — List and explanation of enums used in APIs/configs.
- **extensions.md** — Details on available extensions and how to use them.
- **helper_functions.md** — Reference for utility/helper functions.
- **level_1_functions.md** — Level 1 BLAS function documentation.
- **level_2_functions.md** — Level 2 BLAS function documentation.
- **level_3_functions.md** — Level 3 BLAS function documentation (including GEMM).
- **memory_alloc.md** — Memory allocation strategies and best practices.

## Tensile/ROCm Advanced Reference

- **tensile_kernel_parameters.md** — All kernel parameters, their meanings, and how they affect performance and kernel selection.
- **tensile_precision-support.md** — Supported data types, precision formats, and GEMM configuration options.
- **tensile_nomenclature.md** — Definitions of key terms, index types, and concepts used throughout Tensile.
- **tensile_benchmark-config-example.md** — Example and explanation of a benchmark config YAML file, including parameter descriptions and structure.
- **../tensile-kernel-dispatch.md** — **CRITICAL: Ground-truth Tensile kernel dispatch reference.** Covers kernarg layout extraction from .co metadata (msgpack), the verified pointer order (D,C,A,B), stride conventions, WGM fields, compilation commands, and HIP launch code. **Read this before any standalone kernel dispatch or replay.**

---

**How to use this index:**
- Point agents or users to this file for a high-level map of the documentation.
- Each file is self-contained and can be referenced directly for its topic.
- For kernel tuning, benchmarking, or advanced configuration, see the tensile_* files.
- For BLAS API usage, see the level_*_functions.md files.

**Folder purpose:**
This folder is intended as a technical reference for developers, agents, or tools working with ROCm's rocBLAS and Tensile, especially for kernel tuning, benchmarking, and advanced usage scenarios.
