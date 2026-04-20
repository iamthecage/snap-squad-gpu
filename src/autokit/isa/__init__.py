"""ISA disassembly and analysis engine for AMD GPU kernels.

Disassembles .hsaco/.co kernel objects and analyzes RDNA4/CDNA
instruction patterns for optimization opportunities.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LLVM_OBJDUMP = Path("/opt/rocm/llvm/bin/llvm-objdump")
CLANG_BUNDLER = Path("/opt/rocm/llvm/bin/clang-offload-bundler")


@dataclass
class KernelInfo:
    """Metadata about a single GPU kernel from an object file."""

    name: str
    address: int = 0
    size: int = 0
    num_vgpr: int = 0
    num_sgpr: int = 0
    num_agpr: int = 0
    private_seg_size: int = 0
    # Parsed from Tensile-style kernel names
    macro_tile: str = ""
    vector_width: int = 0
    depth_u: int = 0


@dataclass
class Instruction:
    """A single disassembled instruction."""

    address: int
    opcode: str
    operands: str
    raw_line: str
    category: str = ""  # valu, salu, vmem, smem, ds, branch, wait, other


@dataclass
class ISAAnalysis:
    """Analysis results for a single kernel."""

    kernel_name: str
    instruction_count: int = 0
    instructions: list[Instruction] = field(default_factory=list)
    category_counts: dict[str, int] = field(default_factory=dict)
    issues: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


# ── Instruction classification ───────────────────────────────────────────

VALU_PREFIXES = ("v_",)
SMEM_PREFIXES = (
    "s_load_",
    "s_store_",
    "s_buffer_load_",
    "s_buffer_store_",
    "s_atomic_",
    "s_dcache_",
)
VMEM_PREFIXES = (
    "buffer_load_",
    "buffer_store_",
    "buffer_atomic_",
    "global_load_",
    "global_store_",
    "global_atomic_",
    "flat_load_",
    "flat_store_",
    "flat_atomic_",
    "scratch_load_",
    "scratch_store_",
)
DS_PREFIXES = (
    "ds_read_",
    "ds_write_",
    "ds_add_",
    "ds_sub_",
    "ds_min_",
    "ds_max_",
    "ds_store_",
    "ds_load_",
    "ds_bpermute_",
    "ds_permute_",
    "ds_swizzle_",
)
BRANCH_PREFIXES = ("s_branch", "s_cbranch_", "s_setpc_", "s_swappc_", "s_call_", "s_endpgm")
WAIT_OPCODES = (
    "s_waitcnt",
    "s_wait_kmcnt",
    "s_wait_vmcnt",
    "s_wait_expcnt",
    "s_wait_lgkmcnt",
    "s_wait_loadcnt",
    "s_wait_storecnt",
    "s_wait_samplecnt",
    "s_wait_bvhcnt",
    "s_wait_dscnt",
    "s_wait_alu",
    "s_delay_alu",
)
WMMA_PREFIXES = ("v_wmma_",)


def classify_instruction(opcode: str) -> str:
    """Classify an instruction into a functional category."""
    op = opcode.lower()

    if any(op.startswith(p) for p in WMMA_PREFIXES):
        return "wmma"
    if any(op.startswith(p) for p in VMEM_PREFIXES):
        return "vmem"
    if any(op.startswith(p) for p in DS_PREFIXES):
        return "ds"
    if any(op.startswith(p) for p in SMEM_PREFIXES):
        return "smem"
    if any(op == w or op.startswith(w) for w in WAIT_OPCODES):
        return "wait"
    if any(op.startswith(p) for p in BRANCH_PREFIXES):
        return "branch"
    if any(op.startswith(p) for p in VALU_PREFIXES):
        return "valu"
    if op.startswith("s_"):
        return "salu"

    return "other"


# ── Disassembly ──────────────────────────────────────────────────────────


def list_kernels(obj_path: Path) -> list[KernelInfo]:
    """List all kernel symbols in an .hsaco or .co file."""
    elf_path = _resolve_elf(obj_path)
    if elf_path is None:
        return []

    result = subprocess.run(
        [str(LLVM_OBJDUMP), "--syms", str(elf_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    kernels = []
    symbol_metadata: dict[str, dict[str, int]] = {}

    for line in result.stdout.splitlines():
        line = line.strip()

        # Metadata: "0000000c l  *ABS* ... Cijk_H_GA.num_vgpr"
        abs_match = re.match(
            r"([0-9a-f]+)\s+l\s+\*ABS\*.*\s+(\S+)\.(num_vgpr|num_sgpr|num_agpr|private_seg_size)",
            line,
        )
        if abs_match:
            value = int(abs_match.group(1), 16)
            sym_name = abs_match.group(2)
            attr = abs_match.group(3)
            symbol_metadata.setdefault(sym_name, {})[attr] = value
            continue

        # Function: "addr g F .text size ... name"
        func_match = re.match(r"([0-9a-f]+)\s+g\s+F\s+\.text\s+([0-9a-f]+)\s+.*\s+(\S+)", line)
        if func_match:
            addr = int(func_match.group(1), 16)
            size = int(func_match.group(2), 16)
            name = func_match.group(3)
            if not name.endswith(".kd"):
                ki = KernelInfo(name=name, address=addr, size=size)
                _parse_tensile_name(ki)
                kernels.append(ki)

    for ki in kernels:
        meta = symbol_metadata.get(ki.name, {})
        ki.num_vgpr = meta.get("num_vgpr", 0)
        ki.num_sgpr = meta.get("num_sgpr", 0)
        ki.num_agpr = meta.get("num_agpr", 0)
        ki.private_seg_size = meta.get("private_seg_size", 0)

    # Compute sizes from address gaps when ELF reports size=0 (Tensile .co files)
    if kernels and all(k.size == 0 for k in kernels):
        sorted_k = sorted(kernels, key=lambda k: k.address)
        for i, ki in enumerate(sorted_k):
            if i + 1 < len(sorted_k):
                ki.size = sorted_k[i + 1].address - ki.address
            # Last kernel: leave as 0 (unknown end boundary)

    # Fallback: parse AMDGPU metadata notes for register counts (.co files
    # use this instead of .num_vgpr ABS symbols)
    if kernels and all(k.num_vgpr == 0 for k in kernels):
        note_meta = _parse_amdgpu_notes(elf_path)
        for ki in kernels:
            if ki.name in note_meta:
                nm = note_meta[ki.name]
                ki.num_vgpr = nm.get("vgpr_count", 0)
                ki.num_sgpr = nm.get("sgpr_count", 0)

    _cleanup_temp(elf_path, obj_path)
    return kernels


def disassemble_kernel(obj_path: Path, kernel_name: str) -> list[Instruction]:
    """Disassemble a specific kernel from an object file."""
    elf_path = _resolve_elf(obj_path)
    if elf_path is None:
        return []

    result = subprocess.run(
        [str(LLVM_OBJDUMP), "-d", f"--disassemble-symbols={kernel_name}", str(elf_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    instructions = []
    for line in result.stdout.splitlines():
        raw = line
        line = line.strip()
        if not line or line.startswith("Dis") or line.startswith("/"):
            continue
        # Skip label lines like "0000000000022300 <Cijk_H_GA>:"
        if line.endswith(">:") or line.endswith("format elf64-amdgpu"):
            continue

        # Format A (tab-prefixed): "\topcode operands  // addr: hex"
        # Format B (addr-prefixed): "addr: hex \t opcode operands"
        addr = 0
        opcode = ""
        operands = ""

        # Try extracting address from trailing comment "// 000000022300: BF850002"
        comment_m = re.search(r"//\s*([0-9a-fA-F]{8,}):", line)
        if comment_m:
            addr = int(comment_m.group(1), 16)
            # The instruction is everything before the comment
            before_comment = line[: line.index("//")].strip()
            parts = before_comment.split(None, 1)
            if parts:
                opcode = parts[0]
                operands = parts[1] if len(parts) > 1 else ""
        else:
            # Try format B: "addr: hex_bytes  opcode operands"
            m = re.match(r"([0-9a-f]+):\s+[0-9a-f\s]+\t(\S+)\s*(.*)", line)
            if m:
                addr = int(m.group(1), 16)
                opcode = m.group(2)
                operands = m.group(3).strip()

        if opcode:
            cat = classify_instruction(opcode)
            instructions.append(
                Instruction(
                    address=addr,
                    opcode=opcode,
                    operands=operands,
                    raw_line=raw,
                    category=cat,
                )
            )

    _cleanup_temp(elf_path, obj_path)
    return instructions


# ── ISA Analysis ─────────────────────────────────────────────────────────


def analyze_kernel(obj_path: Path, kernel_name: str) -> ISAAnalysis:
    """Return raw ISA metrics for a kernel — data only, no optimization advice.

    Agents (Specter) consume this data and decide what the metrics mean.
    """
    instructions = disassemble_kernel(obj_path, kernel_name)
    analysis = ISAAnalysis(kernel_name=kernel_name, instruction_count=len(instructions))
    analysis.instructions = instructions

    if not instructions:
        return analysis

    # Category counts
    cats: dict[str, int] = {}
    for inst in instructions:
        cats[inst.category] = cats.get(inst.category, 0) + 1
    analysis.category_counts = cats

    total = len(instructions)
    dual_count = sum(1 for i in instructions if "::" in i.raw_line)

    analysis.metrics = {
        "total_instructions": total,
        "valu_count": cats.get("valu", 0),
        "salu_count": cats.get("salu", 0),
        "vmem_count": cats.get("vmem", 0),
        "smem_count": cats.get("smem", 0),
        "ds_count": cats.get("ds", 0),
        "wmma_count": cats.get("wmma", 0),
        "wait_count": cats.get("wait", 0),
        "branch_count": cats.get("branch", 0),
        "other_count": cats.get("other", 0),
        "valu_pct": round(cats.get("valu", 0) / total * 100, 1) if total else 0,
        "salu_pct": round(cats.get("salu", 0) / total * 100, 1) if total else 0,
        "wait_pct": round(cats.get("wait", 0) / total * 100, 1) if total else 0,
        "vmem_pct": round(cats.get("vmem", 0) / total * 100, 1) if total else 0,
        "dual_issue_count": dual_count,
    }

    # Attach register info from symbol table
    kernels = list_kernels(obj_path)
    target = next((k for k in kernels if k.name == kernel_name), None)
    if target:
        analysis.metrics["vgpr_count"] = target.num_vgpr
        analysis.metrics["sgpr_count"] = target.num_sgpr
        analysis.metrics["agpr_count"] = target.num_agpr
        analysis.metrics["macro_tile"] = target.macro_tile
        analysis.metrics["vector_width"] = target.vector_width
        if target.num_vgpr > 0:
            analysis.metrics["estimated_max_waves"] = min(16, 1536 // max(target.num_vgpr, 1))

    return analysis


def analyze_object(obj_path: Path, max_kernels: int = 0) -> list[ISAAnalysis]:
    """Analyze all (or top N) kernels in an object file."""
    kernels = list_kernels(obj_path)
    if max_kernels > 0:
        kernels = kernels[:max_kernels]

    return [analyze_kernel(obj_path, ki.name) for ki in kernels]


def diff_kernels(
    obj_a: Path,
    kernel_a: str,
    obj_b: Path,
    kernel_b: str,
) -> dict[str, Any]:
    """Compare instruction mix between two kernel objects. Returns raw diff data."""
    a = analyze_kernel(obj_a, kernel_a)
    b = analyze_kernel(obj_b, kernel_b)

    all_cats = sorted(set(list(a.category_counts.keys()) + list(b.category_counts.keys())))
    cat_diff = {}
    for cat in all_cats:
        va = a.category_counts.get(cat, 0)
        vb = b.category_counts.get(cat, 0)
        cat_diff[cat] = {"a": va, "b": vb, "delta": vb - va}

    ma = a.metrics
    mb = b.metrics
    metric_diff = {}
    for key in sorted(set(list(ma.keys()) + list(mb.keys()))):
        va = ma.get(key)
        vb = mb.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            metric_diff[key] = {"a": va, "b": vb, "delta": vb - va}

    return {
        "kernel_a": {
            "name": kernel_a,
            "file": str(obj_a),
            "instruction_count": a.instruction_count,
        },
        "kernel_b": {
            "name": kernel_b,
            "file": str(obj_b),
            "instruction_count": b.instruction_count,
        },
        "instruction_delta": b.instruction_count - a.instruction_count,
        "category_diff": cat_diff,
        "metric_diff": metric_diff,
    }


# ── Helpers ──────────────────────────────────────────────────────────────

LLVM_READELF = Path("/opt/rocm/llvm/bin/llvm-readelf")


def _parse_amdgpu_notes(elf_path: Path) -> dict[str, dict[str, int]]:
    """Parse AMDGPU metadata notes for kernel register counts.

    Tensile .co files store vgpr_count/sgpr_count in the ELF note section
    (NT_AMDGPU_METADATA) rather than as .num_vgpr ABS symbols.
    """
    if not LLVM_READELF.exists():
        return {}

    try:
        result = subprocess.run(
            [str(LLVM_READELF), "--notes", str(elf_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        return {}

    meta: dict[str, dict[str, int]] = {}
    current_kernel: str | None = None

    for line in result.stdout.splitlines():
        stripped = line.strip()

        # Kernel name line: "    .name:           Cijk_..."
        # But skip argument .name lines (they're indented deeper or under .args)
        if stripped.startswith(".name:") and "Cijk_" in stripped:
            current_kernel = stripped.split(":", 1)[1].strip()
            meta.setdefault(current_kernel, {})
        elif stripped.startswith(".vgpr_count:") and current_kernel:
            try:
                meta[current_kernel]["vgpr_count"] = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif stripped.startswith(".sgpr_count:") and current_kernel:
            try:
                meta[current_kernel]["sgpr_count"] = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif stripped.startswith(".vgpr_spill_count:") and current_kernel:
            try:
                meta[current_kernel]["vgpr_spill_count"] = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif stripped.startswith(".sgpr_spill_count:") and current_kernel:
            try:
                meta[current_kernel]["sgpr_spill_count"] = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass

    return meta


def _resolve_elf(obj_path: Path) -> Path | None:
    """Resolve an object file to a disassemblable ELF."""
    if not obj_path.exists():
        return None

    try:
        with open(obj_path, "rb") as f:
            magic = f.read(4)
        if magic == b"\x7fELF":
            return obj_path
    except OSError:
        return None

    if not CLANG_BUNDLER.exists():
        return None

    result = subprocess.run(
        [str(CLANG_BUNDLER), "--list", "--type=o", f"--input={obj_path}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    targets = [t.strip() for t in result.stdout.splitlines() if "amdgcn" in t]
    if not targets:
        return None

    target = next((t for t in targets if "gfx1201" in t), targets[0])
    tmp_file = Path(tempfile.gettempdir()) / f"autokit_unbundle_{obj_path.stem}.o"

    result = subprocess.run(
        [
            str(CLANG_BUNDLER),
            "--unbundle",
            "--type=o",
            f"--input={obj_path}",
            f"--output={tmp_file}",
            f"--targets={target}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    if result.returncode == 0 and tmp_file.exists():
        return tmp_file
    return None


def _cleanup_temp(elf_path: Path, orig_path: Path):
    """Remove temp file if we created one during unbundling."""
    if elf_path != orig_path and str(elf_path).startswith(tempfile.gettempdir()):
        elf_path.unlink(missing_ok=True)


def _parse_tensile_name(ki: KernelInfo):
    """Extract Tensile parameters from encoded kernel name."""
    name = ki.name
    mt = re.search(r"MT(\d+)x(\d+)", name)
    if mt:
        ki.macro_tile = f"{mt.group(1)}x{mt.group(2)}"

    vw = re.search(r"_VW(\d+)", name)
    if vw:
        ki.vector_width = int(vw.group(1))

    su = re.search(r"_SU(\d+)", name)
    if su:
        ki.depth_u = int(su.group(1))
