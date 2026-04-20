# Tensile/rocBLAS Kernel Dispatch Reference

## Ground Truth: Always Extract Layout from the .co Metadata

Do NOT guess the kernarg layout from Tensile source code. The source has multiple code paths (preloadKernargs, non-preload, stridedBatched, grouped, etc.) that produce different orderings. The only reliable source of truth is the **msgpack metadata embedded in the compiled .co file**.

## How to Extract Kernarg Layout

```python
import msgpack, struct

def dump_kernel_args(co_path, kernel_substr=None):
    """Extract kernarg layout from a Tensile .co ELF file."""
    with open(co_path, "rb") as f:
        data = f.read()
    
    # Must be a raw ELF (not CCOB bundle)
    assert data[:4] == b'\x7fELF', f"Not ELF: {data[:4]}"
    
    pos = 0
    while pos < len(data):
        idx = data.find(b'AMDGPU', pos)
        if idx < 0:
            break
        ns = idx - 12
        if ns >= 0:
            namesz = struct.unpack_from('<I', data, ns)[0]
            descsz = struct.unpack_from('<I', data, ns + 4)[0]
            ntype  = struct.unpack_from('<I', data, ns + 8)[0]
            if namesz in (6, 7, 8) and ntype == 32 and descsz > 100:
                name_padded = (namesz + 3) & ~3
                desc_start  = ns + 12 + name_padded
                meta = msgpack.unpackb(data[desc_start:desc_start+descsz], raw=False)
                for k in meta.get('amdhsa.kernels', []):
                    kname = k.get('.name', '')
                    if kernel_substr is None or kernel_substr in kname:
                        print(f"Kernel: {kname}")
                        print(f"  kernarg_segment_size: {k.get('.kernarg_segment_size')}")
                        for a in k.get('.args', []):
                            print(f"  offset={a['.offset']:4d}  size={a['.size']:3d}  {a['.name']}")
                        return k
                break
        pos = idx + 1
```

## Installed .co Files Are CCOB Bundles

Files in `/opt/rocm/lib/rocblas/library/` start with magic `CCOB` — they are **concatenated code object bundles**, not raw ELFs. You cannot directly parse their metadata. Use individual per-kernel `.co` files from Tensile build output instead.

## Where to Find Individual .co Files

Tensile build intermediates (e.g. `build_tmp/NEW-V2/assembly/`) contain per-kernel `.co` and `.o` files that ARE raw ELFs with embedded metadata.

## Verified Kernarg Layout: HHS_BH (half-half-single, no batch)

This layout applies to `Cijk_Alik_Bljk_HHS_BH_MT*_MI16x16x16x1_SN_*` kernels on gfx1201:

```
Offset  Size  Name                    Notes
------  ----  ----                    -----
  0      8    Tensor2dSizeA           u64, = M*K for Alik
  8      8    Tensor2dSizeB           u64, = N*K for Bljk
 16      8    AddressD                ptr (output)
 24      8    AddressC                ptr (bias/accumulate input)
 32      8    AddressA                ptr
 40      8    AddressB                ptr
 48      4    Alpha                   f32 (HPA: compute in f32)
 52      4    Beta                    f32
 56      8    StridesD                2×u32 [stride_dim1, stride_batch]
 64      8    StridesC                2×u32
 72      8    StridesA                2×u32
 80      8    StridesB                2×u32
 88     12    SizesFree               3×u32 [sizeI, sizeJ, batchCount]
100      4    SizesSum                u32, = K
104      4    NumWorkGroups0          u32
108      4    NumWorkGroups1          u32
112      4    NumFullBlocks           u32
116      4    WgmRemainder1           u32
120      4    MagicNumberWgmRemainder1 u32
        ---
Total: 128 bytes (kernarg_segment_size)
```

**CRITICAL**: Pointer order is **D, C, A, B** — NOT A, B, D, C.

## Stride Conventions (Alik_Bljk contraction)

The index pattern in the kernel name encodes memory layout:
- `Alik`: A[l][i][k] → k is fastest-varying → stride_i = K, stride_batch = M*K
- `Bljk`: B[l][j][k] → k is fastest-varying → stride_j = K, stride_batch = N*K
- `Cijk`/`Dijk`: C[i][j][k] → j is fastest-varying → stride_i = N, stride_batch = M*N

Each Strides field is 2×u32: [stride_of_non-fastest_dim, stride_of_batch_dim].

## WorkGroup Mapping (WGM) Fields

```
MT0, MT1 = MacroTile dimensions (from kernel name, e.g. MT32x32)
WGM = WorkGroupMapping value (from kernel name suffix, e.g. WGM8)

NumWorkGroups0 = ceil(M / MT0)
NumWorkGroups1 = ceil(N / MT1)
NumFullBlocks  = NumWorkGroups1 / WGM
WgmRemainder1  = NumWorkGroups1 % WGM
MagicNumberWgmRemainder1 = magic_number(WgmRemainder1)
```

For WgmRemainder1=0: magic=0. For WgmRemainder1=1: magic=1. For others, compute the magic division constant.

## Launch Parameters

```
gridX  = NumWorkGroups0 * NumWorkGroups1 * batchCount
gridY  = 1
gridZ  = 1
blockX = (read .reqd_workgroup_size from metadata, or parse WG field from kernel name)
blockY = 1
blockZ = 1
```

The `WGx_y_z` field in the kernel name encodes the workgroup shape. For `WG16_2_1` with `WS32`, blockX = 32 threads. The safest approach is to read `.reqd_workgroup_size` from the .co metadata.

## Compilation Commands (from asm-new.sh)

```bash
# Assemble .s → .o
/opt/rocm/bin/amdclang++ -x assembler -target amdgcn-amd-amdhsa \
    -mcode-object-version=5 -mcpu=gfx1201 -mno-wavefrontsize64 \
    -c -o kernel.o kernel.s

# Link .o → .co
/opt/rocm/bin/amdclang++ -target amdgcn-amd-amdhsa \
    -Xlinker --build-id -o kernel.co kernel.o
```

Use `-mno-wavefrontsize64` for wave32 (RDNA4), `-mwavefrontsize64` for wave64 (CDNA).

## Loading and Launching from HIP

```cpp
hipModule_t mod;
hipModuleLoad(&mod, "kernel.co");

hipFunction_t func;
hipModuleGetFunction(&func, mod, "kernel_symbol_name");

uint8_t args[128];
// ... pack per layout above ...

size_t argSz = 128;
void* config[] = {
    HIP_LAUNCH_PARAM_BUFFER_POINTER, args,
    HIP_LAUNCH_PARAM_BUFFER_SIZE,    &argSz,
    HIP_LAUNCH_PARAM_END
};

hipModuleLaunchKernel(func, gridX,1,1, blockX,1,1, 0, nullptr, nullptr, (void**)config);
```

## Mistakes That Wasted Time

1. **Pointer order A,B,D,C instead of D,C,A,B** — caused error 700 (illegal memory access) or wrong results in 7 debug iterations
2. **Guessing layout from Tensile source code** — the preloadKernargs path in KernelWriterAssembly.py defines SGPR allocation order, but Signature.py emits metadata using `chain(preloaded, selfLoaded)` which interleaves them differently than the ContractionSolution.cpp host-side packing order
3. **Reading stride order from ContractionSolution.cpp** — that's the HOST side (rocblas library), not the kernel side. The kernel only sees what's at the metadata offsets
4. **Trying to parse CCOB bundles as ELF** — installed .co files are bundles, not raw ELFs
