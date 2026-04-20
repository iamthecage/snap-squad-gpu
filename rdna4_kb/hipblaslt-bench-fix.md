# hipblaslt-bench Fix (ROCm 7.2.1 / gfx1201)

## Problem
- `/opt/rocm/bin/hipblaslt-bench` built from develop branch has origami ABI mismatch with installed `libhipblaslt.so` (rocm-7.2.1)
- 7 undefined origami symbols (is_hardware_supported, rank_configs, streamk functions, etc.)

## Solution
- Built `liborigami_shim.so` from the rocm-7.2.1 tag source tree's origami static lib
- LD_PRELOAD it when running the installed bench binary
- Wrapper at `~/benchmarks/hipblaslt-bench`

## Build recipe (if rebuild needed)
```bash
cd ~/hipblaslt_build/projects/hipblaslt
rm -rf build && mkdir build && cd build
cmake .. \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang \
  -DGPU_TARGETS=gfx1201 \
  -DCMAKE_BUILD_TYPE=Release \
  -DHIPBLASLT_ENABLE_HOST=ON \
  -DHIPBLASLT_ENABLE_CLIENT=ON \
  -DHIPBLASLT_ENABLE_DEVICE=OFF \
  -DHIPBLASLT_ENABLE_ROCROLLER=OFF \
  -DHIPBLASLT_ENABLE_SAMPLES=OFF
make -j$(nproc) hipblaslt-bench
# Create shim:
/opt/rocm/bin/amdclang++ -shared -o liborigami_shim.so \
  -Wl,--whole-archive origami/liborigami.a -Wl,--no-whole-archive \
  -L/opt/rocm/lib -lamdhip64
cp liborigami_shim.so ~/liborigami_shim.so
```

## Key gotchas
- Must use `-DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++` (cmake defaults to g++ which can't do --offload-arch)
- Must use `-DGPU_TARGETS=gfx1201` (not AMDGPU_TARGETS; without it, builds for 14 archs = very slow)
- Cannot build bench against installed libhipblaslt.so alone — tensilelite-host is an OBJECT lib not exported
- Cannot use our freshly-built libhipblaslt.so with installed Tensile .dat files (segfault - format mismatch)
- LD_PRELOAD shim is the correct approach: uses installed bench + installed lib + our origami symbols
