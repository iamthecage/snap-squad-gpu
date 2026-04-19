# Device Memory Allocation in rocBLAS

For temporary device memory, rocBLAS uses a per-handle memory allocation with out-of-band management.

## Computational Functions Using Temporary Device Memory

The following functions use temporary device memory for operations like reductions or intermediate matrix blocks.

| Function Category | Functions | Use of Temporary Device Memory |
| :--- | :--- | :--- |
| **L1 Reduction** | `rocblas_Xasum`, `rocblas_Xdot`, `rocblas_Xmax`, `rocblas_Xmin`, `rocblas_Xnrm2`, `rocblas_dot_ex`, `rocblas_nrm2_ex` (including batched and strided_batched variants) | Reduction array |
| **L2 Functions** | `rocblas_Xgemv`, `rocblas_Xtbmv`, `rocblas_Xtpmv`, `rocblas_Xtrmv`, `rocblas_Xtrsv`, `rocblas_Xhemv`, `rocblas_Xsymv`, `rocblas_Xtrsv_ex` (including batched and strided_batched variants) | Result array before overwriting input; Column reductions for skinny transposed matrices |
| **L3 GEMM-based** | `rocblas_Xtrsm`, `rocblas_Xsymm`, `rocblas_Xsyrk`, `rocblas_Xsyr2k`, `rocblas_Xsyrkx`, `rocblas_Xtrmm`, `rocblas_Xhemm`, `rocblas_Xherk`, `rocblas_Xher2k`, `rocblas_Xherkx`, `rocblas_Xgemm`, `rocblas_gemm_ex`, `rocblas_Xtrtri` (including batched and strided_batched variants) | Block of matrix |

---

## Environment Variable for Preallocating Memory

### ROCBLAS_DEVICE_MEMORY_SIZE
This environment variable sets the amount of memory to preallocate.
- **> 0**: Sets the default handle device memory size to the specified size in bytes.
- **0 or Unset**: rocBLAS manages the device memory automatically. It uses a default size (typically 32MiB or 128MiB) and expands it when necessary.

---

## Memory Allocation Functions

### Functions for Manually Setting Memory Size
- `rocblas_set_device_memory_size`: Sets the size of the device memory managed by the handle.
- `rocblas_get_device_memory_size`: Returns the current device memory size allocated for the handle.
- `rocblas_is_user_managing_device_memory`: Returns true if the user has provided their own workspace via `rocblas_set_workspace`.

### Function for Setting a User-Owned Workspace
- `rocblas_set_workspace`: Sets a user-allocated device workspace for the handle. Once called, rocBLAS will no longer manage its own internal device memory for that handle.

### Functions for Determining Memory Requirements
- `rocblas_start_device_memory_size_query`: Starts a mode where subsequent kernel calls only calculate the optimal memory size rather than executing.
- `rocblas_stop_device_memory_size_query`: Ends the query mode and returns the maximum required memory size found.
- `rocblas_is_managing_device_memory`: Returns true if rocBLAS is currently managing device memory internally.

---

## Return Values for Insufficient Device Memory

If a handle is limited to a specific preallocated or manually allocated size, the following statuses may be returned if requirements are not met:

- `rocblas_status_memory_error`: Indicates there is insufficient device memory for a rocBLAS function to complete.
- `rocblas_status_perf_degraded`: Indicates that a slower algorithm was chosen because the optimal algorithm required more device memory than was available.

---

## Stream-Ordered Memory Allocation (Beta)

Stream-ordered allocation allows allocation (`hipMallocAsync`) and deallocation (`hipFreeAsync`) to happen in stream order, enabling applications to switch streams without explicit synchronization.

### ROCBLAS_STREAM_ORDER_ALLOC
- **> 0**: Enables stream-ordered memory allocation.
- **0 or Unset**: Uses standard `hipMalloc` and `hipFree`.

**Note:** This feature requires hardware/platform support for memory pools (`hipDeviceAttributeMemoryPoolsSupported`).