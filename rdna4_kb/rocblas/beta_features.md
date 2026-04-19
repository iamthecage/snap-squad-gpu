# rocBLAS Beta Features

This document provides a reference for the beta features in the rocBLAS library. To allow for future growth and changes, these features are not subject to the same level of backwards compatibility as the normal rocBLAS API and may be changed or removed in future releases.

**Requirements:** To use these features, you must define `ROCBLAS_BETA_FEATURES_API` before including `rocblas.h`.

---

## GEMM Solution Query Functions

These functions allow users to query the indices of all solutions (kernels) that can solve a particular GEMM operation. This is useful for performance tuning or selecting specific implementations.

### rocblas_gemm_ex_get_solutions

**Definition:**
```c
rocblas_status rocblas_gemm_ex_get_solutions(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void*       a,
    rocblas_datatype  a_type,
    rocblas_int       lda,
    const void*       b,
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    const void*       beta,
    const void*       c,
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    void*             d,
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    uint32_t          flags,
    rocblas_int*      list_array,
    rocblas_int*      list_size)
```

**Description:**
Gets the indices for all solutions that can solve a corresponding call to `gemm_ex`. If `list_array` is NULL, `list_size` will be filled with the total number of solutions. If `list_array` is not NULL, it will be filled with up to `list_size` solution indices.

---

### rocblas_gemm_ex_get_solutions_by_type

**Definition:**
```c
rocblas_status rocblas_gemm_ex_get_solutions_by_type(
    rocblas_handle   handle,
    rocblas_datatype input_type,
    rocblas_datatype output_type,
    rocblas_datatype compute_type,
    uint32_t         flags,
    rocblas_int*     list_array,
    rocblas_int*     list_size)
```

**Description:**
Gets indices for all solutions that match the given data types for `gemm_ex`.

---

### rocblas_gemm_batched_ex_get_solutions

**Definition:**
```c
rocblas_status rocblas_gemm_batched_ex_get_solutions(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void*       a,
    rocblas_datatype  a_type,
    rocblas_int       lda,
    const void*       b,
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    const void*       beta,
    const void*       c,
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    void*             d,
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_int       batch_count,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    uint32_t          flags,
    rocblas_int*      list_array,
    rocblas_int*      list_size)
```

---

### rocblas_gemm_strided_batched_ex_get_solutions

**Definition:**
```c
rocblas_status rocblas_gemm_strided_batched_ex_get_solutions(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void*       a,
    rocblas_datatype  a_type,
    rocblas_int       lda,
    rocblas_stride    stride_a,
    const void*       b,
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    rocblas_stride    stride_b,
    const void*       beta,
    const void*       c,
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    rocblas_stride    stride_c,
    void*             d,
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_stride    stride_d,
    rocblas_int       batch_count,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    uint32_t          flags,
    rocblas_int*      list_array,
    rocblas_int*      list_size)
```

---

## Graph Support for rocBLAS

Most rocBLAS functions can be captured into a graph node via HIP Graph Management APIs. 

**Usage Example:**
```c
hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
rocblas_function(handle, ...);
hipStreamEndCapture(stream, &graph);
```

**Requirements:**
- Graph support requires asynchronous HIP APIs.
- Users must enable **stream-ordered memory allocation**.
- Allocated host and device memory are stored in the handle and freed upon handle destruction.

### Functions Unsupported with Graph Capture

The following functions are currently **unsupported** with HIP Graph capture:
- **Level-1 Functions** in `rocblas_pointer_mode_host`: `dot`, `asum`, `nrm2`, `imax`, `imin`. (These enforce synchronization to return results to the host).
- **Level-3 and BLAS-EX functions** in `rocblas_pointer_mode_device`.

---

## HIP Graph Known Issues

- **Windows Platform:** Batched functions (Level-1, Level-2, and Level-3) may produce incorrect results when used with HIP Graph capture.