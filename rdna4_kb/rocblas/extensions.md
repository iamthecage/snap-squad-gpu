# rocBLAS Extension Functions

This document provides a reference for rocBLAS extension functions. These functions are not part of the standard BLAS interface but provide additional functionality, such as mixed-precision operations and specialized matrix updates.

## Extended Precision GEMM (gemm_ex)

These functions support mixed-precision floating-point and integer types by explicitly specifying the data types of the matrices and the computation.

### rocblas_gemm_ex

**Definition:**
```c
rocblas_status rocblas_gemm_ex(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void*       A,
    rocblas_datatype  a_type,
    rocblas_int       lda,
    const void*       B,
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    const void*       beta,
    const void*       C,
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    void*             D,
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    uint32_t          solution_index,
    uint32_t          flags)
```

**Description:**
Performs the matrix-matrix multiplication $D = \alpha \cdot op(A) \cdot op(B) + \beta \cdot C$, allowing for different data types for inputs, outputs, and internal accumulation.

---

### rocblas_gemm_batched_ex

**Definition:**
```c
rocblas_status rocblas_gemm_batched_ex(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void* const A[],
    rocblas_datatype  a_type,
    rocblas_int       lda,
    const void* const B[],
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    const void*       beta,
    const void* const C[],
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    void* const       D[],
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_int       batch_count,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    uint32_t          solution_index,
    uint32_t          flags)
```

---

### rocblas_gemm_strided_batched_ex

**Definition:**
```c
rocblas_status rocblas_gemm_strided_batched_ex(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void*       A,
    rocblas_datatype  a_type,
    rocblas_int       lda,
    rocblas_stride    stride_a,
    const void*       B,
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    rocblas_stride    stride_b,
    const void*       beta,
    const void*       C,
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    rocblas_stride    stride_c,
    void*             D,
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_stride    stride_d,
    rocblas_int       batch_count,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    uint32_t          solution_index,
    uint32_t          flags)
```

---

## General Matrix-Matrix Triangular (gemmt)

### rocblas_Xgemmt

**Description:**
Performs a matrix-matrix multiplication $C = \alpha \cdot op(A) \cdot op(B) + \beta \cdot C$, but only updates the upper or lower triangular part of matrix $C$.

**Prototypes:**
```c
rocblas_status rocblas_sgemmt(rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, rocblas_operation transB, rocblas_int n, rocblas_int k, const float* alpha, const float* A, rocblas_int lda, const float* B, rocblas_int ldb, const float* beta, float* C, rocblas_int ldc);

rocblas_status rocblas_dgemmt(rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, rocblas_operation transB, rocblas_int n, rocblas_int k, const double* alpha, const double* A, rocblas_int lda, const double* B, rocblas_int ldb, const double* beta, double* C, rocblas_int ldc);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## Extended Precision TRSM (trsm_ex)

Provides triangular solve with support for additional performance features or mixed precision.

### rocblas_trsm_ex

**Definition:**
```c
rocblas_status rocblas_trsm_ex(
    rocblas_handle    handle,
    rocblas_side      side,
    rocblas_fill      uplo,
    rocblas_operation transA,
    rocblas_diagonal  diag,
    rocblas_int       m,
    rocblas_int       n,
    const void*       alpha,
    const void*       A,
    rocblas_int       lda,
    void*             B,
    rocblas_int       ldb,
    const void*       invA,
    rocblas_int       invA_size,
    rocblas_datatype  compute_type)
```

---

## Level 1 Extensions

Extensions to Level 1 BLAS including mixed precision versions of standard operations.

- **rocblas_axpy_ex**: $y = \alpha x + y$ with explicit data types.
- **rocblas_dot_ex**: Dot product with explicit data types and accumulation types.
- **rocblas_nrm2_ex**: Vector norm with explicit data types.
- **rocblas_rot_ex**: Plane rotation with explicit data types.
- **rocblas_scal_ex**: Scale vector with explicit data types.

---

## Numerical Check Functions

These functions check for numerical abnormalities (NaN, Inf, Denormal) in matrices or vectors. These are primarily for debugging.

### rocblas_X_check_numerics

**Description:**
Checks a vector or matrix for non-finite values. If found, it returns `rocblas_status_check_numerics_fail`.

**Examples:**
```c
rocblas_status rocblas_scheck_numerics(const char* name, rocblas_handle handle, rocblas_int m, rocblas_int n, float* A, rocblas_int lda, rocblas_stride stride_a, rocblas_int batch_count);

rocblas_status rocblas_dcheck_numerics(const char* name, rocblas_handle handle, rocblas_int m, rocblas_int n, double* A, rocblas_int lda, rocblas_stride stride_a, rocblas_int batch_count);
```

---

## Extension Constants and Parameters

- **a_type, b_type, c_type, d_type**: The `rocblas_datatype` for the respective matrices.
- **compute_type**: The `rocblas_datatype` used for internal accumulation and intermediate calculations.
- **algo**: The `rocblas_gemm_algo` used to select specific kernel implementations.
- **solution_index**: Specific solution ID to use (if `algo` is `rocblas_gemm_algo_solution_index`).
- **flags**: Bitmask of `rocblas_gemm_flags` for specialized behavior.