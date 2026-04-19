# rocBLAS Level-3 Functions

This document provides a reference for Level-3 BLAS functions in the rocBLAS library, which perform matrix-matrix operations. These functions support the ILP64 interface (with `_64` suffix) and offer standard, batched, and strided_batched variants.

## Summary Table

| Function Category | Operation Description |
| :--- | :--- |
| **Xgemm** | General matrix-matrix multiplication: $C = \alpha op(A)op(B) + \beta C$ |
| **Xsymm** | Symmetric matrix-matrix multiplication |
| **Xhemm** | Hermitian matrix-matrix multiplication |
| **Xsyrk** | Symmetric rank-k update: $C = \alpha AA^T + \beta C$ |
| **Xherk** | Hermitian rank-k update: $C = \alpha AA^H + \beta C$ |
| **Xsyr2k** | Symmetric rank-2k update: $C = \alpha AB^T + \alpha BA^T + \beta C$ |
| **Xher2k** | Hermitian rank-2k update: $C = \alpha AB^H + \bar{\alpha} BA^H + \beta C$ |
| **Xtrmm** | Triangular matrix-matrix multiplication: $B = \alpha op(A)B$ or $B = \alpha B op(A)$ |
| **Xtrsm** | Triangular solve: $op(A)X = \alpha B$ or $X op(A) = \alpha B$ |
| **Xgeam** | General matrix addition: $C = \alpha op(A) + \beta op(B)$ |
| **Xdgmm** | Diagonal matrix-matrix multiplication: $C = A \times diag(x)$ or $C = diag(x) \times A$ |

---

## 1. rocblas_Xgemm

General matrix-matrix multiplication. Standard `rocblas_Xgemm` supports `f16` (`hgemm`), `f32` (`sgemm`), `f64` (`dgemm`), `f32_c` (`cgemm`), and `f64_c` (`zgemm`). For `bf16`, `i8`, and FP8 types, use `rocblas_gemm_ex` (see extensions.md).

**Prototypes:**
```c
rocblas_status rocblas_sgemm(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const float *alpha, const float *A, rocblas_int lda, const float *B, rocblas_int ldb, const float *beta, float *C, rocblas_int ldc);

rocblas_status rocblas_dgemm(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const double *alpha, const double *A, rocblas_int lda, const double *B, rocblas_int ldb, const double *beta, double *C, rocblas_int ldc);

rocblas_status rocblas_hgemm(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k, const rocblas_half *alpha, const rocblas_half *A, rocblas_int lda, const rocblas_half *B, rocblas_int ldb, const rocblas_half *beta, rocblas_half *C, rocblas_int ldc);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 2. rocblas_Xsymm

Symmetric matrix-matrix multiplication.

**Prototypes:**
```c
rocblas_status rocblas_ssymm(rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_int m, rocblas_int n, const float *alpha, const float *A, rocblas_int lda, const float *B, rocblas_int ldb, const float *beta, float *C, rocblas_int ldc);

rocblas_status rocblas_dsymm(rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_int m, rocblas_int n, const double *alpha, const double *A, rocblas_int lda, const double *B, rocblas_int ldb, const double *beta, double *C, rocblas_int ldc);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 3. rocblas_Xhemm

Hermitian matrix-matrix multiplication (complex only).

**Prototypes:**
```c
rocblas_status rocblas_chemm(rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_int m, rocblas_int n, const rocblas_float_complex *alpha, const rocblas_float_complex *A, rocblas_int lda, const rocblas_float_complex *B, rocblas_int ldb, const rocblas_float_complex *beta, rocblas_float_complex *C, rocblas_int ldc);
```

---

## 4. rocblas_Xsyrk

Symmetric rank-k update.

**Prototypes:**
```c
rocblas_status rocblas_ssyrk(rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, rocblas_int n, rocblas_int k, const float *alpha, const float *A, rocblas_int lda, const float *beta, float *C, rocblas_int ldc);
```

---

## 5. rocblas_Xherk

Hermitian rank-k update (complex only).

**Prototypes:**
```c
rocblas_status rocblas_cherk(rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, rocblas_int n, rocblas_int k, const float *alpha, const rocblas_float_complex *A, rocblas_int lda, const float *beta, rocblas_float_complex *C, rocblas_int ldc);
```

---

## 6. rocblas_Xsyr2k

Symmetric rank-2k update.

**Prototypes:**
```c
rocblas_status rocblas_ssyr2k(rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, rocblas_int n, rocblas_int k, const float *alpha, const float *A, rocblas_int lda, const float *B, rocblas_int ldb, const float *beta, float *C, rocblas_int ldc);
```

---

## 7. rocblas_Xher2k

Hermitian rank-2k update (complex only).

**Prototypes:**
```c
rocblas_status rocblas_cher2k(rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, rocblas_int n, rocblas_int k, const rocblas_float_complex *alpha, const rocblas_float_complex *A, rocblas_int lda, const rocblas_float_complex *B, rocblas_int ldb, const float *beta, rocblas_float_complex *C, rocblas_int ldc);
```

---

## 8. rocblas_Xtrmm

Triangular matrix-matrix multiplication.

**Prototypes:**
```c
rocblas_status rocblas_strmm(rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_operation transA, rocblas_diagonal diag, rocblas_int m, rocblas_int n, const float *alpha, const float *A, rocblas_int lda, float *B, rocblas_int ldb);
```

---

## 9. rocblas_Xtrsm

Triangular solve with multiple right-hand sides.

**Prototypes:**
```c
rocblas_status rocblas_strsm(rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_operation transA, rocblas_diagonal diag, rocblas_int m, rocblas_int n, const float *alpha, const float *A, rocblas_int lda, float *B, rocblas_int ldb);

rocblas_status rocblas_dtrsm(rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_operation transA, rocblas_diagonal diag, rocblas_int m, rocblas_int n, const double *alpha, const double *A, rocblas_int lda, double *B, rocblas_int ldb);
```

---

## 10. rocblas_Xgeam

General matrix addition / transformation: $C = \alpha op(A) + \beta op(B)$.

**Prototypes:**
```c
rocblas_status rocblas_sgeam(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, rocblas_int m, rocblas_int n, const float *alpha, const float *A, rocblas_int lda, const float *beta, const float *B, rocblas_int ldb, float *C, rocblas_int ldc);
```

---

## 11. rocblas_Xdgmm

Diagonal matrix-matrix multiplication.

**Prototypes:**
```c
rocblas_status rocblas_sdgmm(rocblas_handle handle, rocblas_side side, rocblas_int m, rocblas_int n, const float *A, rocblas_int lda, const float *x, rocblas_int incx, float *C, rocblas_int ldc);
```

---

## Common Parameters for Level-3

- **side**: `rocblas_side_left` (A is on the left) or `rocblas_side_right` (A is on the right).
- **transA / transB**: Matrix transformation (none, transpose, or conjugate transpose).
- **uplo**: Whether the upper or lower triangle of a symmetric/triangular matrix is used.
- **diag**: `rocblas_diagonal_unit` (diagonal elements are 1) or `rocblas_diagonal_non_unit`.
- **m**: Number of rows of matrix C.
- **n**: Number of columns of matrix C.
- **k**: Number of columns of A / rows of B (inner dimension).
- **lda / ldb / ldc**: Leading dimensions of matrices A, B, and C respectively.
- **alpha / beta**: Scalars used in the linear combination.