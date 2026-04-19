# rocBLAS Level-2 Functions

This document provides a reference for Level-2 BLAS functions in the rocBLAS library, which perform matrix-vector operations. These functions support the ILP64 interface (with `_64` suffix).

## Summary Table

| Function Category | Operation Description |
| :--- | :--- |
| **Xgemv** | General matrix-vector multiplication: $y = \alpha Ax + \beta y$ |
| **Xgbmv** | General banded matrix-vector multiplication |
| **Xhemv** | Hermitian matrix-vector multiplication |
| **Xhbmv** | Hermitian banded matrix-vector multiplication |
| **Xhpmv** | Hermitian packed matrix-vector multiplication |
| **Xsymv** | Symmetric matrix-vector multiplication |
| **Xsbmv** | Symmetric banded matrix-vector multiplication |
| **Xspmv** | Symmetric packed matrix-vector multiplication |
| **Xtrmv** | Triangular matrix-vector multiplication |
| **Xtbmv** | Triangular banded matrix-vector multiplication |
| **Xtpmv** | Triangular packed matrix-vector multiplication |
| **Xtrsv** | Triangular solve: $Ax = b$ |
| **Xtbsv** | Triangular banded solve |
| **Xtpsv** | Triangular packed solve |
| **Xger** | Rank-1 update: $A = \alpha xy^T + A$ (real) |
| **Xgeru / Xgerc** | Rank-1 update: Unconjugated / Conjugated (complex) |
| **Xher / Xher2** | Hermitian Rank-1 / Rank-2 update |
| **Xhpr / Xhpr2** | Hermitian packed Rank-1 / Rank-2 update |
| **Xsyr / Xsyr2** | Symmetric Rank-1 / Rank-2 update |
| **Xspr / Xspr2** | Symmetric packed Rank-1 / Rank-2 update |

---

## 1. rocblas_Xgemv

General matrix-vector multiplication.

**Prototypes:**
```c
rocblas_status rocblas_sgemv(rocblas_handle handle, rocblas_operation trans, rocblas_int m, rocblas_int n, const float *alpha, const float *A, rocblas_int lda, const float *x, rocblas_int incx, const float *beta, float *y, rocblas_int incy);
rocblas_status rocblas_dgemv(rocblas_handle handle, rocblas_operation trans, rocblas_int m, rocblas_int n, const double *alpha, const double *A, rocblas_int lda, const double *x, rocblas_int incx, const double *beta, double *y, rocblas_int incy);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 2. rocblas_Xsymv

Symmetric matrix-vector multiplication.

**Prototypes:**
```c
rocblas_status rocblas_ssymv(rocblas_handle handle, rocblas_fill uplo, rocblas_int n, const float *alpha, const float *A, rocblas_int lda, const float *x, rocblas_int incx, const float *beta, float *y, rocblas_int incy);
rocblas_status rocblas_dsymv(rocblas_handle handle, rocblas_fill uplo, rocblas_int n, const double *alpha, const double *A, rocblas_int lda, const double *x, rocblas_int incx, const double *beta, double *y, rocblas_int incy);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 3. rocblas_Xhemv

Hermitian matrix-vector multiplication (complex only).

**Prototypes:**
```c
rocblas_status rocblas_chemv(rocblas_handle handle, rocblas_fill uplo, rocblas_int n, const rocblas_float_complex *alpha, const rocblas_float_complex *A, rocblas_int lda, const rocblas_float_complex *x, rocblas_int incx, const rocblas_float_complex *beta, rocblas_float_complex *y, rocblas_int incy);
rocblas_status rocblas_zhemv(rocblas_handle handle, rocblas_fill uplo, rocblas_int n, const rocblas_double_complex *alpha, const rocblas_double_complex *A, rocblas_int lda, const rocblas_double_complex *x, rocblas_int incx, const rocblas_double_complex *beta, rocblas_double_complex *y, rocblas_int incy);
```

---

## 4. rocblas_Xtrmv

Triangular matrix-vector multiplication.

**Prototypes:**
```c
rocblas_status rocblas_strmv(rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, rocblas_diagonal diag, rocblas_int n, const float *A, rocblas_int lda, float *x, rocblas_int incx);
rocblas_status rocblas_dtrmv(rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, rocblas_diagonal diag, rocblas_int n, const double *A, rocblas_int lda, double *x, rocblas_int incx);
```

---

## 5. rocblas_Xtrsv

Triangular solve: $Ax = b$, where $x$ is overwritten on $b$.

**Prototypes:**
```c
rocblas_status rocblas_strsv(rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, rocblas_diagonal diag, rocblas_int n, const float *A, rocblas_int lda, float *x, rocblas_int incx);
rocblas_status rocblas_dtrsv(rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, rocblas_diagonal diag, rocblas_int n, const double *A, rocblas_int lda, double *x, rocblas_int incx);
```

---

## 6. rocblas_Xger / Xgeru / Xgerc

Rank-1 updates. `ger` for real, `geru` for complex unconjugated, `gerc` for complex conjugated.

**Prototypes:**
```c
rocblas_status rocblas_sger(rocblas_handle handle, rocblas_int m, rocblas_int n, const float *alpha, const float *x, rocblas_int incx, const float *y, rocblas_int incy, float *A, rocblas_int lda);
rocblas_status rocblas_cgeru(rocblas_handle handle, rocblas_int m, rocblas_int n, const rocblas_float_complex *alpha, const rocblas_float_complex *x, rocblas_int incx, const rocblas_float_complex *y, rocblas_int incy, rocblas_float_complex *A, rocblas_int lda);
```

---

## 7. rocblas_Xsyr / Xsyr2

Symmetric Rank-1 ($A = \alpha xx^T + A$) and Rank-2 ($A = \alpha xy^T + \alpha yx^T + A$) updates.

**Prototypes:**
```c
rocblas_status rocblas_ssyr(rocblas_handle handle, rocblas_fill uplo, rocblas_int n, const float *alpha, const float *x, rocblas_int incx, float *A, rocblas_int lda);
rocblas_status rocblas_dsyr2(rocblas_handle handle, rocblas_fill uplo, rocblas_int n, const double *alpha, const double *x, rocblas_int incx, const double *y, rocblas_int incy, double *A, rocblas_int lda);
```

---

## 8. Banded and Packed Variants (Summary)

The following functions operate on matrices stored in banded or packed formats.

- **Xgbmv**: `rocblas_sgbmv`, `rocblas_dgbmv` (General banded)
- **Xsbmv**: `rocblas_ssbmv`, `rocblas_dsbmv` (Symmetric banded)
- **Xhbmv**: `rocblas_chbmv`, `rocblas_zhbmv` (Hermitian banded)
- **Xtbmv**: `rocblas_stbmv`, `rocblas_dtbmv` (Triangular banded)
- **Xtbsv**: `rocblas_stbsv`, `rocblas_dtbsv` (Triangular banded solve)
- **Xspmv**: `rocblas_sspmv`, `rocblas_dspmv` (Symmetric packed)
- **Xhpmv**: `rocblas_chpmv`, `rocblas_zhpmv` (Hermitian packed)
- **Xtpmv**: `rocblas_stpmv`, `rocblas_dtpmv` (Triangular packed)
- **Xtpsv**: `rocblas_stpsv`, `rocblas_dtpsv` (Triangular packed solve)
- **Xspr / Xspr2**: `rocblas_sspr`, `rocblas_sspr2` (Symmetric packed Rank-1/2)
- **Xhpr / Xhpr2**: `rocblas_chpr`, `rocblas_chpr2` (Hermitian packed Rank-1/2)

---

## Common Parameters for Level-2

- **uplo**: `rocblas_fill_upper` or `rocblas_fill_lower`.
- **trans**: `rocblas_operation_none`, `rocblas_operation_transpose`, or `rocblas_operation_conjugate_transpose`.
- **diag**: `rocblas_diagonal_unit` or `rocblas_diagonal_non_unit`.
- **m**: Number of rows of matrix A.
- **n**: Number of columns of matrix A.
- **lda**: Leading dimension of matrix A.
- **kl / ku**: Number of sub-diagonals / super-diagonals (for banded matrices).