# rocBLAS Level-1 Functions

This document provides a reference for Level-1 BLAS functions in the rocBLAS library, which perform scalar, vector, and vector-vector operations. These functions support the ILP64 interface (with `_64` suffix).

## Summary Table

| Function Category | Operation Description |
| :--- | :--- |
| **iXamax** | Find the index of the element with maximum magnitude. |
| **iXamin** | Find the index of the element with minimum magnitude. |
| **Xasum** | Compute the sum of the magnitudes of elements. |
| **Xaxpy** | Compute `y := alpha * x + y`. |
| **Xcopy** | Copy vector `x` to vector `y` (`y := x`). |
| **Xdot** | Compute the dot product of two vectors (real/complex). |
| **Xnrm2** | Compute the Euclidean norm (L2 norm) of a vector. |
| **Xrot** | Apply a Given's rotation to two vectors. |
| **Xrotg** | Construct a Given's rotation. |
| **Xrotm** | Apply a modified Given's rotation. |
| **Xrotmg** | Construct a modified Given's rotation. |
| **Xscal** | Scale a vector by a scalar (`x := alpha * x`). |
| **Xswap** | Interchange the elements of two vectors. |

---

## Common Parameter Definitions

- **handle**: `rocblas_handle` context queue.
- **n**: Number of elements in the vector(s).
- **incx / incy**: Stride between consecutive elements of vectors `x` and `y`.
- **stridex / stridey**: Pointer increment between one instance and the next in a batch.
- **batch_count**: Number of instances in a batch.
- **result**: Host or device pointer where the scalar result is stored (depending on pointer mode).

---

## 1. rocblas_iXamax

Finds the first index of the element of maximum magnitude.

**Prototypes:**
```c
rocblas_status rocblas_isamax(rocblas_handle handle, rocblas_int n, const float *x, rocblas_int incx, rocblas_int *result);
rocblas_status rocblas_idamax(rocblas_handle handle, rocblas_int n, const double *x, rocblas_int incx, rocblas_int *result);
rocblas_status rocblas_icamax(rocblas_handle handle, rocblas_int n, const rocblas_float_complex *x, rocblas_int incx, rocblas_int *result);
rocblas_status rocblas_izamax(rocblas_handle handle, rocblas_int n, const rocblas_double_complex *x, rocblas_int incx, rocblas_int *result);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 2. rocblas_iXamin

Finds the first index of the element of minimum magnitude.

**Prototypes:**
```c
rocblas_status rocblas_isamin(rocblas_handle handle, rocblas_int n, const float *x, rocblas_int incx, rocblas_int *result);
rocblas_status rocblas_idamin(rocblas_handle handle, rocblas_int n, const double *x, rocblas_int incx, rocblas_int *result);
rocblas_status rocblas_icamin(rocblas_handle handle, rocblas_int n, const rocblas_float_complex *x, rocblas_int incx, rocblas_int *result);
rocblas_status rocblas_izamin(rocblas_handle handle, rocblas_int n, const rocblas_double_complex *x, rocblas_int incx, rocblas_int *result);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 3. rocblas_Xasum

Computes the sum of magnitudes of elements (L1 norm).

**Prototypes:**
```c
rocblas_status rocblas_sasum(rocblas_handle handle, rocblas_int n, const float *x, rocblas_int incx, float *result);
rocblas_status rocblas_dasum(rocblas_handle handle, rocblas_int n, const double *x, rocblas_int incx, double *result);
rocblas_status rocblas_scasum(rocblas_handle handle, rocblas_int n, const rocblas_float_complex *x, rocblas_int incx, float *result);
rocblas_status rocblas_dzasum(rocblas_handle handle, rocblas_int n, const rocblas_double_complex *x, rocblas_int incx, double *result);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 4. rocblas_Xaxpy

Computes `y := alpha * x + y`.

**Prototypes:**
```c
rocblas_status rocblas_saxpy(rocblas_handle handle, rocblas_int n, const float *alpha, const float *x, rocblas_int incx, float *y, rocblas_int incy);
rocblas_status rocblas_daxpy(rocblas_handle handle, rocblas_int n, const double *alpha, const double *x, rocblas_int incx, double *y, rocblas_int incy);
rocblas_status rocblas_haxpy(rocblas_handle handle, rocblas_int n, const rocblas_half *alpha, const rocblas_half *x, rocblas_int incx, rocblas_half *y, rocblas_int incy);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 5. rocblas_Xcopy

Copies vector `x` to `y`.

**Prototypes:**
```c
rocblas_status rocblas_scopy(rocblas_handle handle, rocblas_int n, const float *x, rocblas_int incx, float *y, rocblas_int incy);
rocblas_status rocblas_dcopy(rocblas_handle handle, rocblas_int n, const double *x, rocblas_int incx, double *y, rocblas_int incy);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 6. rocblas_Xdot

Computes the dot product of two vectors. `dotu` is the unconjugated dot product; `dotc` is the conjugated dot product (for complex).

**Prototypes:**
```c
rocblas_status rocblas_sdot(rocblas_handle handle, rocblas_int n, const float *x, rocblas_int incx, const float *y, rocblas_int incy, float *result);
rocblas_status rocblas_ddot(rocblas_handle handle, rocblas_int n, const double *x, rocblas_int incx, const double *y, rocblas_int incy, double *result);
rocblas_status rocblas_cdotu(rocblas_handle handle, rocblas_int n, const rocblas_float_complex *x, rocblas_int incx, const rocblas_float_complex *y, rocblas_int incy, rocblas_float_complex *result);
rocblas_status rocblas_cdotc(rocblas_handle handle, rocblas_int n, const rocblas_float_complex *x, rocblas_int incx, const rocblas_float_complex *y, rocblas_int incy, rocblas_float_complex *result);
```
*Variants available: `_batched`, `_strided_batched`, `_hdot` (half), `_bfdot` (bfloat16).*

---

## 7. rocblas_Xnrm2

Computes the Euclidean (L2) norm.

**Prototypes:**
```c
rocblas_status rocblas_snrm2(rocblas_handle handle, rocblas_int n, const float *x, rocblas_int incx, float *result);
rocblas_status rocblas_dnrm2(rocblas_handle handle, rocblas_int n, const double *x, rocblas_int incx, double *result);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 8. rocblas_Xrot

Applies Given's rotation:
`x_i = c * x_i + s * y_i`
`y_i = -s * x_i + c * y_i`

**Prototypes:**
```c
rocblas_status rocblas_srot(rocblas_handle handle, rocblas_int n, float *x, rocblas_int incx, float *y, rocblas_int incy, const float *c, const float *s);
rocblas_status rocblas_drot(rocblas_handle handle, rocblas_int n, double *x, rocblas_int incx, double *y, rocblas_int incy, const double *c, const double *s);
```
*Variants available: `_batched`, `_strided_batched`, `_csrot` (complex-real), `_zdrot`.*

---

## 9. rocblas_Xrotg

Constructs the Given's rotation for vector `(a, b)`.

**Prototypes:**
```c
rocblas_status rocblas_srotg(rocblas_handle handle, float *a, float *b, float *c, float *s);
rocblas_status rocblas_drotg(rocblas_handle handle, double *a, double *b, double *c, double *s);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 10. rocblas_Xrotm / Xrotmg

Modified Given's rotation construction (`rotmg`) and application (`rotm`).

**Prototypes:**
```c
rocblas_status rocblas_srotm(rocblas_handle handle, rocblas_int n, float *x, rocblas_int incx, float *y, rocblas_int incy, const float *param);
rocblas_status rocblas_srotmg(rocblas_handle handle, float *d1, float *d2, float *x1, const float *y1, float *param);
```
*Note: `param` is a 5-element vector defining the rotation matrix.*

---

## 11. rocblas_Xscal

Scales vector `x` by scalar `alpha`.

**Prototypes:**
```c
rocblas_status rocblas_sscal(rocblas_handle handle, rocblas_int n, const float *alpha, float *x, rocblas_int incx);
rocblas_status rocblas_dscal(rocblas_handle handle, rocblas_int n, const double *alpha, double *x, rocblas_int incx);
rocblas_status rocblas_csscal(rocblas_handle handle, rocblas_int n, const float *alpha, rocblas_float_complex *x, rocblas_int incx);
```
*Variants available: `_batched`, `_strided_batched`.*

---

## 12. rocblas_Xswap

Interchanges vectors `x` and `y`.

**Prototypes:**
```c
rocblas_status rocblas_sswap(rocblas_handle handle, rocblas_int n, float *x, rocblas_int incx, float *y, rocblas_int incy);
rocblas_status rocblas_dswap(rocblas_handle handle, rocblas_int n, double *x, rocblas_int incx, double *y, rocblas_int incy);
```
*Variants available: `_batched`, `_strided_batched`.*