# rocBLAS Datatypes

This document provides a reference for the data types used in the rocBLAS library.

## rocblas_handle

**Definition:**
```c
typedef struct _rocblas_handle *rocblas_handle
```
**Description:**
`rocblas_handle` is a structure holding the rocBLAS library context. It must be initialized using `rocblas_create_handle()`, and the returned handle must be passed to all subsequent library function calls. It should be destroyed at the end using `rocblas_destroy_handle()`.

---

## rocblas_int

**Definition:**
```c
typedef int32_t rocblas_int
```
**Description:**
Used to specify whether `int32` is used for LP64 or `int64` is used for ILP64. This define should be considered deprecated as being supplanted by additional interfaces and was never tested.

---

## rocblas_stride

**Definition:**
```c
typedef int64_t rocblas_stride
```
**Description:**
Stride between matrices or vectors in `strided_batched` functions.

---

## rocblas_half

**Definition:**
```c
struct rocblas_half
```
**Description:**
Structure definition for `rocblas_half`, representing a 16-bit half-precision floating-point number.

---

## rocblas_bfloat16

**Definition:**
```c
struct rocblas_bfloat16
```
**Description:**
Struct to represent a 16-bit Brain floating-point number (bfloat16).

---

## rocblas_float_complex

**Definition:**
```c
struct rocblas_float_complex
```
**Description:**
Struct to represent a complex number with single-precision real and imaginary parts.

---

## rocblas_double_complex

**Definition:**
```c
struct rocblas_double_complex
```
**Description:**
Struct to represent a complex number with double-precision real and imaginary parts.
