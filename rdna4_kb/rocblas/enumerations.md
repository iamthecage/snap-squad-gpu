# rocBLAS Enumerations

This document provides a reference for the enumeration types used in the rocBLAS library. Enumeration constants have numbering consistent with CBLAS, ACML, and most standard C BLAS libraries where applicable.

---

## rocblas_operation

**Definition:**
```c
enum rocblas_operation
```
**Description:**
Used to specify whether a matrix is to be transposed or not.

**Values:**
- `rocblas_operation_none`: Operate with the matrix.
- `rocblas_operation_transpose`: Operate with the transpose of the matrix.
- `rocblas_operation_conjugate_transpose`: Operate with the conjugate transpose of the matrix.

---

## rocblas_fill

**Definition:**
```c
enum rocblas_fill
```
**Description:**
Used by Hermitian, symmetric, and triangular matrix routines to specify whether the upper or lower triangle is being referenced.

**Values:**
- `rocblas_fill_upper`: Upper triangle.
- `rocblas_fill_lower`: Lower triangle.
- `rocblas_fill_full`: Full matrix (where applicable).

---

## rocblas_diagonal

**Definition:**
```c
enum rocblas_diagonal
```
**Description:**
Used by triangular matrix routines to specify whether the matrix is unit triangular.

**Values:**
- `rocblas_diagonal_non_unit`: Non-unit triangular.
- `rocblas_diagonal_unit`: Unit triangular.

---

## rocblas_side

**Definition:**
```c
enum rocblas_side
```
**Description:**
Indicates the side matrix A is located relative to matrix B during multiplication.

**Values:**
- `rocblas_side_left`: Multiply general matrix by symmetric, Hermitian, or triangular matrix on the left.
- `rocblas_side_right`: Multiply general matrix by symmetric, Hermitian, or triangular matrix on the right.
- `rocblas_side_both`: Both sides (internal/special use).

---

## rocblas_status

**Definition:**
```c
enum rocblas_status
```
**Description:**
rocBLAS status codes definition for error handling.

**Values:**
- `rocblas_status_success`: Success.
- `rocblas_status_invalid_handle`: Handle not initialized, invalid, or null.
- `rocblas_status_not_implemented`: Function is not implemented.
- `rocblas_status_invalid_pointer`: Invalid pointer argument.
- `rocblas_status_invalid_size`: Invalid size argument.
- `rocblas_status_memory_error`: Failed internal memory allocation, copy, or deallocation.
- `rocblas_status_internal_error`: Other internal library failure.
- `rocblas_status_perf_degraded`: Performance degraded due to low device memory.
- `rocblas_status_size_query_mismatch`: Unmatched start/stop size query.
- `rocblas_status_size_increased`: Queried device memory size increased.
- `rocblas_status_size_unchanged`: Queried device memory size unchanged.
- `rocblas_status_invalid_value`: Passed argument not valid.
- `rocblas_status_continue`: Nothing preventing function from proceeding.
- `rocblas_status_check_numerics_fail`: Set if the vector/matrix has a NaN/Infinity/denormal value.
- `rocblas_status_excluded_from_build`: Function is not available in build (e.g., requires Tensile).
- `rocblas_status_arch_mismatch`: Function requires a feature absent from the device architecture.

---

## rocblas_datatype

**Definition:**
```c
enum rocblas_datatype
```
**Description:**
Indicates the precision width of data stored in a BLAS type.

**Values:**
- `rocblas_datatype_f16_r`: 16-bit floating point, real.
- `rocblas_datatype_f32_r`: 32-bit floating point, real.
- `rocblas_datatype_f64_r`: 64-bit floating point, real.
- `rocblas_datatype_f16_c`: 16-bit floating point, complex.
- `rocblas_datatype_f32_c`: 32-bit floating point, complex.
- `rocblas_datatype_f64_c`: 64-bit floating point, complex.
- `rocblas_datatype_i8_r`: 8-bit signed integer, real.
- `rocblas_datatype_u8_r`: 8-bit unsigned integer, real.
- `rocblas_datatype_i32_r`: 32-bit signed integer, real.
- `rocblas_datatype_u32_r`: 32-bit unsigned integer, real.
- `rocblas_datatype_i8_c`: 8-bit signed integer, complex.
- `rocblas_datatype_u8_c`: 8-bit unsigned integer, complex.
- `rocblas_datatype_i32_c`: 32-bit signed integer, complex.
- `rocblas_datatype_u32_c`: 32-bit unsigned integer, complex.
- `rocblas_datatype_bf16_r`: 16-bit bfloat, real.
- `rocblas_datatype_bf16_c`: 16-bit bfloat, complex.
- `rocblas_datatype_invalid`: Invalid datatype value.

---

## rocblas_pointer_mode

**Definition:**
```c
enum rocblas_pointer_mode
```
**Description:**
Indicates if scalar pointers are on host or device. Used for scalars alpha and beta and for scalar function return values.

**Values:**
- `rocblas_pointer_mode_host`: Scalar values are located on the host.
- `rocblas_pointer_mode_device`: Scalar values are located on the device.

---

## rocblas_atomics_mode

**Definition:**
```c
enum rocblas_atomics_mode
```
**Description:**
Indicates if atomic operations are allowed. Disabling atomics can improve determinism and repeatability at the cost of performance.

**Values:**
- `rocblas_atomics_not_allowed`: Algorithms will refrain from atomics where applicable.
- `rocblas_atomics_allowed`: Algorithms will take advantage of atomics where applicable.

---

## rocblas_layer_mode

**Definition:**
```c
enum rocblas_layer_mode
```
**Description:**
Indicates if logging layer is active via bitmask.

**Values:**
- `rocblas_layer_mode_none`: No logging.
- `rocblas_layer_mode_log_trace`: Logs function name and argument values.
- `rocblas_layer_mode_log_bench`: Outputs lines compatible with `rocblas-bench`.
- `rocblas_layer_mode_log_profile`: Outputs a YAML description of function calls and arguments.
- `rocblas_layer_mode_log_internal`: Outputs limited internal API details like GEMM backend used.

---

## rocblas_gemm_algo

**Definition:**
```c
enum rocblas_gemm_algo
```
**Description:**
Specifies the algorithm to be used for GEMM operations.

**Values:**
- `rocblas_gemm_algo_standard`: Use the standard algorithm.
- `rocblas_gemm_algo_solution_index`: Use a specific solution index (advanced).

---

## rocblas_gemm_flags

**Definition:**
```c
enum rocblas_gemm_flags
```
**Description:**
Control flags passed into GEMM algorithms.

**Values:**
- `rocblas_gemm_flags_none`: Default empty flags.
- `rocblas_gemm_flags_use_cu_efficiency`: Selects GEMM problem with highest efficiency per CU.
- `rocblas_gemm_flags_fp16_alt_impl`: Selects an alternate implementation for MI200 FP16 HPA GEMM kernels.
- `rocblas_gemm_flags_check_solution_index`: Validates the solution index.
- `rocblas_gemm_flags_fp16_alt_impl_rnz`: Alternate FP16 implementation (Round-to-Nearest-Zero).
- `rocblas_gemm_flags_stochastic_rounding`: Enables stochastic rounding for supported hardware.