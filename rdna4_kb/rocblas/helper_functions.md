# rocBLAS Helper Functions

This document provides a reference for the auxiliary, device memory allocation, and build information functions in the rocBLAS library.

## Auxiliary Functions

### rocblas_create_handle

**Definition:**
```c
rocblas_status rocblas_create_handle(rocblas_handle *handle)
```
**Description:**
Creates a rocBLAS handle. This handle is used to store the library context and must be passed to all subsequent library calls.

---

### rocblas_destroy_handle

**Definition:**
```c
rocblas_status rocblas_destroy_handle(rocblas_handle handle)
```
**Description:**
Destroys a rocBLAS handle and releases any associated resources.

---

### rocblas_set_stream

**Definition:**
```c
rocblas_status rocblas_set_stream(rocblas_handle handle, hipStream_t stream)
```
**Description:**
Sets the HIP stream that the rocBLAS handle will use for all subsequent library function calls.

---

### rocblas_get_stream

**Definition:**
```c
rocblas_status rocblas_get_stream(rocblas_handle handle, hipStream_t *stream)
```
**Description:**
Gets the HIP stream currently associated with the rocBLAS handle.

---

### rocblas_set_pointer_mode

**Definition:**
```c
rocblas_status rocblas_set_pointer_mode(rocblas_handle handle, rocblas_pointer_mode pointer_mode)
```
**Description:**
Sets the pointer mode for the rocBLAS handle. This determines whether scalar arguments (like alpha and beta) are located on the host or the device.

---

### rocblas_get_pointer_mode

**Definition:**
```c
rocblas_status rocblas_get_pointer_mode(rocblas_handle handle, rocblas_pointer_mode *pointer_mode)
```
**Description:**
Gets the current pointer mode of the rocBLAS handle.

---

### rocblas_set_atomics_mode

**Definition:**
```c
rocblas_status rocblas_set_atomics_mode(rocblas_handle handle, rocblas_atomics_mode atomics_mode)
```
**Description:**
Sets the atomics mode for the handle. Some rocBLAS functions use atomic operations to increase performance, but this may result in non-deterministic behavior. Atomics are off by default.

---

### rocblas_get_atomics_mode

**Definition:**
```c
rocblas_status rocblas_get_atomics_mode(rocblas_handle handle, rocblas_atomics_mode *atomics_mode)
```
**Description:**
Gets the current atomics mode of the rocBLAS handle.

---

### rocblas_pointer_to_mode

**Definition:**
```c
rocblas_pointer_mode rocblas_pointer_to_mode(void *ptr)
```
**Description:**
Indicates whether the provided pointer is located on the host or the device.

---

### rocblas_initialize

**Definition:**
```c
void rocblas_initialize(void)
```
**Description:**
Explicitly initializes rocBLAS on the current HIP device to avoid costly startup time (mainly for GEMM kernels) during the first API call.

---

### rocblas_status_to_string

**Definition:**
```c
const char *rocblas_status_to_string(rocblas_status status)
```
**Description:**
Returns a string representation of the `rocblas_status` value.

---

### rocblas_set_vector

**Definition:**
```c
rocblas_status rocblas_set_vector(rocblas_int n, rocblas_int elem_size, const void *x, rocblas_int incx, void *y, rocblas_int incy)
```
**Description:**
Copies `n` elements from vector `x` on the host to vector `y` on the device. `elem_size` specifies the number of bytes per element.

---

### rocblas_get_vector

**Definition:**
```c
rocblas_status rocblas_get_vector(rocblas_int n, rocblas_int elem_size, const void *x, rocblas_int incx, void *y, rocblas_int incy)
```
**Description:**
Copies `n` elements from vector `x` on the device to vector `y` on the host.

---

### rocblas_set_vector_async

**Definition:**
```c
rocblas_status rocblas_set_vector_async(rocblas_int n, rocblas_int elem_size, const void *x, rocblas_int incx, void *y, rocblas_int incy, hipStream_t stream)
```
**Description:**
Asynchronously copies a vector from pinned host memory to device memory.

---

### rocblas_get_vector_async

**Definition:**
```c
rocblas_status rocblas_get_vector_async(rocblas_int n, rocblas_int elem_size, const void *x, rocblas_int incx, void *y, rocblas_int incy, hipStream_t stream)
```
**Description:**
Asynchronously copies a vector from device memory to pinned host memory.

---

### rocblas_set_matrix

**Definition:**
```c
rocblas_status rocblas_set_matrix(rocblas_int rows, rocblas_int cols, rocblas_int elem_size, const void *a, rocblas_int lda, void *b, rocblas_int ldb)
```
**Description:**
Copies a matrix from host memory to device memory.

---

### rocblas_get_matrix

**Definition:**
```c
rocblas_status rocblas_get_matrix(rocblas_int rows, rocblas_int cols, rocblas_int elem_size, const void *a, rocblas_int lda, void *b, rocblas_int ldb)
```
**Description:**
Copies a matrix from device memory to host memory.

---

### rocblas_set_matrix_async

**Definition:**
```c
rocblas_status rocblas_set_matrix_async(rocblas_int rows, rocblas_int cols, rocblas_int elem_size, const void *a, rocblas_int lda, void *b, rocblas_int ldb, hipStream_t stream)
```
**Description:**
Asynchronously copies a matrix from pinned host memory to device memory.

---

### rocblas_get_matrix_async

**Definition:**
```c
rocblas_status rocblas_get_matrix_async(rocblas_int rows, rocblas_int cols, rocblas_int elem_size, const void *a, rocblas_int lda, void *b, rocblas_int ldb, hipStream_t stream)
```
**Description:**
Asynchronously copies a matrix from device memory to pinned host memory.

---

## Device Memory Allocation Functions

### rocblas_start_device_memory_size_query

**Definition:**
```c
rocblas_status rocblas_start_device_memory_size_query(rocblas_handle handle)
```
**Description:**
Indicates that subsequent rocBLAS kernel calls should collect the optimal device memory size required in bytes instead of executing the kernel.

---

### rocblas_stop_device_memory_size_query

**Definition:**
```c
rocblas_status rocblas_stop_device_memory_size_query(rocblas_handle handle, size_t *size)
```
**Description:**
Stops collecting device memory size information and returns the maximum optimal size collected during the query period.

---

### rocblas_get_device_memory_size

**Definition:**
```c
rocblas_status rocblas_get_device_memory_size(rocblas_handle handle, size_t *size)
```
**Description:**
Returns the current device memory size allocated for the handle.

---

### rocblas_set_workspace

**Definition:**
```c
rocblas_status rocblas_set_workspace(rocblas_handle handle, void *addr, size_t size)
```
**Description:**
Sets a user-allocated device workspace for the handle to use. This frees any internal memory previously managed by the handle.

---

### rocblas_is_managing_device_memory

**Definition:**
```c
bool rocblas_is_managing_device_memory(rocblas_handle handle)
```
**Description:**
Returns `true` if rocBLAS is internally managing device memory for the given handle.

---

## Build Information Functions

### rocblas_get_version_string_size

**Definition:**
```c
rocblas_status rocblas_get_version_string_size(size_t *len)
```
**Description:**
Queries the minimum buffer size required to store the rocBLAS version string.

---

### rocblas_get_version_string

**Definition:**
```c
rocblas_status rocblas_get_version_string(char *buf, size_t len)
```
**Description:**
Fills the provided buffer with the rocBLAS library version string.