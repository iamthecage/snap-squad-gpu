# tensile_nomenclature

This topic lists and describes the frequently used terms in the Tensile documentation.

## General Matrix Multiplication

General matrix multiplication (GEMM) is a level 3 BLAS operation that computes the product of two matrices, formalized by the following equation:

    C = αAB + βC

where α and β are scalars and A and B are optionally transposed input matrices.

For supported GEMM data types, please refer to [tensile_precision-support.md](tensile_precision-support.md).

## Indices

The indices describe the dimensionality of the problem to be solved. A GEMM operation takes two 2-dimensional matrices as input, adds up to four input dimensions and contracts them along one dimension. This cancels out two dimensions, leading to a 2-dimensional result. When an index shows up in multiple tensors, those tensors must be the same size along with the dimension. However, they can have different strides.

Three categories of indices or dimensions are used in the problems supported by Tensile: free, batch, and bound.

- **Free indices**: The paired indices of tensor C with one pair in tensor A and another pair in tensor B. For example, i, j, k, and l are the four free indices of tensor C where indices i and k are present in tensor A while indices j and l are present in tensor B.
- **Batch indices**: The indices of tensor C that are present in both tensor A and tensor B. In batched-GEMM, the batch index batches together multiple independent GEMMs.
- **Bound indices**: Also known as summation indices. These indices are not present in tensor C but in the summation symbol (Sum[k]) and in tensors A and B. The inner products (pairwise multiply then sum) are performed along these indices.

Note: Tensile only supports problems with at least one pair of free indices.

## Benchmark run

In a benchmark run, a set of potential solutions are generated to solve the problems defined by the parameters in the provided benchmark config. The generated kernels with specified sizes or ranges are run and their performance is recorded. The best performing kernels for the given benchmark are selected and written to output as Library logic.

## Library logic

Benchmarking output results are serialized into library logic files. Usually, one file is generated per GFX architecture per benchmark problem. These files consist of kernel metadata, mappings to problems that the set of enclosed kernels can solve, and performance data at particular sizes. Library logic files are used during the build phase to generate tuned, production-ready kernels.

## Solution

Solutions are a parameterized representation of a kernel intended to solve a specific problem. When solving a GEMM type of problem, a solution encapsulates a set of fixed parameters that are applied to a generalized GEMM algorithm.

## Predicate

A predicate is a test to either affirm or negate a condition.
