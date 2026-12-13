"""Hardware-independent useful arithmetic and unique matrix operands.

No tiling, cache traffic, instruction counts, resource rates or scheduling.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DenseMatmulWork:
    flops: int
    activation_elements: int
    weight_elements: int
    output_elements: int


def dense_matmul_work(b: int, m: int, n: int, k: int) -> DenseMatmulWork:
    """Dense batched A[B,M,K] @ W[B,K,N]; one FMA counts as two FLOP."""
    if any(type(value) is not int or value < 0 for value in (b, m, n, k)):
        raise ValueError("matrix dimensions must be nonnegative integers")
    return DenseMatmulWork(2 * b * m * n * k, b * m * k, b * k * n, b * m * n)
