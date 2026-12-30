"""Products with float32 CSR matrices in Metal, since PyTorch has no CSR tensors on an Apple GPU."""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

# One thread takes about 60 ns per entry of a row, so longer rows are cut into parts.
_LONG_ROW = 1024

# A thread waits once for the eight numbers that it loads together.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;

template <bool subtract>
kernel void product(device float* y, device const int* ptr, device const int* col,
                    device const float* val, device const float* x, constant long& width,
                    uint2 at [[thread_position_in_grid]]) {
    float sum = 0;
    int k = ptr[at.y];
    const int end = ptr[at.y + 1];
    for (; k + 8 <= end; k += 8) {
        float part[8];
        for (int j = 0; j < 8; ++j)
            part[j] = x[col[k + j] * width + at.x];
        for (int j = 0; j < 8; ++j)
            sum = fma(val[k + j], part[j], sum);
    }
    for (; k < end; ++k)
        sum = fma(val[k], x[col[k] * width + at.x], sum);
    device float& out = y[at.y * width + at.x];
    out = subtract ? out - sum : sum;
}

template [[host_name("multiply")]] kernel void product<false>(
    device float*, device const int*, device const int*, device const float*,
    device const float*, constant long&, uint2);
template [[host_name("subtract")]] kernel void product<true>(
    device float*, device const int*, device const int*, device const float*,
    device const float*, constant long&, uint2);
"""


@lru_cache(maxsize=None)
def _library():
    return torch.mps.compile_shader(_SOURCE)


def has_long_rows(ptr: torch.Tensor) -> bool:
    return len(ptr) > 1 and int(ptr.diff().max()) > _LONG_ROW


class Rows:
    """Consecutive rows of a CSR matrix. `ptr` holds int32 positions in `col` and `val`."""

    def __init__(self, ptr: torch.Tensor, col: torch.Tensor, val: torch.Tensor, long: bool) -> None:
        self.ptr, self.col, self.val = ptr, col, val
        self.sums: Optional[Rows] = None    # adds up the parts of each row
        if long:
            self._cut()

    def _cut(self) -> None:
        parts = (self.ptr.diff() + _LONG_ROW - 1) // _LONG_ROW
        first = torch.cat((parts.new_zeros(1), parts.cumsum(0)))
        count = int(first[-1])
        index = torch.arange(count, device=parts.device)
        inside = index - torch.repeat_interleave(first[:-1], parts, output_size=count)
        start = torch.repeat_interleave(self.ptr[:-1], parts, output_size=count) + inside * _LONG_ROW
        self.ptr = torch.cat((start, self.ptr[-1:])).to(torch.int32)
        first = first.to(torch.int32)
        self.sums = Rows(first, index.to(torch.int32), self.val.new_ones(count), has_long_rows(first))

    def _run(self, kernel, y, x) -> None:
        width = 1 if x.ndim == 1 else x.shape[1]
        kernel(y, self.ptr, self.col, self.val, x, width, threads=(width, len(self.ptr) - 1))

    def _multiply(self, x):
        y = x.new_empty((len(self.ptr) - 1, *x.shape[1:]))
        self._run(_library().multiply, y, x.contiguous())
        return y

    def __matmul__(self, x: torch.Tensor) -> torch.Tensor:
        """The product with (n,) or (n, k). Neither the rows nor x are empty."""
        y = self._multiply(x)
        return y if self.sums is None else self.sums @ y

    def subtract(self, y: torch.Tensor, x: torch.Tensor) -> None:
        """Subtract the product with x from y in place. Both are contiguous."""
        if self.sums is None:
            self._run(_library().subtract, y, x)
        else:
            self.sums.subtract(y, self._multiply(x))
