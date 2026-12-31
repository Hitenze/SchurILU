"""Kernels in Metal for float32 on an Apple GPU.

PyTorch has no CSR tensors there, its products with a dense matrix take about twice as long as
these, and a step of CG needs fewer calls with its vector updates in one kernel.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

# One thread takes about 60 ns per entry of a row, so longer rows are cut into parts.
_LONG_ROW = 1024

# Entries of an inner product that one thread adds up.
_BLOCK = 256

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

// Each sum in the form high + low with about twice the digits of a float.
kernel void accurate(device float* high, device float* low, device const int* ptr,
                     device const int* col, device const float* val, device const float* x,
                     uint i [[thread_position_in_grid]]) {
#pragma METAL fp math_mode(safe)
    float sum = 0, rest = 0;
    int k = ptr[i];
    const int end = ptr[i + 1];
    while (k < end) {
        const int size = min(end - k, 8);
        float part[8];
        for (int j = 0; j < size; ++j)
            part[j] = x[col[k + j]];
        for (int j = 0; j < size; ++j) {
            const float a = val[k + j];
            const float product = a * part[j];
            const float next = sum + product;
            const float used = next - sum;
            rest += fma(a, part[j], -product) + ((sum - (next - used)) + (product - used));
            sum = next;
        }
        k += size;
    }
    high[i] = sum;
    low[i] = rest;
}

kernel void dots(device float* sums, device const float* V, device const float* w,
                 constant long& n, constant int& block, uint2 at [[thread_position_in_grid]],
                 uint2 size [[threads_per_grid]]) {
    device const float* v = V + at.y * n;
    long i = long(at.x) * block;
    const long end = min(i + block, n);
    float sum = 0;
    for (; i + 8 <= end; i += 8) {
        float a[8], b[8];
        for (int j = 0; j < 8; ++j) {
            a[j] = v[i + j];
            b[j] = w[i + j];
        }
        for (int j = 0; j < 8; ++j)
            sum = fma(a[j], b[j], sum);
    }
    for (; i < end; ++i)
        sum = fma(v[i], w[i], sum);
    sums[long(at.y) * size.x + at.x] = sum;
}

kernel void add_rows(device float* w, device const float* V, device const float* h,
                     constant long& n, constant int& m, constant float& sign,
                     uint i [[thread_position_in_grid]]) {
    float sum = w[i];
    for (int j = 0; j < m; ++j)
        sum = fma(sign * h[j], V[j * n + i], sum);
    w[i] = sum;
}

// The numbers of CG. After a breakdown, alive is 0 and nothing changes any more.
struct Numbers {
    float rho, beta, alpha, take, alive, steps;
};

// Fast math can drop a comparison with NaN or Inf, but not one of bits.
static bool positive(float x) {
    return as_type<uint>(x) - 1 < 0x7f7fffff;
}

kernel void cg_begin(device Numbers& s, device const float& rho, uint i [[thread_position_in_grid]]) {
    if (s.alive > 0 && positive(rho)) {
        s.beta = s.rho > 0 ? rho / s.rho : 0;
        s.rho = rho;
        s.take = 1;
    } else {
        s.take = s.alive = 0;
    }
}

kernel void cg_direction(device float* p, device const float* z, device const Numbers& s,
                         uint i [[thread_position_in_grid]]) {
    if (s.take > 0)    // z can be NaN
        p[i] = fma(s.beta, p[i], z[i]);
}

kernel void cg_finish(device Numbers& s, device const float& curvature,
                      uint i [[thread_position_in_grid]]) {
    const float alpha = s.rho / curvature;
    const bool good = s.alive > 0 && positive(curvature) && positive(alpha);
    s.alpha = good ? alpha : 0;
    s.alive = good;
    s.steps += good;
}

kernel void cg_update(device float* x, device float* r, device const float* p,
                      device const float* q, device const Numbers& s,
                      uint i [[thread_position_in_grid]]) {
    if (s.alpha > 0) {
        x[i] = fma(s.alpha, p[i], x[i]);
        r[i] = fma(-s.alpha, q[i], r[i]);
    }
}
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

    def accurate(self, x: torch.Tensor) -> tuple:
        """The product with (n,) as two terms, which together are as good as in double precision."""
        high, low = x.new_empty((2, len(self.ptr) - 1))
        _library().accurate(high, low, self.ptr, self.col, self.val, x, threads=len(high))
        if self.sums is None:
            return high, low
        high, rest = self.sums.accurate(high)
        return high, rest + self.sums @ low

    def subtract(self, y: torch.Tensor, x: torch.Tensor) -> None:
        """Subtract the product with x from y in place. Both are contiguous."""
        if self.sums is None:
            self._run(_library().subtract, y, x)
        else:
            self.sums.subtract(y, self._multiply(x))


def dots(V: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The products of w with the rows of V, which are contiguous."""
    m, n = V.shape
    size = (n + _BLOCK - 1) // _BLOCK
    sums = V.new_empty((m, size))
    _library().dots(sums, V, w, n, _BLOCK, threads=(size, m))
    return sums.sum(1)


def add_rows(w: torch.Tensor, h: torch.Tensor, V: torch.Tensor, sign: float = 1.) -> None:
    """Add sign * h[j] * V[j] for all rows j of V to w in place."""
    _library().add_rows(w, V, h, V.shape[1], V.shape[0], sign, threads=len(w))


class CGNumbers:
    """The numbers of a CG iteration, which stay on the GPU between two calls of read."""

    def __init__(self, rho: float, device: torch.device) -> None:
        self._data = torch.tensor([rho, 0, 0, 0, 1, 0], dtype=torch.float32, device=device)

    def direction(self, p: torch.Tensor, z: torch.Tensor, rho: torch.Tensor) -> None:
        """p = z + rho / (the last rho) * p, or p = z for a first step. rho is r' z."""
        _library().cg_begin(self._data, rho, threads=1)
        _library().cg_direction(p, z, self._data, threads=len(p))

    def step(self, x: torch.Tensor, r: torch.Tensor, p: torch.Tensor, q: torch.Tensor,
             curvature: torch.Tensor) -> None:
        """x += alpha p and r -= alpha q with alpha = rho / curvature. curvature is p' q."""
        _library().cg_finish(self._data, curvature, threads=1)
        _library().cg_update(x, r, p, q, self._data, threads=len(p))

    def read(self, squares: list) -> tuple:
        """rho, whether the iteration is alive, its steps, and the tensors in squares."""
        values = torch.cat((self._data, torch.stack(squares))).cpu().numpy().astype(float)
        return values[0], values[4] > 0, int(values[5]), values[6:]
