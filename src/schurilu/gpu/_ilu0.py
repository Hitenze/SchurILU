"""ILU(0) on a torch device. Rows of one level are eliminated together."""
from __future__ import annotations

import functools
from typing import Optional

import numpy as np

from schurilu._params import check_int, check_nB
from schurilu.preconditioners._base import _factor_input

from ._csr import TORCH_DTYPES, Csr, as_gpu_matrix, pointers, rows_of, tensor, torch
from ._trisolve import LU, Triangle, by_level, levels

# Updates that are looked up in one batch.
_BATCH_UPDATES = 2**24
# A pivot row is long if it has this many times the entries that it can update.
_LONG_ROW = 8


def order_rows(A, nB: int, ordering: str, leaf_size: int = 64):
    """An order of the leading rows where rows of one level do not touch each other.

    Return the order and the first position of each level. Neighbours in A + A^T keep the
    relative order of the chosen ordering, so the factors are those of that ordering.
    """
    if ordering not in ("multicolor", "wavefront", "nd"):
        raise ValueError("ordering must be 'multicolor', 'wavefront' or 'nd'")
    if not nB:
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
    from schurilu.parallel import _runtime

    B = A[:nB, :nB].tocsr() if nB < A.shape[0] else A
    ptr, col = B.indptr.astype(np.int64, copy=False), B.indices.astype(np.int64, copy=False)
    if ordering == "multicolor":
        return _runtime.multicolor(ptr, col, nB)
    rows = np.repeat(np.arange(nB), np.diff(ptr))
    p = None
    if ordering == "nd":
        p = _runtime.nested_dissection(ptr, col, nB, leaf_size)
        position = np.empty(nB, dtype=np.int64)
        position[p] = np.arange(nB)
        rows, col = position[rows], position[col]
    low, high = np.minimum(rows, col), np.maximum(rows, col)
    keys = np.unique(high[low < high] * nB + low[low < high])
    start = np.zeros(nB + 1, dtype=np.int64)
    np.cumsum(np.bincount(keys // nB, minlength=nB), out=start[1:])
    order, level_ptr = by_level(levels(start, keys % nB))
    return (order if p is None else p[order]), level_ptr


def _reciprocal(z: torch.Tensor) -> torch.Tensor:
    if not z.is_complex():
        return 1 / z
    # Scale first, so that the square of the magnitude neither overflows nor underflows.
    s = torch.maximum(z.real.abs(), z.imag.abs())
    re, im = z.real / s, z.imag / s
    d = re * re + im * im
    return torch.complex(re / d / s, -im / d / s)


def _row_sizes(rows, val, n):
    """Half the largest and the mean magnitude of each row."""
    size = (val * .5).abs()    # the magnitude of a finite complex number can overflow
    count = torch.bincount(rows, minlength=n).clamp(min=1).to(size.dtype)
    largest = torch.zeros(n, dtype=size.dtype, device=size.device).scatter_reduce_(0, rows, size, "amax")
    total = torch.zeros_like(largest).index_add_(0, rows, size)
    scaled = torch.zeros_like(largest).index_add_(0, rows, size / count[rows])
    # Divide the sum as the CPU does, which keeps exact zeros in matrices of integers.
    mean = torch.where(torch.isfinite(total), total / count, scaled)
    return largest, 2 * mean


def _pivot_sizes(largest, mean, floor_only):
    """The magnitude below which a pivot is replaced, and that of its replacement."""
    limits = torch.finfo(largest.dtype)
    floor = torch.where(largest > 0, 2 * limits.eps * largest, limits.eps).clamp(min=limits.tiny)
    if floor_only:
        return floor, floor
    size = 1e-4 * mean
    size = torch.where((size > 0) & torch.isfinite(size), size, 1)
    return floor, torch.maximum(size, floor)


def _inverse_pivots(pivot, floor, size):
    magnitude = pivot.abs()
    small = magnitude < floor
    scale = torch.where(magnitude > 0, magnitude, 1)
    if pivot.is_complex():    # by parts, since complex division fails for subnormal numbers
        phase = torch.complex(pivot.real / scale, pivot.imag / scale)
    else:
        phase = pivot / scale
    phase = torch.where(magnitude > 0, phase, 1)
    return _reciprocal(torch.where(small, phase * size, pivot)), small


class ILU0(LU):
    """ILU(0) factors on one device."""

    p: torch.Tensor


def factor(A: Csr, nB: int, order, level_ptr, modified: bool = False) -> ILU0:
    """Factor the leading nB rows and columns in the given order, level by level."""
    n, device, dtype = A.shape[0], A.val.device, A.val.dtype
    p = torch.cat((tensor(order, device), torch.arange(nB, n, device=device)))
    position = torch.empty_like(p)
    position[p] = torch.arange(n, device=device)
    rows, cols, val = position[rows_of(A.ptr, A.nnz)], position[A.col.to(torch.int64)], A.val
    largest, mean = _row_sizes(rows, val, n)
    floor, size = _pivot_sizes(largest, mean, modified)
    has_diagonal = torch.zeros(n, dtype=torch.bool, device=device)
    has_diagonal[rows[rows == cols]] = True
    missing = torch.nonzero(~has_diagonal)[:, 0]
    if missing.numel():
        rows, cols = torch.cat((rows, missing)), torch.cat((cols, missing))
        val = torch.cat((val, val.new_zeros(missing.numel())))
    keys, entry = torch.sort(rows * n + cols)
    rows, cols, val = rows[entry], cols[entry], val[entry]
    nnz = len(keys)
    ptr = pointers(rows, n)
    diagonal = torch.nonzero(rows == cols)[:, 0]
    upper = ptr[1:] - diagonal - 1    # entries of each row right of the diagonal

    # An entry (i, k) of L subtracts a multiple of row k of U from row i. Either list row k and
    # look up its columns in row i, or, if row k is much longer, the other way round.
    lower = torch.nonzero(cols < rows.clamp(max=nB))[:, 0]
    right = ptr[rows[lower] + 1] - lower - 1
    count = upper[cols[lower]]
    reverse = count > _LONG_ROW * right
    count = torch.where(reverse, right, count)
    # Sort by the level of k, those with a long row last, and cut into batches.
    bounds = tensor(level_ptr, device)
    group = 2 * (torch.searchsorted(bounds, cols[lower], right=True) - 1) + reverse
    group, by_group = torch.sort(group, stable=True)
    lower, count = lower[by_group], count[by_group]
    ends = torch.searchsorted(group, torch.arange(2 * len(level_ptr) - 1, device=device))
    work = torch.cat((lower.new_zeros(1), count.cumsum(0)))
    batches = torch.arange(0, int(work[-1]) + 1, _BATCH_UPDATES, device=device)
    cuts = torch.unique(torch.cat((ends, torch.searchsorted(work, batches))))
    cuts = cuts[cuts <= len(lower)]
    cut_list, work_list = torch.stack((cuts, work[cuts])).tolist()
    end_list = ends.tolist()

    val = torch.cat((val, val.new_zeros(1)))    # updates outside the pattern go to the end
    D = val.new_zeros(nB)
    small = torch.zeros(nB, dtype=torch.bool, device=device)

    def look_up(first, count, total, row):
        """`count` entries from `first` on, and those of `row` in the same columns, if stored."""
        spread = functools.partial(torch.repeat_interleave, repeats=count, output_size=total)
        listed = spread(first - count.cumsum(0) + count)
        listed += torch.arange(total, device=device)
        wanted = spread(row) * n + cols[listed]
        found = torch.searchsorted(keys, wanted).clamp_(max=nnz - 1)
        return listed, found, keys[found] == wanted, spread

    k = 0
    for level, (a, b) in enumerate(zip(level_ptr[:-1].tolist(), level_ptr[1:].tolist())):
        D[a:b], small[a:b] = _inverse_pivots(val[diagonal[a:b]], floor[a:b], size[a:b])
        start, middle, end = end_list[2 * level:2 * level + 3]
        entries = lower[start:end]
        val[entries] *= D[cols[entries]]
        if modified and middle < end:
            # What a long row drops is its sum minus the entries that are found below.
            long = lower[middle:end]
            i = torch.repeat_interleave(torch.arange(b - a, device=device), upper[a:b])
            first = diagonal[a:b] + 1 - upper[a:b].cumsum(0) + upper[a:b]
            row_sum = val.new_zeros(b - a).index_add_(
                0, i, val[first[i] + torch.arange(len(i), device=device)])
            val.index_add_(0, diagonal[rows[long]], val[long] * row_sum[cols[long] - a], alpha=-1)
        while cut_list[k] < end:
            batch = slice(cut_list[k], cut_list[k + 1])
            entries, sizes = lower[batch], count[batch]
            total = work_list[k + 1] - work_list[k]
            k += 1
            if not total:
                continue
            row, pivot = rows[entries], cols[entries]
            if batch.start < middle:
                source, target, hit, spread = look_up(diagonal[pivot] + 1, sizes, total, row)
                miss = spread(diagonal[row]) if modified else nnz
                update = spread(val[entries]) * val[source]
                val.index_add_(0, torch.where(hit, target, miss), update, alpha=-1)
            else:
                target, source, hit, spread = look_up(entries + 1, sizes, total, pivot)
                update = torch.where(hit, spread(val[entries]) * val[source], 0)
                val.index_add_(0, target, update, alpha=-1)
                if modified:
                    val.index_add_(0, spread(diagonal[row]), update)
    val = val[:-1]

    leading, left = rows < nB, cols < nB
    mask = leading & (cols < rows)
    L = Csr(pointers(rows[mask], nB), cols[mask], val[mask], (nB, nB))
    # The solve with U goes from the last row to the first, so number its rows backwards.
    backwards = torch.arange(nB - 1, -1, -1, device=device)
    mask = leading & left & (cols > rows)
    i, j = rows[mask], cols[mask]
    U = Csr.from_entries(nB - 1 - i, nB - 1 - j, val[mask] * D[i], (nB, nB))
    E = F = S = None
    if nB < n:
        m = n - nB
        mask = ~leading & left
        E = Csr(pointers(rows[mask] - nB, m), cols[mask], val[mask], (m, nB))
        mask = leading & ~left
        i = rows[mask]
        F = Csr.from_entries(nB - 1 - i, cols[mask] - nB, val[mask] * D[i], (nB, m))
        mask = ~leading & ~left
        S = Csr(pointers(rows[mask] - nB, m), cols[mask] - nB, val[mask], (m, m))
    M = ILU0(n, nB, Triangle(L, level_ptr, D.abs().rsqrt()),
             Triangle(U, nB - level_ptr[::-1], D.abs().sqrt().flip(0)), D.flip(0),
             p[:nB], p[:nB].flip(0), backwards, E, F, S)
    M.p = p
    if nB:
        count, first = torch.stack((small.sum(), torch.where(small, p[:nB], n).min())).tolist()
        M.n_pivot_replaced = count
        M.first_pivot_replaced = first if count else -1
    return M


def ilu0(A, nB: Optional[int] = None, modified: bool = False, dtype=None, *,
         ordering: str = "multicolor", leaf_size: int = 64, check_finite: bool = True) -> ILU0:
    """ILU(0) of a matrix on a GPU. Only the ordering is computed on the CPU."""
    G = as_gpu_matrix(A, check_finite)
    host, dtype = _factor_input(G._matrix, dtype, check_finite=check_finite and dtype is not None)
    n = host.shape[0]
    nB = check_nB(nB, n)
    leaf_size = check_int(leaf_size, "leaf_size", minimum=1)
    order, level_ptr = order_rows(host, nB, ordering, leaf_size)
    if dtype not in TORCH_DTYPES:
        raise TypeError(f"unsupported dtype {dtype} on a GPU")
    matrix = G._csr
    if dtype != G.dtype:
        matrix = Csr(matrix.ptr, matrix.col, matrix.val.to(TORCH_DTYPES[dtype]), matrix.shape)
    M = factor(matrix, nB, order, level_ptr, bool(modified))
    M._warn_nonfinite(stacklevel=3)
    return M
