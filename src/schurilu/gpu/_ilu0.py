"""ILU(0) on a torch device. Rows of one level are eliminated together."""
from __future__ import annotations

import functools
from typing import Any, Optional

import numpy as np

from schurilu._params import check_int, check_nB
from schurilu.backend import _core, _csr_args
from schurilu.preconditioners._base import _ZERO_ROW_PIVOT, _factor_input, _result_from_arrays
from schurilu.preconditioners.ilu0 import _factor as _host_factor

from ._csr import (
    TORCH_DTYPES, Csr, as_gpu_matrix, check_dtype, pointers, rows_of, settle, tensor, torch,
)
from ._prepare import from_factor
from ._trisolve import LU, Triangle, by_level, levels

# With fewer entries of A per level on average, the factorization runs on the CPU. The setup
# times on an RTX 3070 Ti cross here for most matrices.
_NARROW = 10_000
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
    keys = np.sort(high[low < high] * nB + low[low < high])
    keys = keys[np.diff(keys, prepend=-1) > 0]    # np.unique hashes, which is slower here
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
    """Half the largest and the mean magnitude of each row, and half the mean of the whole matrix.

    The largest is NaN for rows of zeros.
    """
    size = (val * .5).abs()    # the magnitude of a finite complex number can overflow
    count = torch.bincount(rows, minlength=n).clamp(min=1).to(size.dtype)
    zeros = torch.zeros(n, dtype=size.dtype, device=size.device)
    largest = zeros.scatter_reduce(0, rows, size, "amax")
    nonzero = zeros.scatter_reduce(0, rows, (val != 0).to(size.dtype), "amax")
    total = torch.zeros_like(largest).index_add_(0, rows, size)
    scaled = torch.zeros_like(largest).index_add_(0, rows, size / count[rows])
    # Divide the sum as the CPU does, which keeps exact zeros in matrices of integers.
    mean = torch.where(torch.isfinite(total), total / count, scaled)
    overall = size.sum() / max(len(size), 1)
    overall = torch.where(torch.isfinite(overall), overall, (size / max(len(size), 1)).sum())
    overall = torch.where(overall > 0, overall, .5)
    return torch.where(nonzero > 0, largest, torch.nan), 2 * mean, overall


def _pivot_sizes(largest, mean, overall, floor_only):
    """The magnitude below which a pivot is replaced, and that of its replacement."""
    limits = torch.finfo(largest.dtype)
    zero = largest.isnan()
    floor = (2 * limits.eps * torch.where(zero, overall, largest)).clamp(min=limits.tiny)
    if floor_only:
        return floor, floor
    size = torch.where(zero, (2 * _ZERO_ROW_PIVOT * overall).clamp(min=limits.tiny), 1e-4 * mean)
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


class _Dropped:
    """The sums of the updates outside the pattern, which the modified variant puts on the diagonal.

    A second, scaled sum has room for all of them. It counts where the first one overflows.
    """

    def __init__(self, n: int, val: torch.Tensor) -> None:
        self.sums = val.new_zeros((2, n))
        exponent = 128 if torch.finfo(val.dtype).max < 1e39 else 1024
        self.room = 2.**-(n.bit_length() + 1)    # for the sum of one row
        scale = exponent + 2 * n.bit_length() + 2
        self.a, self.b = 2.**-(scale // 2), 2.**-(scale - scale // 2)

    def subtract(self, rows, multiplier, u) -> None:
        self._add(rows, multiplier * u, (multiplier * self.b) * (u * self.a))

    def subtract_rows(self, rows, multiplier, total, kept) -> None:
        """Subtract multiples of whole rows but for the entries that are kept.

        `total` and `kept` hold the sums over the entries and over the entries times `room`.
        """
        plain, scaled = total - kept
        fits = torch.isfinite(plain)
        self._add(rows, torch.where(fits, multiplier * plain, multiplier * scaled / self.room),
                  multiplier * self.b * torch.where(fits, plain * self.a, scaled * self.a / self.room))

    def _add(self, rows, plain, scaled) -> None:
        self.sums[0].index_add_(0, rows, plain, alpha=-1)
        self.sums[1].index_add_(0, rows, scaled, alpha=-1)

    def add_to(self, diagonal, part: slice):
        plain, scaled = self.sums[:, part]
        return torch.where(torch.isfinite(plain), diagonal + plain,
                           (diagonal * self.a * self.b + scaled) / self.a / self.b)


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
    largest, mean, overall = _row_sizes(rows, val, n)
    floor, size = _pivot_sizes(largest, mean, overall, modified)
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
    dropped = _Dropped(n, val) if modified else None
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
        if dropped:
            val[diagonal[a:b]] = dropped.add_to(val[diagonal[a:b]], slice(a, b))
        D[a:b], small[a:b] = _inverse_pivots(val[diagonal[a:b]], floor[a:b], size[a:b])
        start, middle, end = end_list[2 * level:2 * level + 3]
        entries = lower[start:end]
        val[entries] *= D[cols[entries]]
        long = lower[middle:end]
        kept = val.new_zeros((2, len(long)))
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
                multiplier, u = spread(val[entries]), val[source]
                val.index_add_(0, torch.where(hit, target, nnz), multiplier * u, alpha=-1)
                if dropped:
                    dropped.subtract(spread(row), multiplier, torch.where(hit, 0, u))
            else:
                target, source, hit, spread = look_up(entries + 1, sizes, total, pivot)
                u = torch.where(hit, val[source], 0)
                val.index_add_(0, target, spread(val[entries]) * u, alpha=-1)
                if dropped:
                    i = spread(torch.arange(batch.start - middle, batch.stop - middle, device=device))
                    kept.index_add_(1, i, torch.stack((u, u * dropped.room)))
        if dropped and len(long):
            i = torch.repeat_interleave(torch.arange(b - a, device=device), upper[a:b])
            first = diagonal[a:b] + 1 - upper[a:b].cumsum(0) + upper[a:b]
            u = val[first[i] + torch.arange(len(i), device=device)]
            sums = val.new_zeros((2, b - a)).index_add_(1, i, torch.stack((u, u * dropped.room)))
            dropped.subtract_rows(rows[long], val[long], sums[:, cols[long] - a], kept)
    if dropped:
        val[diagonal[nB:]] = dropped.add_to(val[diagonal[nB:]], slice(nB, n))
    val = val[:-1]

    leading, left = rows < nB, cols < nB
    mask = leading & (cols < rows)
    L = Csr(pointers(rows[mask], nB), cols[mask], val[mask], (nB, nB))
    # The solve with U goes from the last row to the first, so number its rows backwards.
    backwards = torch.arange(nB - 1, -1, -1, device=device)
    mask = leading & left & (cols > rows)
    i, j = rows[mask], cols[mask]
    U = Csr.from_entries(nB - 1 - i, nB - 1 - j, val[mask], (nB, nB))
    E = F = S = None
    if nB < n:
        m = n - nB
        mask = ~leading & left
        E = Csr(pointers(rows[mask] - nB, m), cols[mask], val[mask], (m, nB))
        mask = leading & ~left
        F = Csr.from_entries(nB - 1 - rows[mask], cols[mask] - nB, val[mask], (nB, m))
        mask = ~leading & ~left
        S = Csr(pointers(rows[mask] - nB, m), cols[mask] - nB, val[mask], (m, m))
    scale = D.abs().rsqrt()
    M = ILU0(n, nB, Triangle(L, level_ptr, scale),
             Triangle(U, nB - level_ptr[::-1], scale.flip(0), D.flip(0)), D.flip(0),
             p[:nB], p[:nB].flip(0), backwards, E, F, S)
    M.p = p
    if nB:
        count, first = torch.stack((small.sum(), torch.where(small, p[:nB], n).min())).tolist()
        M.n_pivot_replaced = count
        M.first_pivot_replaced = first if count else -1
    return M


def _factor_on_host(A, nB: int, order, reorder: bool, modified: bool, dtype, device) -> ILU0:
    from schurilu.parallel import _permute

    p = np.concatenate((order, np.arange(nB, A.shape[0], dtype=np.int64)))
    if reorder:    # with p, first_pivot_replaced is a row of A
        n = A.shape[0]
        F = _result_from_arrays(_core.ilu0(*_csr_args(_permute(A, p)), n, nB, modified, p), n, nB, dtype)
    else:
        F = _host_factor(A, nB, modified, dtype)
    M: Any = from_factor(F, device, order if reorder else None, ILU0)
    M.p = tensor(p, device)
    settle(device)
    return M


def ilu0(A, nB: Optional[int] = None, modified: bool = False, dtype=None, *,
         ordering: str = "wavefront", leaf_size: int = 64, check_finite: bool = True) -> ILU0:
    """ILU(0) of a matrix on a GPU.

    The ordering is computed on the CPU, and so are the factors if the levels are small. Each
    level takes several calls to the GPU, so narrow ones are faster on the CPU.
    """
    G = as_gpu_matrix(A, check_finite)
    host, dtype = _factor_input(G._matrix, dtype, check_finite=check_finite and dtype is not None)
    n = host.shape[0]
    nB = check_nB(nB, n)
    leaf_size = check_int(leaf_size, "leaf_size", minimum=1)
    order, level_ptr = order_rows(host, nB, ordering, leaf_size)
    if dtype not in TORCH_DTYPES:
        raise TypeError(f"unsupported dtype {dtype} on a GPU")
    check_dtype(dtype, G.device, "dtype", "Pass si.mixed(M) to a solver in double precision.")
    if _NARROW * (len(level_ptr) - 1) > host.nnz:
        M = _factor_on_host(host, nB, order, ordering != "wavefront", bool(modified), dtype, G.device)
        M._warn_nonfinite(stacklevel=3)
        return M
    matrix = G._csr
    if dtype != G.dtype:
        matrix = Csr(matrix.ptr, matrix.col, matrix.val.to(TORCH_DTYPES[dtype]), matrix.shape)
    M = factor(matrix, nB, order, level_ptr, bool(modified))
    M._warn_nonfinite(stacklevel=3)
    return M
