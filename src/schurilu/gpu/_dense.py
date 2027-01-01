"""Dense LU with partial pivoting."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ._direct import (
    DirectSolver, csr_tensor, dense_tensor, full_precision, limited, powers, torch, torch_device,
    unwrap,
)

# Entries copied at once, with 16 extra bytes per entry for positions in CSR input.
_CHUNK = 2**20


def _largest(A, dim):
    """The largest magnitude in each row (dim=1) or column (dim=0)."""
    if A.is_cuda and A.stride(dim) != 1:
        # A strided CUDA reduction can need more workspace than the entire matrix.
        # Reduce contiguous batches of complete rows or columns instead.
        vectors = A.T if dim == 0 else A
        step = max(1, _CHUNK // vectors.shape[1])
        return torch.cat([torch.linalg.vector_norm(batch.contiguous(), ord=torch.inf, dim=1)
                          for batch in vectors.split(step)])
    if A.is_cuda:
        return torch.linalg.vector_norm(A, ord=torch.inf, dim=dim)
    if A.stride(0) < A.stride(1):
        A, dim = A.T, 1 - dim
    parts = [rows.abs().amax(dim=dim) for rows in A.split(max(1, 2**17 // A.shape[1]))]    # in the cache
    return torch.cat(parts) if dim else torch.stack(parts).amax(dim=0)


def _row_scale(A):
    """Powers of two that bring the largest entry of each row near 1, or None.

    None if these entries are within a factor of 10. Otherwise partial pivoting would compare
    equations in very different units.
    """
    largest = _largest(A, 1)
    if not bool(largest.min() < largest.max() / 10):
        return None
    return _reciprocals(largest)


def _reciprocals(largest):
    """Powers of two near 1 / largest."""
    return powers(limited(-torch.frexp(largest)[1], largest.dtype), largest.dtype)


def _balance_rows(A, scale):
    """Scales of the rows from Ruiz's iteration on rows and columns, for A scaled already."""
    step = max(1, _CHUNK // A.shape[1])
    given = torch.frexp(scale)[1] - 1
    row, col = (torch.zeros_like(given, dtype=torch.float32) for _ in range(2))
    for _ in range(10):
        rows, cols = [], torch.full_like(col, -torch.inf)
        for batch, r in zip(A.split(step), (row - given).split(step)):
            size = batch.abs()
            now = torch.where(size > 0, torch.frexp(size)[1].to(r.dtype), -torch.inf) + r[:, None] + col
            rows.append(now.amax(dim=1))
            cols = torch.maximum(cols, now.amax(dim=0))
        row -= torch.cat(rows) / 2
        col -= cols / 2
    return powers(limited(row.round().to(torch.int32), scale.dtype), scale.dtype)


def _products(A, x, y):
    """abs(A) @ x and A @ y, in batches of rows to save memory."""
    parts = [(batch.abs() @ x, batch @ y) for batch in A.split(max(1, _CHUNK // A.shape[1]))]
    return [torch.cat(part) for part in zip(*parts)]


def _grows(lu, largest):
    """Whether a column of U has entries above n times the largest one of A in this column."""
    n = len(lu)
    top = torch.zeros_like(largest)
    for i in range(0, n, 256):
        j = min(i + 256, n)
        top[i:j] = torch.maximum(top[i:j], _largest(lu[i:j, i:j].triu(), 0))
        if j < n:
            top[j:] = torch.maximum(top[j:], _largest(lu[i:j, j:], 0))
    return not bool((top <= max(n, 10) * largest).all())


def _scaled(A, scale, own):
    """A with scaled rows, in place if it is our own."""
    return A.mul_(scale[:, None]) if own else A * scale[:, None]


class DenseLU(DirectSolver):
    _rows: Any

    def __init__(self, A: torch.Tensor, own: bool = False) -> None:
        """Factor A, which is overwritten if it is our own."""
        super().__init__(A.shape[0], A.dtype, A.device)
        if not self.n:
            self._rows = None
            self._lu, self._pivots = self._factor(A)
            return
        scale = _row_scale(A)
        sizes = [_largest(A, 0)]
        if scale is not None:
            A = _scaled(A, scale, own)
            own = True
            sizes.append(_largest(A, 0))
        self._rows = scale
        self._lu, self._pivots = self._factor(A)
        if scale is None and not _grows(self._lu, *sizes):
            return
        # One unknown in large units would hide the errors in others. The units can be those of all
        # columns, before and after the scaling.
        one = torch.ones_like(sizes[0])
        sizes = [one, *map(_reciprocals, sizes)]
        others = [_balance_rows] if scale is None else [_balance_rows, lambda A, scale: one]
        eps = torch.finfo(A.dtype).eps
        limit = min(10 * max(self.n, 10) * eps, eps**0.5)
        with full_precision(self.device):
            smallest = self._trial_error(A, sizes)
            # Other scales have better pivots at times.
            for other in others:
                if smallest <= limit:
                    break
                best = self._lu, self._pivots, self._rows
                old = one if scale is None else scale
                scale = other(A, old)
                A = _scaled(A, scale / old, own)
                own = True
                try:
                    self._lu, self._pivots = self._factor(A)
                    self._rows = scale
                    error = self._trial_error(A, sizes)
                except RuntimeError:  # singular or out of memory
                    error = float("inf")
                if error < smallest:
                    smallest = error
                else:
                    self._lu, self._pivots, self._rows = best
        if eps**0.5 < smallest < float("inf"):
            warnings.warn(f"dense_lu: the factors are inaccurate, a trial solve has relative "
                          f"backward error {smallest:.1e}", RuntimeWarning, stacklevel=3)

    def _factor(self, A):
        lu, pivots, info = torch.linalg.lu_factor_ex(A)
        if self.n and int(info) != 0:
            raise RuntimeError(f"Factor is exactly singular (zero pivot in column {int(info) - 1})")
        return lu, pivots

    def _trial_error(self, A, sizes) -> float:
        """Componentwise backward error of solves with the factors of A, the given or scaled matrix.

        The entries of x have the given sizes.
        """
        x = torch.stack(sizes, dim=1)
        noise = torch.from_numpy(np.random.default_rng(0).uniform(0.5, 1.5, x.shape))
        b = _products(A, x, x.to(A.dtype))[0] * noise.to(x)
        x = torch.linalg.lu_solve(self._lu, self._pivots, b.to(A.dtype))
        size, product = _products(A, x.abs(), x)
        error = float(((product - b).abs() / (size + b)).max())
        return error if error == error else float("inf")

    @property
    def nnz(self) -> int:
        return self.n * self.n

    def _tensors(self):
        return self._lu, self._pivots, *(() if self._rows is None else (self._rows,))

    def _solve(self, B):
        B = B if self._rows is None else B * self._rows
        return torch.linalg.lu_solve(self._lu, self._pivots, B.T).T.contiguous()

    def __repr__(self) -> str:
        return f"DenseLU(n={self.n}, dtype={self.dtype}, device={self.device})"


def _to_dense(A: torch.Tensor) -> torch.Tensor:
    """A CSR tensor without duplicates as a dense one. A.to_dense() takes several times the memory."""
    n, m = A.shape
    D = torch.zeros((n, m), dtype=A.dtype, device=A.device)
    ptr, col, val = A.crow_indices().to(torch.int64), A.col_indices(), A.values()
    step = max(1, _CHUNK // max(1, m))
    starts = [*range(0, n, step), n]
    bounds = ptr[starts].tolist()
    for first, last, begin, end in zip(starts, starts[1:], bounds, bounds[1:]):
        rows = torch.arange(first, last, device=A.device)
        rows = torch.repeat_interleave(rows, ptr[first:last + 1].diff(), output_size=end - begin)
        D[rows, col[begin:end].to(torch.int64)] = val[begin:end]
    return D


def dense_lu(A, *, device=None, check_finite: bool = True) -> DenseLU:
    """Factor a sparse or dense matrix as a dense one, for small systems.

    The device defaults to that of a tensor or a GPU matrix, and to the CPU otherwise.
    """
    A, device = unwrap(A, device)
    device = torch_device("cpu" if device is None else device)
    dense = isinstance(A, torch.Tensor) and A.layout == torch.strided
    if dense:
        A = dense_tensor(A, device, check_finite)
    else:
        A = csr_tensor(A, device, check_finite, copy=False)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(A.shape)}")
    return DenseLU(A) if dense else DenseLU(_to_dense(A), own=True)
