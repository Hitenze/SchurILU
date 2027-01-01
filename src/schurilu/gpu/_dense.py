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


def _reciprocals(largest):
    """Powers of two near 1 / largest."""
    return powers(limited(-torch.frexp(largest)[1], largest.dtype), largest.dtype)


def _balance(A, largest):
    """Scale rows and columns of A in place to largest entries of about 1. Return the scales."""
    dtype = largest[0].dtype
    exponents = [torch.zeros_like(x, dtype=torch.int32) for x in largest]
    for _ in range(10):
        for dim, x in ((1, exponents[0]), (0, exponents[1])):
            half = torch.div(torch.frexp(_largest(A, dim))[1] + 1, 2, rounding_mode="floor")
            step = powers(limited(x - half, dtype) - x, dtype)
            A *= step[:, None] if dim else step
            x.copy_(limited(x - half, dtype))
    return [powers(x, dtype) for x in exponents]


def _products(A, x, y):
    """abs(A) @ x and A @ y, in batches of rows to save memory."""
    parts = [(batch.abs() @ x, batch @ y) for batch in A.split(max(1, _CHUNK // A.shape[1]))]
    return [torch.cat(part) for part in zip(*parts)]


class DenseLU(DirectSolver):
    _lu: Any
    _pivots: Any
    _scales: Any = None

    def __init__(self, A: torch.Tensor, own: bool = False) -> None:
        """Factor A, which is overwritten if it is our own.

        Rows and columns are scaled first unless their largest entries are within a factor of 10.
        Without this, partial pivoting fails for equations in very different units.
        """
        super().__init__(A.shape[0], A.dtype, A.device)
        largest = [_largest(A, 1), _largest(A, 0)] if self.n else []
        if not largest or not bool(torch.stack([x.min() < x.max() / 10 for x in largest]).any()):
            self._factor(A)
            return
        A = A if own else A.clone()
        one, units = torch.ones_like(largest[1]), _reciprocals(largest[1])
        scales = self._scales = _balance(A, largest)
        self._factor(A)
        eps = torch.finfo(A.dtype).eps
        limit = min(10 * max(self.n, 10) * eps, eps**0.5)
        with full_precision(self.device):
            errors = self._trial_errors(A, units)
            # Other scales have better pivots at times.
            for other in ([_reciprocals(largest[0]), one], [one, one]):
                if errors[0] <= limit and errors[1] <= eps**0.5:
                    break
                best = self._lu, self._pivots, self._scales
                A *= (other[0] / scales[0])[:, None]
                A *= other[1] / scales[1]
                scales = self._scales = other
                try:
                    self._factor(A)
                    new = self._trial_errors(A, units)
                except RuntimeError:  # singular or out of memory
                    new = [float("inf")]
                # The usual solution decides, and the other one if the usual one does not lose.
                if max(new) < max(errors) and new[0] <= max(limit / 10, errors[0]):
                    errors = new
                else:
                    self._lu, self._pivots, self._scales = best
        if eps**0.5 < errors[0] < float("inf"):
            warnings.warn(f"dense_lu: the factors are inaccurate, a trial solve has relative "
                          f"backward error {errors[0]:.1e}", RuntimeWarning, stacklevel=3)

    def _factor(self, A) -> None:
        self._lu, self._pivots, info = torch.linalg.lu_factor_ex(A)
        if self.n and int(info) != 0:
            raise RuntimeError(f"Factor is exactly singular (zero pivot in column {int(info) - 1})")

    def _trial_errors(self, A, units) -> "list[float]":
        """Componentwise backward errors of two solves with the scaled A.

        One is for a usual solution, the other for the largest in the units of the columns.
        """
        noise, sign = torch.from_numpy(np.random.default_rng(0).uniform(0.5, 1.5, (2, self.n))).to(units)
        usual = torch.where(sign < 1, -noise, noise)
        X = torch.stack([usual, units], dim=1) / self._scales[1][:, None]
        size, b = _products(A, X, X.to(A.dtype))
        b[:, 1] = size[:, 1] * noise
        x = torch.linalg.lu_solve(self._lu, self._pivots, b)
        size, product = _products(A, x.abs(), x)
        errors = ((product - b).abs() / (size + b.abs())).amax(dim=0)
        return torch.where(errors >= 0, errors, torch.inf).tolist()

    @property
    def nnz(self) -> int:
        return self.n * self.n

    def _tensors(self):
        return self._lu, self._pivots, *(self._scales or ())

    def _solve(self, B):
        if self._scales is None:
            return torch.linalg.lu_solve(self._lu, self._pivots, B.T).T.contiguous()
        r, c = self._scales
        return torch.linalg.lu_solve(self._lu, self._pivots, (B * r).T).T * c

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
