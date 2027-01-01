from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operators import csr, native_solve, solve_columns, vector, vectors
from schurilu.utils._helpers import _canonical_csr, _check_finite, get_dtype

from ._schur import TwoLevel


def _factor_input(A, dtype, *, double_work=False,
                  check_finite=True) -> Tuple[csr_matrix, np.dtype]:
    A = _canonical_csr(A, dtype, check_finite)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix A must be square, got shape {A.shape}")
    dtype = get_dtype(A, dtype)
    if dtype.kind not in "fc":
        raise TypeError(f"dtype must be a floating or complex type, got {dtype}")
    if A.dtype.kind == "c" and dtype.kind != "c":
        raise ValueError(f"A is complex but dtype {dtype} is real")
    work = (np.complex128 if dtype.kind == "c" else np.float64) if double_work else dtype
    if A.dtype != work:
        with np.errstate(over="ignore"):
            A = A.astype(work, copy=False)
        if check_finite:
            _check_finite(A.data, work)
    return A, dtype


def _on_gpu(A, backend=None) -> bool:
    """Whether A is a matrix on a GPU, whose vectors are tensors."""
    if getattr(A, "tensors", False) is not True:
        return False
    if backend is not None:
        raise TypeError("backend= selects CPU kernels; remove it for a matrix on a GPU")
    return True


def _magnitudes(entries):
    if np.iscomplexobj(entries):
        return np.hypot(entries.real, entries.imag)
    return np.abs(entries)


def _subtract_scaled(w, columns, multiplier, row):
    if w.dtype.kind == "c":
        a = w.dtype.type(multiplier)
        w.real[columns] -= a.real * row.real - a.imag * row.imag
        w.imag[columns] -= a.real * row.imag + a.imag * row.real
    else:
        w[columns] -= multiplier * row


def _pivot_floor(entries, typical):
    precision = np.finfo(entries.dtype)
    with np.errstate(over="ignore"):
        scale = np.max(_magnitudes(entries), initial=0)
    if np.isinf(scale):
        return np.max(_magnitudes(entries * precision.eps))
    size = precision.eps * scale if scale else precision.dtype.type(typical.times(precision.eps))
    return max(precision.tiny, size)


def _row_mean_abs(row):
    info = np.finfo(row.dtype)
    real = info.dtype.type
    if not row.size:
        return real(0)
    with np.errstate(over="ignore"):
        total = np.cumsum(_magnitudes(row))[-1]
        if np.isinf(total):
            total = np.cumsum(_magnitudes(row * info.tiny))[-1]
            return (total / real(row.size)) / info.tiny
    return total / real(row.size)


def _row_norm2(values, factor=1):
    real = np.finfo(values.dtype).dtype.type
    scale, ssq = real(0), real(1)
    for x in np.ascontiguousarray(values).view(real):
        ax = abs(x)
        if ax > scale:
            r = scale / ax
            ssq = real(1) + ssq * r * r
            scale = ax
        elif ax:
            r = ax / scale
            ssq += r * r
    with np.errstate(over="ignore"):
        root = np.sqrt(ssq)
        length = scale * root
        return (scale * factor) * root if np.isinf(length) else factor * length


# The pivot of an all-zero row, relative to the mean magnitude of the entries of A.
_ZERO_ROW_PIVOT = 0.03


class _TypicalSize:
    """The mean magnitude of the entries of A, or 1 if they are all zero."""

    def __init__(self, entries):
        self._entries = entries
        self._mean, self._scale = None, 1.

    def _scaled_mean(self):
        entries = self._entries
        wide = np.complex128 if entries.dtype.kind == "c" else np.float64
        with np.errstate(over="ignore"):
            total = np.cumsum(_magnitudes(entries.astype(wide) * self._scale))
        return total[-1] / total.size if total.size else 0.

    def times(self, factor):
        """factor times the mean, which can itself exceed the largest number."""
        if self._mean is None:
            self._mean = self._scaled_mean()
            if np.isinf(self._mean):
                self._scale = np.finfo(np.float64).tiny
                self._mean = self._scaled_mean()
            self._mean = float(self._mean) if self._mean > 0 else 1.
        return float(factor) * self._mean / self._scale


def _replacement_pivot_size(row, droptol, typical):
    real = np.finfo(row.dtype).dtype.type
    floor = _pivot_floor(row, typical)
    mean = _row_mean_abs(row)
    if mean:
        size = real(1e-4 + droptol) * mean
    else:
        size = max(real(typical.times(_ZERO_ROW_PIVOT)), floor)
    if not (size > 0 and np.isfinite(size)):
        size = real(1)
    if size < floor:
        size = real(floor)
    return size


def _reciprocal(pivot):
    if pivot.dtype.kind == "c":
        if max(abs(pivot.real), abs(pivot.imag)) > np.finfo(pivot.dtype).max / 2:
            return pivot.dtype.type(.5) / (pivot * .5)
    return pivot.dtype.type(1) / pivot


def _inverse_pivot(pivot, row, typical, droptol=0.0, floor_only=False):
    floor = _pivot_floor(row, typical)
    if np.iscomplexobj(pivot):
        if max(abs(pivot.real), abs(pivot.imag)) >= floor:
            return _reciprocal(row.dtype.type(pivot)), False
        magnitude = np.hypot(pivot.real, pivot.imag)
    else:
        magnitude = abs(pivot)
    replaced = False
    if magnitude < floor:
        replaced = True
        if floor_only:
            size = np.finfo(row.dtype).dtype.type(floor)
        else:
            size = _replacement_pivot_size(row, droptol, typical)
        pivot = _resize_pivot(pivot, magnitude, size)
    return _reciprocal(row.dtype.type(pivot)), replaced


def _resize_pivot(pivot, magnitude, size):
    """Give a nonzero pivot a new magnitude and keep its phase; an exact zero becomes positive."""
    if magnitude == 0:
        return size
    phase = pivot.real / magnitude
    if np.iscomplexobj(pivot):
        phase += 1j * (pivot.imag / magnitude)
    return phase * size


def _vanishing(pivot, limits):
    """Whether a pivot is zero or so small that its reciprocal exceeds limits.max.

    ilutp and arms replace only these. iluc also tests for rounding errors.
    """
    return abs(pivot) <= pivot.real.dtype.type(1) / pivot.real.dtype.type(limits.max)


def _replacement_pivot(pivot, size, limits):
    if size == 0 and pivot == 0:
        return pivot.dtype.type(1)
    real = pivot.real.dtype.type
    return pivot.dtype.type(_resize_pivot(pivot, abs(pivot), max(real(size), real(limits.tiny))))


def _warn_replaced_pivots(count: int, first: int, name: str) -> None:
    if count:
        warnings.warn(
            f"{name}: replaced {count} zero or tiny pivot(s), first in row {first}",
            RuntimeWarning,
            stacklevel=3,
        )


def _factor_block(method, block, zero_block_pivots, **options):
    """ILU of a block of a matrix. If the block is zero, its pivots are zero_block_pivots()."""
    n = block.shape[0]
    if n == 0 or block.data.any():
        return method(block, **options)
    # Not below the smallest pivot that the method keeps.
    pivots, tiny = zero_block_pivots(), np.finfo(block.dtype).tiny
    pivots = np.where(np.abs(pivots) < tiny, tiny, pivots).astype(block.dtype)
    M = method(diags(pivots).tocsr(), **options)
    M.n_pivot_replaced, M.first_pivot_replaced = n, 0
    _warn_replaced_pivots(n, 0, method.__name__)
    return M


_ZERO_BLOCK_PIVOT = 0.02
# One term this far above the median of its sum: the rest of the sum is lost to rounding.
_DOMINANT_TERM = 1e6
# A diagonal entry so far below the size of its row and column says nothing about the pivot.
_SMALL_DIAGONAL = 1e-5


def _row_maxima(A):
    return A.max(axis=1).toarray().ravel()


def _schur_diagonal(A, ids, eliminated):
    """Diagonal of -E D^-1 F in the rows ids, with the diagonal D of A in the rows eliminated.
    Zero where there is no usable estimate."""
    d = A.diagonal()[eliminated]
    used = d != 0
    if not used.any():
        return np.zeros(len(ids), dtype=A.dtype)
    eliminated, d = eliminated[used], d[used]
    size = _magnitudes(d)
    root = np.sqrt(size)
    left = (A[ids][:, eliminated] @ diags(1 / root)).tocsr()
    right = (diags(size / d / root) @ A[eliminated][:, ids]).T.tocsr()
    terms = csr_matrix(left.multiply(right))
    terms.eliminate_zeros()
    count = np.diff(terms.indptr)
    sizes = _magnitudes(terms.data)
    total = np.asarray(csr_matrix((sizes, terms.indices, terms.indptr),
                                  shape=terms.shape).sum(axis=1)).ravel()
    estimate = -np.asarray(terms.sum(axis=1)).ravel()
    estimate = np.where(_magnitudes(estimate) > _ZERO_ROW_PIVOT * total, estimate, total)
    order = np.lexsort((sizes, np.repeat(np.arange(len(ids)), count)))
    some = np.flatnonzero(count)
    median = sizes[order[terms.indptr[some] + (count[some] - 1) // 2]]
    largest = sizes[order[terms.indptr[some + 1] - 1]]
    estimate[some[~(largest <= _DOMINANT_TERM * median)]] = 0
    # The size of a row of E D^-1 F times that of a column, with E and F balanced.
    left, right = (csr_matrix((_magnitudes(X.data), X.indices, X.indptr), shape=X.shape)
                   for X in (left, right))
    balance = np.sqrt(_row_maxima(right.T) / _row_maxima(left.T))
    balance[~((balance > 0) & np.isfinite(balance))] = 1
    bound = _row_maxima(left @ diags(balance)) * _row_maxima(right @ diags(1 / balance))
    usable = np.isfinite(total) & (_magnitudes(estimate) >= _SMALL_DIAGONAL * bound)
    return np.where(usable, estimate, 0)


def _zero_block_pivots(A, rows, cols, eliminated=None):
    """The pivots of an all-zero block of A, relative to the largest entry of A in the row and the
    column of each pivot. Neither tiny entries there nor huge entries elsewhere change them.
    With the rows eliminated before the block, an estimate of the diagonal of its Schur complement
    comes first: it follows any scaling of the rows and columns of A."""
    data = A.data.astype(np.complex128 if A.dtype.kind == "c" else np.float64)
    parts = data.view(np.float64)
    # Scaled by a power of two, the moduli do not overflow.
    shift = int(np.frexp(np.max(np.abs(parts), initial=0))[1])
    with np.errstate(under="ignore"):
        sizes = csr_matrix((_magnitudes(np.ldexp(parts, -shift).view(data.dtype)),
                            A.indices, A.indptr), shape=A.shape)
        largest = np.maximum(_row_maxima(sizes[rows]), _row_maxima(sizes[:, cols].T))
        pivots = np.ldexp(_ZERO_BLOCK_PIVOT * largest, shift)
    pivots[largest == 0] = _ZERO_BLOCK_PIVOT
    if eliminated is None or not len(eliminated):
        return pivots
    scaled = csr_matrix((np.ldexp(parts, -shift).view(data.dtype), A.indices, A.indptr),
                        shape=A.shape)
    with np.errstate(all="ignore"):
        estimate = _schur_diagonal(scaled, rows, eliminated)
        estimate = np.ldexp(estimate.view(np.float64), shift).view(data.dtype)
        size = _magnitudes(estimate)
    usable = (size > 0) & (size <= np.finfo(A.dtype).max)
    return np.where(usable, estimate, pivots)


def _warn_unstable_solve(result, name: str) -> None:
    """Warn when finite factors still overflow in the triangular solves (pivot growth)."""
    if result._overflows():
        warnings.warn(
            f"{name}: the factors are finite but the triangular solves overflow "
            "(unstable factorization: pivot growth)",
            RuntimeWarning,
            stacklevel=3,
        )


def _overflows(result) -> bool:
    """Solve for a right-hand side of the size of the pivots, so that the scaling of A cancels."""
    n = result.nB
    if n == 0:
        return False
    D = result._diagonal()
    if not (np.isfinite(D).all() and np.isfinite(result.L.data).all()
            and np.isfinite(result.U.data).all()):
        return False
    dtype = result.dtype
    precision = np.finfo(dtype)

    def unstable(rhs, shift):
        y = np.zeros(result.n, dtype=dtype)
        y[:n] = np.ldexp(rhs, -shift) if shift else rhs
        if result.backend == "cpp" and dtype in _backend._SUPPORTED:
            y = result._solve_compiled(y)
        else:
            result._forward(y)
            result._backward(y)
        # Scaling the trial right-hand side scales the solution by the same amount.
        limit = np.ldexp(np.sqrt(precision.max), -shift)
        return not np.isfinite(y).all() or np.max(_magnitudes(y[:n])) > limit

    with np.errstate(all="ignore"):
        pivots = 1 / _magnitudes(D[:n])
        # The reciprocal of a rounded inverse pivot can just exceed the dtype's range.
        np.minimum(pivots, precision.max, out=pivots)
        shift = max(0, int(np.frexp(np.max(pivots))[1]) - precision.maxexp // 2)
        if shift and np.min(pivots) < np.ldexp(precision.tiny, shift):
            # No common scale leaves room for sums of large pivots and keeps
            # the small ones normal. Probe the two groups separately.
            small = pivots < np.ldexp(precision.tiny, shift)
            return (unstable(np.where(small, 0, pivots), shift)
                    or unstable(np.where(small, pivots, 0), 0))
        return unstable(pivots, shift)


_INT32_MAX = np.iinfo(np.int32).max


def _factor_csr(ptr, cols, values, n, dtype):
    if _backend._runtime() is not None and ptr.dtype == cols.dtype == np.int64:
        # The parallel solve reads 64-bit indices, so keep the kernel's arrays
        # instead of narrowing them here and widening them again for the plan.
        matrix = csr_matrix((n, n), dtype=dtype)
        matrix.indptr, matrix.indices = ptr, cols
        matrix.data = values.astype(dtype, copy=False)
        return matrix
    if max(n, cols.size) <= _INT32_MAX:
        ptr = ptr.astype(np.int32, copy=False)
        cols = cols.astype(np.int32, copy=False)
    return csr_matrix((values, cols, ptr), shape=(n, n), dtype=dtype)


def _result_from_arrays(arrays, n: int, nB: int, dtype, *, backend="cpp") -> "ILUResult":
    Lp, Lj, La, Up, Uj, Ua, Sp, Sj, Sa, D, npiv, first = arrays
    L = _factor_csr(Lp, Lj, La, n, dtype)
    U = _factor_csr(Up, Uj, Ua, n, dtype)
    if nB < n:
        S = _factor_csr(Sp, Sj, Sa, n - nB, dtype)
        E = L[nB:, :nB]
        F = U[:nB, nB:]
    else:
        E = F = S = None
    result = ILUResult(L, D.astype(dtype, copy=False), U, E=E, F=F, S=S, n=n, nB=nB, backend=backend)
    result.n_pivot_replaced = int(npiv)
    result.first_pivot_replaced = int(first)
    return result


@native_solve
class ILUResult:
    """Unit lower L, reciprocal pivots D, strict upper U and optional Schur blocks."""

    _nonfinite_message = "ILU factors contain NaN or Inf"
    _overflows = _overflows

    def __init__(
        self,
        L: csr_matrix,
        D: npt.NDArray[Any],
        U: csr_matrix,
        E: Optional[csr_matrix] = None,
        F: Optional[csr_matrix] = None,
        S: Optional[csr_matrix] = None,
        n: Optional[int] = None,
        nB: Optional[int] = None,
        *,
        backend: Optional[str] = None,
    ) -> None:
        self.L = L
        self.D = D
        self.U = U
        self.E = E
        self.F = F
        self.S = S

        if n is None:
            n = L.shape[0]
        self.n = n

        if nB is None:
            nB = n
        self.nB = nB

        self.backend = _backend._resolve(backend, self.dtype)
        self.n_pivot_replaced = 0
        self.first_pivot_replaced = -1
        if not (np.isfinite(D).all() and np.isfinite(L.data).all() and np.isfinite(U.data).all()):
            warnings.warn(self._nonfinite_message, RuntimeWarning, stacklevel=3)

    @property
    def dtype(self):
        return np.result_type(self.L.dtype, self.U.dtype, np.asarray(self.D).dtype)

    def _diagonal(self):
        d = np.asarray(self.D)
        return d if d.ndim == 1 else d.reshape(-1)

    def to_complete(self) -> Tuple[csr_matrix, csr_matrix]:
        """Return the two triangular factors of the leading block, including diagonals."""
        nB = self.nB

        L_B = self.L[:nB, :nB]
        U_B = self.U[:nB, :nB]

        L_complete = L_B + sparse.eye(nB, format='csr', dtype=self.dtype)

        inv = self._diagonal()[:nB]
        with np.errstate(over="ignore", invalid="ignore"):
            pivots = 1.0 / inv
        limits = np.finfo(pivots.dtype)
        edge = np.ldexp(limits.dtype.type(1), -limits.maxexp)
        mask = (np.abs(inv.real) == edge) & (inv.imag == 0)
        pivots[mask] = np.copysign(limits.max, inv.real[mask])
        if np.iscomplexobj(inv):
            mask = (np.abs(inv.imag) == edge) & (inv.real == 0)
            pivots[mask] = -1j * np.copysign(limits.max, inv.imag[mask])
        D_diag = diags(pivots, 0, format="csr", dtype=self.dtype)
        U_complete = U_B + D_diag

        return L_complete, U_complete

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        rhs = vectors(b, self.n)
        dtype = self.dtype
        if rhs.dtype != dtype or not dtype.isnative:
            dtype = np.result_type(dtype, rhs.dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return self._solve_compiled(np.ascontiguousarray(rhs, dtype=dtype))
        if rhs.ndim == 2:
            return solve_columns(lambda x: ILUResult.solve(self, x), rhs, dtype)

        x = rhs.astype(dtype, copy=True)
        self._forward(x)
        self._backward(x)
        return x

    def with_schur_solver(self, solver, *, p=None, q=None) -> TwoLevel:
        """Combine the leading factors with a solver for S and optional permutations."""
        return TwoLevel(self, solver, p=p, q=q)

    def _native(self, dtype):
        return ("ilu", self.nB, csr(self.L, dtype), csr(self.U, dtype),
                np.ascontiguousarray(self._diagonal(), dtype=dtype))

    def _compiled_factors(self, dtype: np.dtype):
        L, U = self.L.tocsr(), self.U.tocsr()
        Lp, Lj = L.indptr, L.indices
        Up, Uj = U.indptr, U.indices
        index = np.int32 if Lp.dtype == Lj.dtype == Up.dtype == Uj.dtype == np.int32 else np.int64
        return (
            np.ascontiguousarray(Lp, index), np.ascontiguousarray(Lj, index),
            np.ascontiguousarray(L.data, dtype),
            np.ascontiguousarray(Up, index), np.ascontiguousarray(Uj, index),
            np.ascontiguousarray(U.data, dtype),
            np.ascontiguousarray(self._diagonal(), dtype),
        )

    def _solve_compiled(self, b: npt.NDArray[Any]) -> npt.NDArray[Any]:
        Lp, Lj, La, Up, Uj, Ua, D = self._compiled_factors(b.dtype)
        solve = _backend._core.lu_solve if b.ndim == 1 else _backend._core.lu_solve_block
        return solve(
            Lp, Lj, La, Up, Uj, Ua, D, b,
            self.nB, self.nB != self.n,
        ).reshape(b.shape)

    def _forward(self, x):
        L = self.L.tocsr()
        ptr, col, data = L.indptr, L.indices, L.data
        for i in range(self.nB):
            for j in range(ptr[i], ptr[i + 1]):
                x[i] -= data[j] * x[col[j]]

    def _backward(self, x):
        U = self.U.tocsr()
        ptr, col, data = U.indptr, U.indices, U.data
        diagonal = self._diagonal()
        for i in range(self.nB - 1, -1, -1):
            for j in range(ptr[i], ptr[i + 1]):
                if col[j] < self.nB:
                    x[i] -= data[j] * x[col[j]]
            x[i] *= diagonal[i]

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        n = self.n
        dtype = self.dtype

        return LinearOperator(
            shape=(n, n),
            matvec=self.solve,
            dtype=dtype
        )

    @property
    def nnz(self) -> int:
        total = self.L.nnz + self.U.nnz
        if self.S is not None:
            total += self.S.nnz
        return total

    def __repr__(self) -> str:
        s = f"ILUResult(n={self.n}, nB={self.nB}, "
        s += f"nnz(L)={self.L.nnz}, nnz(U)={self.U.nnz}"
        if self.S is not None:
            s += f", nnz(S)={self.S.nnz}"
        s += f", dtype={self.dtype})"
        return s
