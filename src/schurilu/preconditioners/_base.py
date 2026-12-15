"""Shared pivot handling, storage and triangular solves for incomplete LU."""

from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operators import csr, vector
from schurilu.utils._helpers import ensure_csr, get_dtype


def _factor_input(A, dtype, *, double_work=False):
    """Normalize the input and reject lossy complex-to-real casts."""
    A = ensure_csr(A)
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
    if not np.isfinite(A.data).all():
        raise ValueError("Matrix A contains NaN or Inf entries in the working precision")
    return A, dtype


def _magnitudes(entries):
    """Use hypot to match std::abs across NumPy SIMD implementations."""
    if np.iscomplexobj(entries):
        return np.hypot(entries.real, entries.imag)
    return np.abs(entries)


def _subtract_scaled(w, columns, multiplier, row):
    """Evaluate complex products in the same order as the scalar C++ kernel."""
    if w.dtype.kind == "c":
        a = w.dtype.type(multiplier)
        w.real[columns] -= a.real * row.real - a.imag * row.imag
        w.imag[columns] -= a.real * row.imag + a.imag * row.real
    else:
        w[columns] -= multiplier * row


def _pivot_floor(entries):
    precision = np.finfo(entries.dtype)
    mags = _magnitudes(entries)
    scale = np.max(mags, initial=0)
    return max(precision.tiny, precision.eps * (scale or 1))


def _row_mean_abs(row):
    """Sequential mean of the original stored row, including explicit zeros."""
    real = np.finfo(row.dtype).dtype.type
    if not row.size:
        return real(0)
    return np.cumsum(_magnitudes(row))[-1] / real(row.size)


def _row_norm2(values):
    """Scaled sum of squares in the same order as common.hpp::row_norm2."""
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
    return scale * np.sqrt(ssq)


def _replacement_pivot_size(row, droptol):
    """Choose an ITSOL-style replacement on the scale of the original row.

    Compute (1e-4 + droptol) times the mean magnitude of the stored entries
    in the same order as the compiled kernel. Use one for zero or nonfinite
    results before applying the numerical floor.
    """
    real = np.finfo(row.dtype).dtype.type
    floor = _pivot_floor(row)
    if row.size:
        mean = _row_mean_abs(row)
        size = real(1e-4 + droptol) * mean
    else:
        size = real(0)
    if not (size > 0 and np.isfinite(size)):
        size = real(1)
    if size < floor:
        size = real(floor)
    return size


def _inverse_pivot(pivot, row, droptol=0.0, floor_only=False):
    """Return the reciprocal pivot and whether it required replacement.

    Replace magnitudes below max(tiny, eps * row_max). Keep the original
    sign or phase, taking an exact zero to a positive real value.
    MILU(0) raises the magnitude only to the numerical floor.
    For matrices with zero row sums this preserves the near-null mode
    associated with the small final pivot, as in Octave's row MILU.
    """
    floor = _pivot_floor(row)
    magnitude = np.hypot(pivot.real, pivot.imag) if np.iscomplexobj(pivot) else abs(pivot)
    replaced = False
    if magnitude < floor:
        replaced = True
        if floor_only:
            size = np.finfo(row.dtype).dtype.type(floor)
        else:
            size = _replacement_pivot_size(row, droptol)
        if magnitude == 0:
            pivot = size
        else:
            phase = pivot.real / magnitude
            if np.iscomplexobj(pivot):
                phase += 1j * (pivot.imag / magnitude)
            pivot = phase * size
    return row.dtype.type(1) / pivot, replaced


def _warn_replaced_pivots(count: int, first: int, name: str, floor_only: bool = False) -> None:
    """One warning per factorization when pivots were replaced."""
    if count:
        how = ("raised to max(tiny, eps * max|a_ij|) of their row (modified ILU "
               "keeps them tiny, as Octave's milu does)" if floor_only else
               "replaced by (1e-4 + droptol) * mean|a_ij| of their row, as in ITSOL")
        warnings.warn(
            f"{name}: {count} zero or tiny pivot(s) (first in row {first}) were "
            f"{how}; A may be singular or need pivoting or a reordering (see ilutp)",
            RuntimeWarning,
            stacklevel=3,
        )


_INT32_MAX = np.iinfo(np.int32).max


def _factor_csr(ptr, cols, values, n, dtype):
    # For internally generated factors, n and nnz bound every index and offset.
    if max(n, cols.size) <= _INT32_MAX:
        ptr = ptr.astype(np.int32, copy=False)
        cols = cols.astype(np.int32, copy=False)
    return csr_matrix((values, cols, ptr), shape=(n, n), dtype=dtype)


def _result_from_arrays(arrays, n: int, nB: int, dtype, *, backend="cpp") -> "ILUResult":
    """Build an ILUResult from CSR arrays and reciprocal pivots."""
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


class ILUResult:
    """Incomplete LU factors and optional Schur complement.

    For a partial factorization of ``A = [[B, F], [E, C]]``, let
    ``L_B, U_B = result.to_complete()`` be the triangular factors of B.
    The transformed couplings approximate ``E U_B^{-1}`` and ``L_B^{-1} F``.

    Attributes
    ----------
    L, U : csr_matrix
        Strict triangular entries. The last rows of L and last columns of U
        also store the transformed couplings for a partial factorization.
    D : ndarray
        ``D[:nB]`` contains the reciprocal pivots of ``U_B``.
    E, F : csr_matrix or None
        Transformed lower and upper coupling blocks for ``nB < n``.
    S : csr_matrix or None
        Approximate Schur complement for ``nB < n``.
    n, nB : int
        Matrix dimension and size of the leading block.
    dtype : numpy dtype
        Factor data type.
    n_pivot_replaced : int
        Number of replaced pivots.
    first_pivot_replaced : int
        Zero-based index of the first replacement, or -1 if none.
    """

    _nonfinite_message = ("ILU factors contain NaN or Inf (zero or tiny pivots); "
                          "a reordering such as ddpq may help")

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
        """Infer n from L and default to a full factorization when nB is omitted."""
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

        self.dtype = L.dtype
        self.backend = _backend._resolve(backend, self.dtype)
        self.n_pivot_replaced = 0
        self.first_pivot_replaced = -1
        if not (np.isfinite(D).all() and np.isfinite(L.data).all() and np.isfinite(U.data).all()):
            warnings.warn(self._nonfinite_message, RuntimeWarning, stacklevel=3)

    def to_complete(self) -> Tuple[csr_matrix, csr_matrix]:
        """Return the ``nB``-by-``nB`` triangular factors with their diagonals.

        The lower factor has unit diagonal. The upper diagonal is
        ``1 / D[:nB]``.
        """
        nB = self.nB

        L_B = self.L[:nB, :nB]
        U_B = self.U[:nB, :nB]

        L_complete = L_B + sparse.eye(nB, format='csr', dtype=self.dtype)

        D_diag = diags(1.0 / self.D[:nB], 0, format='csr', dtype=self.dtype)
        U_complete = U_B + D_diag

        return L_complete, U_complete

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """
        Apply the inverse of the incomplete triangular factorization.

        Solve ``L_B U_B x[:nB] = b[:nB]`` using the leading factors from
        ``to_complete()``. For a partial factorization, pass ``b[nB:]``
        through unchanged.

        Parameters
        ----------
        b : ndarray
            Right-hand side vector of length n, shape (n,) or (n, 1).

        Returns
        -------
        x : ndarray
            Solution vector of shape (n,).

        Raises
        ------
        ValueError
            If b does not hold exactly one vector of length n.
        """
        b = vector(b, self.n)
        dtype = self.dtype
        if b.dtype != dtype or not dtype.isnative:
            dtype = np.result_type(dtype, b.dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return self._solve_compiled(np.ascontiguousarray(b, dtype=dtype))

        x = b.astype(dtype, copy=True)
        self._forward(x)
        self._backward(x)
        return x

    def with_schur_solver(self, solver, *, p=None, q=None):
        """Complete a partial factorization with an inverse action on S.

        For a factorization of A[p][:, q], supply the new-to-old row and
        column permutations. If only p is given, use it for both axes.
        """
        from ._schur import TwoLevel

        return TwoLevel(self, solver, p=p, q=q)

    def _native(self, dtype):
        return ("ilu", self.nB, csr(self.L, dtype), csr(self.U, dtype),
                np.ascontiguousarray(self.D, dtype=dtype))

    def _compiled_factors(self, dtype: np.dtype):
        """Read the current factors, including edits to the public arrays."""
        L, U = self.L.tocsr(), self.U.tocsr()
        Lp, Lj = L.indptr, L.indices
        Up, Uj = U.indptr, U.indices
        index = np.int32 if Lp.dtype == Lj.dtype == Up.dtype == Uj.dtype == np.int32 else np.int64
        D = np.ascontiguousarray(self.D, dtype)
        return (
            np.ascontiguousarray(Lp, index), np.ascontiguousarray(Lj, index),
            np.ascontiguousarray(L.data, dtype),
            np.ascontiguousarray(Up, index), np.ascontiguousarray(Uj, index),
            np.ascontiguousarray(U.data, dtype),
            D if D.ndim == 1 else D.reshape(-1),
        )

    def _solve_compiled(self, b: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Triangular solves with the compiled kernels."""
        Lp, Lj, La, Up, Uj, Ua, D = self._compiled_factors(b.dtype)
        return _backend._core.lu_solve(
            Lp, Lj, La, Up, Uj, Ua, D, b,
            self.nB, self.nB != self.n,
        )

    def _forward(self, x):
        """Solve with the unit lower factor of the leading block in place."""
        ptr, col, data = self.L.indptr, self.L.indices, self.L.data
        for i in range(self.nB):
            for j in range(ptr[i], ptr[i + 1]):
                x[i] -= data[j] * x[col[j]]

    def _backward(self, x):
        """Exclude the transformed coupling from the upper solve."""
        ptr, col, data = self.U.indptr, self.U.indices, self.U.data
        for i in range(self.nB - 1, -1, -1):
            for j in range(ptr[i], ptr[i + 1]):
                if col[j] < self.nB:
                    x[i] -= data[j] * x[col[j]]
            x[i] *= self.D[i]

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """Apply the preconditioner to a single right-hand side."""
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        """Return a SciPy LinearOperator that applies ``solve``."""
        n = self.n
        dtype = self.dtype

        return LinearOperator(
            shape=(n, n),
            matvec=self.solve,
            dtype=dtype
        )

    @property
    def nnz(self) -> int:
        """Stored entries in L, U and S. The reciprocal diagonal D is separate."""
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
