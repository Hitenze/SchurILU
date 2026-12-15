"""
Base class for ILU factorization results.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union, Any
import warnings

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend


def _magnitudes(entries):
    """Use hypot for complex data, matching std::abs in compiled kernels."""
    if np.iscomplexobj(entries):
        return np.hypot(entries.real, entries.imag)
    return np.abs(entries)


def _pivot_floor(entries):
    precision = np.finfo(entries.dtype)
    # hypot: NumPy's complex array abs depends on the CPU's SIMD path.
    mags = _magnitudes(entries)
    scale = np.max(mags, initial=0)
    return max(precision.tiny, precision.eps * (scale or 1))


def _row_mean_abs(row):
    """Sequential mean of the original stored row, including explicit zeros."""
    real = np.finfo(row.dtype).dtype.type
    if not row.size:
        return real(0)
    return np.cumsum(_magnitudes(row))[-1] / real(row.size)


def _replacement_pivot_size(row, droptol):
    """
    Size of the pivot that replaces a zero or tiny one, as in ITSOL.

    ITSOL (ilutpC, ilutc) uses ``(1e-4 + droptol) * mean_j |a_ij|``: a value
    on the scale of the row, so ``1/pivot`` stays moderate. The mean is the
    left-to-right sum of the stored entries' moduli over their count (the
    compiled kernels sum the same way). A zero or empty row, or a sum that
    overflows, falls back to 1, and the size is never below the detection
    floor.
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
    """
    Return ``(1 / pivot, replaced)``.

    A pivot with ``|pivot| < max(tiny, eps * max_j |a_ij|)`` is numerically
    zero. It is replaced by ``_replacement_pivot_size(row, droptol)`` with the
    pivot's own sign (phase for complex data; positive for an exact zero),
    and ``replaced`` is True.

    With ``floor_only`` (modified ILU(0)) the pivot is only raised to that
    floor and stays tiny. MILU keeps row sums, so a matrix with zero row sums
    gives a (near-)zero last pivot on purpose; a tiny pivot keeps A's near
    null space in the preconditioner, as Octave's ``ilu(..., 'milu', 'row')``
    does, while a row-sized one (ITSOL) breaks the compensation.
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


def _result_from_arrays(arrays, n: int, nB: int, dtype) -> "ILUResult":
    """Build an ILUResult from the arrays returned by the compiled kernels."""
    Lp, Lj, La, Up, Uj, Ua, Sp, Sj, Sa, D, npiv, first = arrays
    L = csr_matrix((La, Lj, Lp), shape=(n, n), dtype=dtype)
    U = csr_matrix((Ua, Uj, Up), shape=(n, n), dtype=dtype)
    if nB < n:
        nS = n - nB
        S = csr_matrix((Sa, Sj, Sp), shape=(nS, nS), dtype=dtype)
        E = L[nB:, :nB].tocsr()
        F = U[:nB, nB:].tocsr()
    else:
        E = F = S = None
    result = ILUResult(L, D.astype(dtype, copy=False), U, E=E, F=F, S=S, n=n, nB=nB)
    result.n_pivot_replaced = int(npiv)
    result.first_pivot_replaced = int(first)
    return result


class ILUResult:
    """
    Result of an ILU factorization.

    This class stores the L, D, U factors from ILU factorization, along with
    optional Schur complement parts (E, F, S) when partial factorization is used.

    The factorization is stored as:
        - L: Lower triangular, unit diagonal (diagonal NOT stored, implicit 1s)
        - D: Diagonal of U stored as inverse (1/d_ii)
        - U: Upper triangular, no diagonal (diagonal stored in D)
        - E: Lower-left block (E * U^{-1}) when nB < n
        - F: Upper-right block (L^{-1} * F) when nB < n
        - S: Schur complement when nB < n

    For the block structure:
        A = [B  F]    L = [LB      0  ]    U = [UB   L^{-1}F]
            [E  C]        [EU^{-1} 0  ]        [0    0      ]

    Attributes
    ----------
    L : csr_matrix
        Lower triangular factor (without diagonal).
    D : ndarray
        Diagonal of U as inverse values (1/d_ii).
    U : csr_matrix
        Upper triangular factor (without diagonal).
    E : csr_matrix or None
        Lower-left block E * U^{-1} (None if nB == n).
    F : csr_matrix or None
        Upper-right block L^{-1} * F (None if nB == n).
    S : csr_matrix or None
        Schur complement (None if nB == n).
    n : int
        Matrix dimension.
    nB : int
        Size of the B block (nB == n means full factorization).
    dtype : numpy dtype
        Data type of the factorization.
    """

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
    ) -> None:
        """
        Initialize ILUResult.

        Parameters
        ----------
        L : csr_matrix
            Lower triangular factor (without diagonal).
        D : ndarray
            Diagonal of U as inverse values (1/d_ii).
        U : csr_matrix
            Upper triangular factor (without diagonal).
        E : csr_matrix, optional
            Lower-left block.
        F : csr_matrix, optional
            Upper-right block.
        S : csr_matrix, optional
            Schur complement.
        n : int, optional
            Matrix dimension (inferred from L if not provided).
        nB : int, optional
            Size of B block (n if not provided).
        """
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
        self.n_pivot_replaced = 0
        self.first_pivot_replaced = -1
        if not (np.isfinite(D).all() and np.isfinite(L.data).all() and np.isfinite(U.data).all()):
            warnings.warn("ILU factors contain NaN or Inf (zero or tiny pivots); "
                          "a reordering such as ddpq may help", RuntimeWarning, stacklevel=3)

    def to_complete(self) -> Tuple[csr_matrix, csr_matrix]:
        """
        Convert to complete L and U matrices with diagonals.

        Returns complete L (with unit diagonal) and U (with diagonal from D).
        Only returns the B block factors (first nB rows/cols).

        Returns
        -------
        L_complete : csr_matrix
            Complete lower triangular matrix (nB x nB) with unit diagonal.
        U_complete : csr_matrix
            Complete upper triangular matrix (nB x nB) with diagonal.
        """
        nB = self.nB

        # Extract B block of L (first nB rows, first nB cols)
        L_B = self.L[:nB, :nB]
        U_B = self.U[:nB, :nB]

        # Add unit diagonal to L
        L_complete = L_B + sparse.eye(nB, format='csr', dtype=self.dtype)

        # Add diagonal to U (D stores inverse: use 1/D)
        D_diag = diags(1.0 / self.D[:nB], 0, format='csr', dtype=self.dtype)
        U_complete = U_B + D_diag

        return L_complete, U_complete

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """
        Solve the preconditioner system: M * x = b, where M ~ L * D^{-1} * U.

        This solves: L * D^{-1} * U * x = b
        Which is: x = U^{-1} * D * L^{-1} * b

        For partial factorization (nB < n), only solves the B block.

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
        b_arr = np.asarray(b)
        if b_arr.shape not in ((self.n,), (self.n, 1)):
            raise ValueError(
                f"b must have shape ({self.n},) or ({self.n}, 1), got {b_arr.shape}"
            )
        b_arr = b_arr.reshape(-1)
        b_arr = b_arr.astype(np.result_type(self.dtype, b_arr.dtype), copy=False)

        if _backend._use_compiled(b_arr.dtype):
            return self._solve_compiled(b_arr)

        if self.nB == self.n:
            # Full factorization: solve L * y = b, then U * x = D * y
            return self._solve_full(b_arr)
        else:
            # Partial factorization: only solve B block
            return self._solve_partial(b_arr)

    def _compiled_factors(self, dtype: np.dtype):
        """Factor arrays in `dtype` for the compiled solve, cached per dtype."""
        key = (np.dtype(dtype), id(self.L), id(self.U), id(self.D))
        cache = self.__dict__.setdefault("_compiled_cache", {})
        hit = cache.get(key[0])
        if hit is not None and hit[0] == key:
            return hit[1]
        L = self.L.tocsr() if not isinstance(self.L, csr_matrix) else self.L
        U = self.U.tocsr() if not isinstance(self.U, csr_matrix) else self.U
        Lp, Lj, La = _backend._csr_args(L)
        Up, Uj, Ua = _backend._csr_args(U)
        if Lp.dtype != Up.dtype:
            Lp, Lj = Lp.astype(np.int64), Lj.astype(np.int64)
            Up, Uj = Up.astype(np.int64), Uj.astype(np.int64)
        arrays = (
            Lp, Lj, np.ascontiguousarray(La, dtype=dtype),
            Up, Uj, np.ascontiguousarray(Ua, dtype=dtype),
            np.ascontiguousarray(np.asarray(self.D).reshape(-1), dtype=dtype),
        )
        cache[key[0]] = (key, arrays)
        return arrays

    def _solve_compiled(self, b: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Triangular solves with the compiled kernels."""
        Lp, Lj, La, Up, Uj, Ua, D = self._compiled_factors(b.dtype)
        return _backend._core.lu_solve(
            Lp, Lj, La, Up, Uj, Ua, D, np.ascontiguousarray(b),
            self.nB, self.nB != self.n,
        )

    def _solve_full(self, b: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Solve with full factorization."""
        n = self.n

        # Forward solve: L * z = b (L has unit diagonal)
        z = self._forward_solve(b)

        # Backward solve: U_complete * x = z (includes diagonal from D)
        x = self._backward_solve(z)

        return x

    def _solve_partial(self, b: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Solve with partial factorization (B block only)."""
        n = self.n
        nB = self.nB
        x = np.empty(n, dtype=b.dtype)

        # Only solve the B block part
        b_B = b[:nB]

        # Forward solve: L_B * z = b_B
        z = self._forward_solve_block(b_B, nB)

        # Backward solve: U_B_complete * x_B = z (includes diagonal from D)
        x[:nB] = self._backward_solve_block(z, nB)

        # For the C block, just copy (no factorization there)
        x[nB:] = b[nB:]

        return x

    def _forward_solve(self, b: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """
        Forward solve: L * y = b where L has unit diagonal.
        L is stored without diagonal.
        """
        n = self.n
        y = b.copy()

        L_indptr = self.L.indptr
        L_indices = self.L.indices
        L_data = self.L.data

        for i in range(n):
            # y[i] = b[i] - sum(L[i,j] * y[j] for j < i)
            start = L_indptr[i]
            end = L_indptr[i + 1]
            for k in range(start, end):
                j = L_indices[k]
                y[i] -= L_data[k] * y[j]
            # Unit diagonal, so no division needed

        return y

    def _backward_solve(self, z: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """
        Backward solve: U_complete * x = z where U_complete = U + diag(1/D).
        D stores inverse of diagonal, so diagonal of U_complete is 1/D[i].
        """
        n = self.n
        x = z.copy()

        U_indptr = self.U.indptr
        U_indices = self.U.indices
        U_data = self.U.data

        for i in range(n - 1, -1, -1):
            # x[i] = (z[i] - sum(U[i,j] * x[j] for j > i)) / (1/D[i])
            #      = (z[i] - sum(U[i,j] * x[j] for j > i)) * D[i]
            start = U_indptr[i]
            end = U_indptr[i + 1]
            for k in range(start, end):
                j = U_indices[k]
                x[i] -= U_data[k] * x[j]
            x[i] *= self.D[i]

        return x

    def _forward_solve_block(self, b: npt.NDArray[Any], nB: int) -> npt.NDArray[Any]:
        """Forward solve for B block only."""
        y = b.copy()

        L_indptr = self.L.indptr
        L_indices = self.L.indices
        L_data = self.L.data

        for i in range(nB):
            start = L_indptr[i]
            end = L_indptr[i + 1]
            for k in range(start, end):
                j = L_indices[k]
                if j < nB:
                    y[i] -= L_data[k] * y[j]

        return y

    def _backward_solve_block(self, z: npt.NDArray[Any], nB: int) -> npt.NDArray[Any]:
        """Backward solve for B block only, including diagonal from D."""
        x = z.copy()

        U_indptr = self.U.indptr
        U_indices = self.U.indices
        U_data = self.U.data

        for i in range(nB - 1, -1, -1):
            start = U_indptr[i]
            end = U_indptr[i + 1]
            for k in range(start, end):
                j = U_indices[k]
                if j < nB:
                    x[i] -= U_data[k] * x[j]
            x[i] *= self.D[i]

        return x

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """
        Make the ILUResult callable for use as a preconditioner.

        Parameters
        ----------
        b : ndarray
            Right-hand side vector.

        Returns
        -------
        x : ndarray
            Solution to preconditioner system.
        """
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        """
        Convert to a scipy LinearOperator for the preconditioner solve.

        Returns
        -------
        M : LinearOperator
            Linear operator that applies the preconditioner solve.
        """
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
