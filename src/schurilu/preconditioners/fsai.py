from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy.linalg import LinAlgError, cholesky, eigvalsh, solve_triangular
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh

from schurilu import backend as _backend
from schurilu._operators import csr, vector
from schurilu.preconditioners._base import _magnitudes
from schurilu.utils._helpers import ensure_csr, get_dtype


class FSAI0Result:
    def __init__(self, L: csr_matrix, *, backend: Optional[str] = None) -> None:
        self.L = L.tocsr()
        self.n = L.shape[0]
        self.dtype = L.dtype
        self.backend = _backend._resolve(backend, self.dtype)

    def _native(self, dtype):
        return ("fsai", csr(self.L, dtype))

    def solve(self, b: np.ndarray) -> np.ndarray:
        x = vector(b, self.n)
        dtype = np.result_type(self.dtype, x.dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return _backend._core.apply(self._native(dtype), np.ascontiguousarray(x, dtype=dtype))
        y = self.L @ x
        z = self.L.conjugate(copy=False).T @ y
        return np.asarray(z)

    def __call__(self, b: np.ndarray) -> np.ndarray:
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        return LinearOperator(shape=(self.n, self.n), matvec=self.solve, dtype=self.dtype)

    @property
    def nnz(self) -> int:
        return int(self.L.nnz)

    def __repr__(self) -> str:
        return f"FSAI0Result(n={self.n}, nnz(L)={self.L.nnz}, dtype={self.dtype})"


def _principal_submatrix(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, P: np.ndarray, dtype
) -> np.ndarray:
    """Dense A[P, P] for sorted, distinct P, read straight from canonical CSR."""
    k = P.size
    starts = indptr[P]
    lens = indptr[P + 1] - starts
    total = int(lens.sum())
    out = np.zeros((k, k), dtype=dtype)
    if total == 0:
        return out
    offs = np.repeat(starts - (np.cumsum(lens) - lens), lens)
    idx = np.arange(total) + offs
    rowid = np.repeat(np.arange(k), lens)
    cols = indices[idx]
    pos = np.searchsorted(P, cols)
    hit = pos < k
    hit[hit] = P[pos[hit]] == cols[hit]
    out[rowid[hit], pos[hit]] = data[idx[hit]]
    return out


def _is_positive_definite(A, diag, off, radii):
    """Local FSAI blocks can all be positive definite even if A is indefinite."""
    if np.any(diag <= 0):
        return False
    # Weak diagonal dominance with a strict row per component certifies
    # positive definiteness, e.g. for Dirichlet Laplacians.
    strict = diag > radii
    if strict.all():
        return True
    if np.all(diag >= radii):
        ncomp, labels = connected_components(off, directed=False)
        if np.unique(labels[strict]).size == ncomp:
            return True
    # Scale by a diagonal congruence to control the dynamic range. For
    # large matrices use a sparse eigenvalue estimate with a fixed start.
    n = A.shape[0]
    scale = 1.0 / np.sqrt(diag.astype(np.float64))
    with np.errstate(over="ignore", invalid="ignore"):
        B = A.multiply(scale[:, None]).multiply(scale).tocsr()
    if not np.isfinite(B.data).all():
        return False
    try:
        if n <= 64:
            smallest = eigvalsh(B.toarray(), check_finite=False)[0]
        else:
            start = np.random.default_rng(0).standard_normal(n)
            smallest = eigsh(B, k=1, which="SA", v0=start, tol=1e-6,
                             maxiter=256, return_eigenvectors=False)[0]
    except (ArpackError, LinAlgError) as exc:
        raise LinAlgError("fsai0 could not verify positive definiteness") from exc
    return smallest > 64 * np.finfo(np.float64).eps


def _factor(A, backend=None):
    backend = _backend._resolve(backend, A.dtype)
    """Compute the last row of the inverse Cholesky factor of each local block."""
    n = A.shape[0]
    if backend == "cpp":
        try:
            p, j, a = _backend._core.fsai0(*csr(A, A.dtype), n)
        except ValueError as exc:
            raise LinAlgError(str(exc)) from exc
        return FSAI0Result(csr_matrix((a, j, p), shape=A.shape), backend=backend)

    indptr = np.empty(n + 1, dtype=np.int64)
    indices_list: list[int] = []
    data_list = []
    indptr[0] = 0
    for i in range(n):
        start, end = A.indptr[i], A.indptr[i + 1]
        cols = A.indices[start:end]
        # Positive definiteness guarantees a stored, positive diagonal.
        P = cols[:np.searchsorted(cols, i, side="right")]
        if P.size == 1:
            data_list.append(1 / np.sqrt(A.data[start].real))
        else:
            K = _principal_submatrix(A.indptr, A.indices, A.data, P, A.dtype)
            rhs = np.zeros(P.size, dtype=A.dtype)
            rhs[-1] = 1
            try:
                L = cholesky(K, lower=True, check_finite=False)
                y = solve_triangular(L, rhs, lower=True, trans="C", check_finite=False)
            except LinAlgError as exc:
                raise LinAlgError(f"fsai0 failed to factor the local block for row {i}") from exc
            data_list.extend(y.conj().tolist())
        indices_list.extend(P.tolist())
        indptr[i + 1] = len(indices_list)

    data = np.asarray(data_list, dtype=A.dtype)
    if not np.isfinite(data).all():
        raise LinAlgError("fsai0 obtained a non-finite factor")
    L = csr_matrix((data, np.asarray(indices_list, dtype=np.int64), indptr), shape=A.shape)
    return FSAI0Result(L, backend=backend)


def fsai0(A: csr_matrix, *, repair: bool = False, backend: Optional[str] = None) -> FSAI0Result:
    """
    Build the classic lower-triangular FSAI(0) factor for a Hermitian
    positive definite matrix A.

    For each row i, P contains i and the stored columns j < i of row i.
    If A[P, P] = C C^H, G[i, P] is the last row of C^{-1}. Thus
    diag(G A G^H) = 1. The result stores G as L and applies G^H G.
    Entries in the prescribed pattern are retained even when they cancel.

    A must be square and finite. By default, failed Hermitian or positive
    definiteness checks raise LinAlgError. When diagonal dominance cannot
    certify positive definiteness, the check uses the smallest eigenvalue
    after diagonal scaling (a sparse estimate for n > 64).

    With repair=True, use the Hermitian part of A if necessary and shift
    its diagonal to strict dominance if the positive definiteness check
    or a local solve fails. Each correction emits a RuntimeWarning.
    """
    if not isinstance(repair, (bool, np.bool_)):
        raise TypeError("repair must be a boolean")
    A = ensure_csr(A, finite=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix A must be square, got shape {A.shape}")
    A = A.astype(get_dtype(A), copy=False)
    eps = np.finfo(A.dtype).eps
    adjoint = A.conjugate().T
    delta = (A - adjoint).tocoo()
    # Bound roundoff at the scale of each pair of rows, so that a large
    # entry elsewhere cannot mask a non-Hermitian small block.
    scale = np.sqrt(_magnitudes(A.diagonal()))
    if np.any(_magnitudes(delta.data) > 64 * eps * scale[delta.row] * scale[delta.col]):
        if not repair:
            raise LinAlgError("fsai0 requires a Hermitian matrix")
        warnings.warn("fsai0 is using the Hermitian part of A", RuntimeWarning, stacklevel=2)
        A = (0.5 * A + 0.5 * adjoint).tocsr()
        A.sort_indices()

    diag = A.diagonal().real
    off = csr_matrix((_magnitudes(A.data), A.indices, A.indptr), shape=A.shape, copy=True)
    off.setdiag(0)
    off.eliminate_zeros()
    radii = np.asarray(off.sum(axis=1)).ravel()
    try:
        if not _is_positive_definite(A, diag, off, radii):
            kind = "Hermitian" if np.iscomplexobj(A) else "symmetric"
            raise LinAlgError(f"fsai0 needs a {kind} positive definite matrix")
        return _factor(A, backend)
    except LinAlgError:
        if not repair:
            raise

    # A small shift based solely on the least eigenvalue may round away.
    # Gershgorin's bound plus a scale-dependent margin makes the shifted
    # matrix and every principal submatrix strictly diagonally dominant.
    scale = _magnitudes(A.data).max(initial=0)
    margin = max(np.finfo(A.dtype).tiny, np.sqrt(eps) * (scale or 1.0))
    shift = (radii - diag).max(initial=0) + margin
    warnings.warn(
        f"fsai0 could not confirm a positive definite matrix, shifting the diagonal by {shift:g}",
        RuntimeWarning, stacklevel=2,
    )
    A = A.copy()
    A.setdiag(diag + shift)
    A.sort_indices()
    if not np.isfinite(A.data).all():
        raise LinAlgError("fsai0 diagonal shift overflowed")
    try:
        return _factor(A, backend)
    except LinAlgError as exc:
        raise LinAlgError(f"fsai0 failed after diagonal shift of {shift:g}: {exc}") from None
