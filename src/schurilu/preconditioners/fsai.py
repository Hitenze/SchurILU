from __future__ import annotations

import warnings
import zlib
from typing import Any, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.linalg import LinAlgError, cholesky, cholesky_banded, eigvalsh, solve_triangular
from scipy.sparse import csr_matrix, spmatrix
from scipy.sparse.csgraph import (breadth_first_order, connected_components, dijkstra,
                                  reverse_cuthill_mckee)
from scipy.sparse.linalg import LinearOperator, splu

from schurilu import backend as _backend
from schurilu._operators import apply_native, csr, native_solve, solve_columns, vectors
from schurilu.preconditioners._base import _factor_csr, _magnitudes, _on_gpu
from schurilu.reordering.ordering import nested_dissection
from schurilu.utils._helpers import ensure_csr, get_dtype


@native_solve
class FSAI0Result:
    def __init__(self, L: csr_matrix, *, backend: Optional[str] = None) -> None:
        self.L = L.tocsr()
        self.n = L.shape[0]
        self.dtype = L.dtype
        self.backend = _backend._resolve(backend, self.dtype)

    def _native(self, dtype):
        return ("fsai", csr(self.L, dtype))

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        x = vectors(b, self.n)
        dtype = np.result_type(self.dtype, x.dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return apply_native(self._native(dtype), np.ascontiguousarray(x, dtype=dtype))
        if x.ndim == 2:
            return solve_columns(self.solve, x, dtype)
        y = self.L @ x
        z = self.L.conjugate(copy=False).T @ y
        return np.asarray(z)

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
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


# Largest envelope or factor (entries) for which the matrix may be factored to settle the check.
_MAX_ENVELOPE = 10**8


def _curvature_test(B, maxiter, G=None):
    """Run CG on B from a random residual: True, False, or None if undecided.

    While all curvatures are positive, the residual component along an eigenvector with
    eigenvalue <= 0 never shrinks. A residual far below its random start rules them out.
    The seed depends on B: a matrix built around one known start would pass otherwise.
    A nonsingular G replaces B by G B G^H, which has eigenvalues of the same signs.
    """
    n = B.shape[0]
    rng = np.random.default_rng(zlib.crc32(B.indices, zlib.crc32(B.data)))
    r = rng.standard_normal(n)
    if np.iscomplexobj(B):
        r = r + 1j * rng.standard_normal(n)
    GH = None if G is None else G.conjugate().T.tocsr()
    p = r.copy()
    rho = np.vdot(r, r).real
    for _ in range(maxiter):
        q = B @ p if G is None else G @ (B @ (GH @ p))
        curvature = np.vdot(p, q).real
        if not curvature > 0:
            return False
        r -= (rho / curvature) * q
        previous, rho = rho, np.vdot(r, r).real
        if rho <= 1e-12:
            return True
        p *= rho / previous
        p += r
    return None


def _envelope(rows, cols, n):
    pattern = csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    position = np.empty(n, dtype=np.int64)
    order = np.arange(n, dtype=np.int64)
    position[reverse_cuthill_mckee(pattern, symmetric_mode=True)] = order
    first = order.copy()
    np.minimum.at(first, position[rows], position[cols])
    return int((order - first + 1).sum())


def _fits_after_elimination(B, limit):
    """Whether the Cholesky factor of B has at most `limit` entries."""
    n = B.shape[0]
    children: list[list[np.ndarray]] = [[] for _ in range(n)]
    total = 0
    for j in range(n):
        cols = B.indices[B.indptr[j]:B.indptr[j + 1]]
        column = np.unique(np.concatenate([cols[cols > j], *children[j]]))
        children[j] = []
        total += column.size + 1
        if total > limit:
            return False
        if column.size:
            children[column[0]].append(column[1:])
    return True


def _has_positive_pivots(B, permc_spec="MMD_AT_PLUS_A"):
    try:
        lu = splu(B.tocsc(), permc_spec=permc_spec, diag_pivot_thresh=0.0,
                  options={"SymmetricMode": True})
    except RuntimeError:  # exactly singular
        return False
    return np.array_equal(lu.perm_r, lu.perm_c) and bool(np.all(lu.U.diagonal().real > 0))


def _dominance(diag, off):
    """How far each diagonal entry exceeds the row sum of `off`, nearly without rounding.

    The entries are split so that their high parts add up exactly.
    """
    n = len(diag)
    dtype = np.result_type(diag.dtype, np.float64)
    count = np.diff(off.indptr)
    rows = np.repeat(np.arange(n), count)
    data = off.data.astype(dtype, copy=False)
    largest = off.max(axis=1).toarray().ravel().astype(dtype, copy=False)
    exponent = np.frexp(largest)[1] + np.frexp(count + 2.)[1]
    with np.errstate(over="ignore", invalid="ignore"):
        unit = np.ldexp(np.ones(n, dtype=dtype), exponent)[rows]
        high = (data + unit) - unit
        gap = diag.astype(dtype)
        for part in (high, data - high):
            gap -= csr_matrix((part, off.indices, off.indptr), shape=off.shape) @ np.ones(n, dtype=dtype)
    return gap


def _every_component(off, strict):
    """Whether each connected component has a strict row."""
    if strict.all():
        return True
    count, labels = connected_components(off, directed=False)
    return np.unique(labels[strict]).size == count


def _is_dominant(diag, off, radii, asymmetry=0., exact=True):
    """Whether diagonal dominance alone shows that the matrix is positive definite.

    The diagonal is often a rounded row sum, also that of a singular matrix. So a row counts as
    strictly dominant only beyond that rounding, and may fall short of dominance within it if
    the strict rows make up for that. `radii` are the row sums of `off` in double precision, and
    `asymmetry` those of |A - A^H|. `exact` is False if the entries of `off` are rounded.
    """
    eps = np.finfo(np.float64).eps
    count = np.diff(off.indptr)
    rounding = np.maximum(count - 1, 0) * np.finfo(diag.dtype).eps * diag
    error = (count + 3) * eps * radii + .5 * asymmetry
    gap = diag - radii
    if np.all(gap > rounding + error):
        return True
    if np.any(gap < -rounding - error):
        return False
    ncomp, labels = connected_components(off, directed=False)
    # On a path of entries w from a row with excess e, |x_i|^2 <= (1 / e + sum 1 / w) x^H A x if no
    # row falls short. The rows that do must not use up x^H A x, and half is left for rounding.
    # A path has fewer than n entries, and bounds of the gaps settle most matrices.
    for bounds in (True, False):
        if bounds:
            gap -= error
        else:
            gap = _dominance(diag, off) - (0. if exact else 2 * eps * diag) - .5 * asymmetry
        excess = gap - rounding
        largest = np.zeros(ncomp)
        np.maximum.at(largest, labels, excess)
        if largest.min() > 0:
            missing = -np.minimum(gap, 0).sum()
            with np.errstate(over="ignore", invalid="ignore"):
                if not missing or missing * (1 / largest.min() + len(diag) / off.data.min()) < .5:
                    return True
    return bool(largest.min() > 0) and _is_tree_definite(gap, excess, off)


def _is_tree_definite(gap, excess, off):
    """Whether x^H A x > 0 follows from the edges of a spanning tree alone.

    x^H A x is at least the sum of gap_i |x_i|^2 and w |x_i - x_j|^2 over the edges. The tree has
    the shortest paths of lengths 1 / w from an extra node, where x = 0, joined to the strict rows
    by their excess. Leaves are eliminated first: a row with the gap g on the edge w to its parent
    needs g + w > 0 and adds g w / (g + w) to the gap of the parent.
    """
    n = len(gap)
    strict = np.flatnonzero(excess > 0)
    with np.errstate(over="ignore"):
        lengths = np.concatenate([1 / off.data, 1 / excess[strict]])
    ptr = np.concatenate([off.indptr, [len(lengths)]])
    graph = csr_matrix((lengths, np.concatenate([off.indices, strict]), ptr), shape=(n + 1, n + 1))
    distance, parent = (v[:n] for v in dijkstra(graph, indices=n, return_predecessors=True))
    if parent.min() < 0:    # a length overflowed
        return False
    if -np.minimum(gap, 0) @ distance < .5:    # the bound of _is_dominant
        return True
    rows = np.arange(n)
    up = np.minimum(parent, n - 1)
    weight = np.minimum(np.asarray(off[rows, up]), np.asarray(off[up, rows])).ravel()
    weight = np.where(parent == n, excess, weight).tolist()
    tree = csr_matrix((np.ones(n), (parent, rows)), shape=(n + 1, n + 1))
    order = breadth_first_order(tree, n, return_predecessors=False)[:0:-1]
    # A strict row has its gap in the edge to the extra node.
    rest = np.append(np.where(excess > 0, 0, gap), 0).tolist()
    up = parent.tolist()
    for i in order.tolist():
        g, w = rest[i], weight[i]
        if g <= -.5 * w:    # half of w is left for rounding
            return False
        rest[up[i]] += g * (w / (g + w))    # g * w can leave the range
    return True


def _off_diagonal(A):
    """The magnitudes of the off-diagonal entries."""
    off = csr_matrix((_magnitudes(A.data), A.indices, A.indptr), shape=A.shape, copy=True)
    off.setdiag(0)
    off.eliminate_zeros()
    return off


def _is_positive_definite(A, diag, off, radii, curvature_test=None, asymmetry=0.):
    curvature_test = curvature_test or _curvature_test
    if np.any(diag <= 0):
        return False
    if not off.nnz:
        return True
    n = A.shape[0]
    single = diag.dtype == np.float32
    if single and n > 256 and np.all(diag >= radii):
        # Dominant up to the rounding of the sums. To tell more can take minutes for a wide band,
        # so a singular matrix can pass.
        wide = np.max(np.arange(n) - A.indices[A.indptr[:-1]]) > 16
        if wide and _every_component(off, diag > radii):
            return True
    if single:
        off = (_off_diagonal(A.astype(np.complex128)) if np.iscomplexobj(A) else
               csr_matrix((off.data.astype(np.float64), off.indices, off.indptr), shape=off.shape))
        radii = off @ np.ones(n)
    exact = not np.iscomplexobj(A) or not np.any((A.data.real != 0) & (A.data.imag != 0))
    if _is_dominant(diag, off, radii, asymmetry, exact):
        return True
    scale = 1.0 / np.sqrt(diag.astype(np.float64))
    with np.errstate(over="ignore", invalid="ignore"):
        B = A.multiply(scale[:, None]).multiply(scale).tocsr()
    if not np.isfinite(B.data).all():
        return False
    cutoff = 64 * np.finfo(np.float64).eps
    if n <= 64:
        return eigvalsh(B.toarray(), check_finite=False)[0] > cutoff
    B.setdiag(B.diagonal() - cutoff)
    rows, cols = B.nonzero()
    width = int(np.max(rows - cols, initial=0))
    if width <= 16:
        band = np.zeros((width + 1, n), dtype=B.dtype)
        for k in range(width + 1):
            band[k, :n-k] = B.diagonal(-k)
        try:
            cholesky_banded(band, lower=True, overwrite_ab=True, check_finite=False)
        except LinAlgError:
            return False
        return True
    if n <= 256:
        try:
            cholesky(B.toarray(), lower=True, overwrite_a=True, check_finite=False)
        except LinAlgError:
            return False
        return True
    small = _envelope(rows, cols, n) <= _MAX_ENVELOPE
    definite = curvature_test(B, 500 if small else 20000)
    if definite is None and small:
        definite = _has_positive_pivots(B)
    if definite is None:
        p = nested_dissection(B)
        P = B[p][:, p]
        if _fits_after_elimination(P, _MAX_ENVELOPE):
            definite = _has_positive_pivots(P, "NATURAL")
        else:
            definite = curvature_test(B, 20000, _factor(B).L)
    if definite is None:
        raise LinAlgError("fsai0 could not verify positive definiteness")
    return definite


def _factor(A, backend=None):
    backend = _backend._resolve(backend, A.dtype)
    n = A.shape[0]
    if backend == "cpp":
        try:
            kernels = _backend._runtime() or _backend._core
            p, j, a = kernels.fsai0(*csr(A, A.dtype), n)
        except ValueError as exc:
            raise LinAlgError(str(exc)) from exc
        return FSAI0Result(_factor_csr(p, j, a, n, a.dtype), backend=backend)

    indptr = np.empty(n + 1, dtype=np.int64)
    indices_list: list[int] = []
    data_list = []
    indptr[0] = 0
    for i in range(n):
        start, end = A.indptr[i], A.indptr[i + 1]
        cols = A.indices[start:end]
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


def fsai0(A: Union[spmatrix, npt.ArrayLike], *, repair: bool = False,
          backend: Optional[str] = None, check_finite: bool = True) -> FSAI0Result:
    """Build an FSAI(0) inverse for a Hermitian positive definite matrix.

    For a matrix on a GPU, made by sip.SpMV(A, device="cuda"), setup and solve run there.
    """
    if not isinstance(repair, (bool, np.bool_)):
        raise TypeError("repair must be a boolean")
    if _on_gpu(A, backend):
        from schurilu.gpu._fsai import fsai0 as build

        return build(A, repair, check_finite)  # type: ignore[return-value]
    A = ensure_csr(A, finite=check_finite)
    return _checked_factor(A, repair, lambda A: _factor(A, backend))


def _checked_factor(A, repair, factor, curvature_test=None, stacklevel=3):
    """Check that A is Hermitian positive definite, or make it so if repair is set, and factor it."""
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix A must be square, got shape {A.shape}")
    A = A.astype(get_dtype(A), copy=False)
    eps = np.finfo(A.dtype).eps
    adjoint = A.conjugate().T
    delta = (A - adjoint).tocoo()
    size = _magnitudes(delta.data)
    asymmetry = np.bincount(delta.row, size, A.shape[0]) if size.any() else 0.
    diag = A.diagonal()
    scale = np.sqrt(_magnitudes(diag))
    if np.any(size > 64 * eps * scale[delta.row] * scale[delta.col]):
        if not repair:
            raise LinAlgError("fsai0 requires a Hermitian matrix")
        warnings.warn("fsai0 is using the Hermitian part of A", RuntimeWarning,
                      stacklevel=stacklevel)
        A = (0.5 * A + 0.5 * adjoint).tocsr()
        A.sort_indices()
        diag = A.diagonal()
        asymmetry = 0.

    diag = diag.real
    off = _off_diagonal(A)
    if off.dtype == np.float64:
        radii = off @ np.ones(len(diag))    # faster than sum
    else:    # rounded as a diagonal made with sum
        radii = np.asarray(off.sum(axis=1)).ravel()
    try:
        if not _is_positive_definite(A, diag, off, radii, curvature_test, asymmetry):
            kind = "Hermitian" if np.iscomplexobj(A) else "symmetric"
            raise LinAlgError(f"fsai0 needs a {kind} positive definite matrix")
        return factor(A)
    except LinAlgError:
        if not repair:
            raise

    scale = _magnitudes(A.data).max(initial=0)
    margin = max(np.finfo(A.dtype).tiny, np.sqrt(eps) * (scale or 1.0))
    shift = (radii - diag).max(initial=0) + margin
    warnings.warn(
        f"fsai0: positive definiteness unverified, shifting the diagonal by {shift:g}",
        RuntimeWarning, stacklevel=stacklevel,
    )
    A = A.copy()
    A.setdiag(diag + shift)
    A.sort_indices()
    if not np.isfinite(A.data).all():
        raise LinAlgError("fsai0 diagonal shift overflowed")
    try:
        return factor(A)
    except LinAlgError as exc:
        raise LinAlgError(f"fsai0 failed after diagonal shift of {shift:g}: {exc}") from None
