"""Adaptive-factorized Nyström preconditioning using Schur complement neighborhoods."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.linalg import solve_triangular

from schurilu._params import check_int
from ._fsai import KernelFSAI, _block_shift, _blocks, _build_pattern
from ._neighbors import NeighborPattern
from ._nystrom import _checked, _same, _sum, _symmetric


def _choose(K, rank, landmarks, seed, pattern):
    if not getattr(K, "is_self", False) or not getattr(K, "is_symmetric", False):
        raise ValueError("AFN requires a symmetric self-covariance")
    n = K.shape[0]
    if rank is not None:
        rank = check_int(rank, "rank", 1)
        if rank > n:
            raise ValueError("rank cannot exceed the number of samples")
    seed = check_int(seed, "seed")
    if pattern is not None:
        if not isinstance(pattern, NeighborPattern):
            raise TypeError("expected a NeighborPattern")
        if landmarks is None:
            landmarks = pattern.landmarks
    if landmarks is None:
        if rank is None:
            raise ValueError("supply rank, landmarks or a pattern with landmarks")
        return np.random.default_rng(seed).choice(n, rank, replace=False).astype(np.intp)
    ids = np.asarray(landmarks)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
            or np.any(ids < 0) or np.any(ids >= n) or len(np.unique(ids)) != len(ids)):
        raise ValueError("landmarks must be nonempty distinct global indices")
    if rank is not None and rank != len(ids):
        raise ValueError("rank and landmarks disagree")
    return ids.astype(np.intp, copy=True)


def _gather_blocks(layout, data, ids):
    if layout is None:
        return data[ids]
    from ._distributed import _fetch
    keys, where = layout.checked("Schur block keys", lambda: np.unique(ids.ravel(),
                                                                      return_inverse=True))
    shared = _fetch(layout, data, keys)
    return layout.checked("Schur block values", lambda: shared[where.reshape(ids.shape)])


class AFN(KernelFSAI):
    """A landmark Cholesky factor and a sparse inverse factor on the residual.

    All actions preserve original row order. The landmark block, its solves
    and the small projected blocks are replicated across ranks. Cross terms
    and the sparse factor have local rows only.
    """

    def __init__(self, K: Any, rank: Optional[int] = None, *, landmarks=None, seed: int = 0,
                 neighbors: Optional[int] = None, pattern=None, metric=None,
                 workers: int = 1, batch_size: int = 64, jitter=0.):
        rows = getattr(K, "layout", None)
        ids = _checked(rows, "AFN landmarks", _choose, K, rank, landmarks, seed, pattern)
        _same(rows, ids, "AFN landmarks")
        pat = _build_pattern(K, neighbors, pattern, metric, workers, ids)
        self._setup(K, pat, batch_size, jitter)
        self.landmarks = pat.landmarks
        self.rank = self.effective_rank = len(ids)
        start = pat.start
        self._index = np.flatnonzero((ids >= start) & (ids < start + len(K.X)))
        self._local = ids[self._index] - start
        include_noise, shift = _block_shift(K, self.jitter)
        D = K.block(ids, ids, include_noise=include_noise).astype(float)
        D.flat[::len(ids)+1] += shift

        def small_cholesky():
            try:
                return np.linalg.cholesky(_symmetric(D))
            except np.linalg.LinAlgError as exc:
                raise np.linalg.LinAlgError(
                    "AFN landmark block is not positive definite, "
                    "consider noise or jitter") from exc
        self._L = _checked(rows, "landmark Cholesky", small_cholesky)
        E = self._cross(K)

        def whiten():
            return self._tri(E.T).T.copy()
        self._V = _checked(rows, "AFN coupling", whiten)
        self._assemble()

    def _cross(self, K):
        local = slice(None) if self.layout is None else self.layout.rows
        E = K.block(local, self.landmarks, include_noise=False).astype(float)
        E[self._local] = 0.
        return E

    def _tri(self, B, transpose=False):
        if not B.size:
            return B.copy()
        return solve_triangular(self._L, B, lower=True, trans="T" if transpose else "N")

    def _neighborhoods(self, ids, valid, active):
        blocks = _blocks(self.kernel, ids, self.jitter)
        V = _gather_blocks(self.layout, self._V, ids)
        return _checked(self.layout, "Schur complement neighborhoods",
                        lambda: blocks - V @ V.swapaxes(1, 2))

    @property
    def factor_bytes(self):
        return super().factor_bytes + sum(
            x.nbytes for x in (self._V, self._L, self._local, self._index))

    def _split(self, B):
        def separate():
            first = np.zeros((self.rank, B.shape[1]), dtype=B.dtype)
            first[self._index] = B[self._local]
            other = B.copy()
            other[self._local] = 0.
            return first, other
        first, other = _checked(self.layout, "AFN permutation", separate)
        return _sum(self.layout, first), other

    def _project(self, V, B):
        return _sum(self.layout, _checked(self.layout, "AFN projection", lambda: V.T @ B))

    def _run(self, X, mode):
        b, c = self._split(X)
        V, L, G = self._V, self._L, self._G
        if mode == "solve":
            y = self._tri(b)
            z = G.multiply(G.multiply(c - V @ y), transpose=True)
            w = self._tri(y - self._project(V, z), True)
        elif mode == "product":
            y = L.T @ b + self._project(V, c)
            w = L @ y
            z = V @ y + G.substitute(G.substitute(c, transpose=True))
        elif mode == "factor":
            w = L @ b
            z = V @ b + G.substitute(c)
        else:
            z = G.multiply(c, transpose=True)
            w = self._tri(b - self._project(V, z), True)
        z[self._local] = w[self._index]
        return z

    def solve(self, B):
        """Apply the block inverse, including both cross-coupling terms."""
        return self._action(B, "solve")

    def factor(self, B, *, inverse_transpose=False):
        """Apply the block lower factor F or its inverse transpose."""
        return self._action(B, "inverse" if inverse_transpose else "factor")

    def logdet(self) -> float:
        """Log determinant from the landmark and residual factors."""
        return 2.*float(np.log(self._L.diagonal()).sum()) + super().logdet()


def afn(K: Any, rank: Optional[int] = None, *, landmarks=None, seed: int = 0,
        neighbors: Optional[int] = None, pattern=None, metric=None,
        workers: int = 1, batch_size: int = 64, jitter=0.) -> AFN:
    """Build an AFN preconditioner in original sample order. See `AFN`."""
    return AFN(K, rank, landmarks=landmarks, seed=seed, neighbors=neighbors,
               pattern=pattern, metric=metric, workers=workers, batch_size=batch_size,
               jitter=jitter)
