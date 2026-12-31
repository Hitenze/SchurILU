"""Adaptive-factorized Nyström preconditioning using Schur complement neighborhoods."""
from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
from scipy.linalg import solve_triangular

from schurilu._params import check_int, check_real
from ._fsai import KernelFSAI, _block_shift, _blocks, _build_pattern, _cholesky
from ._neighbors import NeighborPattern, _options
from ._nystrom import Nystrom, _checked, _cutoff, _same, _sum, _symmetric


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
                 workers: int = 1, batch_size: Optional[int] = None, jitter=0.):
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
        block = K.block(ids, ids, include_noise=include_noise)

        def small_cholesky():
            D = block.astype(float)
            D.flat[::len(ids)+1] += shift
            try:
                return _cholesky(_symmetric(D))
            except np.linalg.LinAlgError as exc:
                raise np.linalg.LinAlgError(
                    "AFN landmark block is not positive definite, "
                    "consider noise or jitter") from exc
        self._L = _checked(rows, "landmark Cholesky", small_cholesky)
        E = self._cross(K)

        self._V = _checked(rows, "AFN coupling", lambda: self._tri(E.T).T.copy())
        self._assemble()

    def __repr__(self) -> str:
        return (f"AFN(n={self.shape[0]}, rank={self.rank}, "
                f"neighbors={self.pattern.neighbors}, dtype={self.dtype})")

    def _cross(self, K):
        local = slice(None) if self.layout is None else self.layout.rows
        block = K.block(local, self.landmarks, include_noise=False)

        def coupling():
            E = block.astype(float)
            E[self._local] = 0.
            return E
        return _checked(self.layout, "AFN coupling", coupling)

    def _tri(self, B, transpose=False):
        if not B.size:
            return B.copy()
        return solve_triangular(self._L, B, lower=True, trans="T" if transpose else "N")

    def _neighborhoods(self, ids, valid, active):
        blocks = _blocks(self.kernel, ids, self.jitter)
        V = _gather_blocks(self.layout, self._V, ids)

        def schur():
            # Next to a copy of a landmark the difference is a rounding error.
            size = np.where(valid, np.diagonal(blocks, axis1=1, axis2=2), 1.)
            return blocks - V @ V.swapaxes(1, 2), size
        return _checked(self.layout, "Schur complement neighborhoods", schur)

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
            def residual():
                y = self._tri(b)
                return y, c - V @ y
            y, r = _checked(self.layout, "AFN residual", residual)
            z = G.multiply(G.multiply(r), transpose=True)
            t = self._project(V, z)

            def finish():
                return z, self._tri(y - t, True)
        elif mode == "product":
            t = self._project(V, c)
            z = G.substitute(G.substitute(c, transpose=True))

            def finish():
                y = L.T @ b + t
                return V @ y + z, L @ y
        elif mode == "factor":
            z = G.substitute(c)

            def finish():
                return V @ b + z, L @ b
        else:
            z = G.multiply(c, transpose=True)
            t = self._project(V, z)

            def finish():
                return z, self._tri(b - t, True)

        def merged():
            out, w = finish()
            out[self._local] = w[self._index]
            return out
        return merged

    def solve(self, B):
        """Apply the block inverse, including both cross-coupling terms."""
        return self._action(B, "solve")

    def factor(self, B, *, inverse_transpose=False):
        """Apply the block lower factor F or its inverse transpose."""
        return self._action(B, "inverse" if inverse_transpose else "factor")

    def logdet(self) -> float:
        """Log determinant from the landmark and residual factors."""
        return 2.*float(np.log(self._L.diagonal()).sum()) + super().logdet()


def _low_rank(K, ids, seed, jitter):
    """Whether the landmarks alone describe K up to a tenth of its noise.

    Compares the mean Nyström residual of up to 512 random points with the noise.
    """
    if K.derivative_name is not None or not K.noise > 0:
        return False
    rows, n = getattr(K, "layout", None), K.shape[0]
    points = _checked(rows, "AFN rank estimate", lambda: np.random.default_rng([seed, 1]).choice(
        n, min(n, 512), replace=False)[:, None])    # not the stream of the landmarks
    W = K.block(ids, ids, include_noise=False)
    C = K.block(points[:, 0], ids, include_noise=False)
    diagonal = K.local_blocks(points, include_noise=False)

    def residual():
        D = W.astype(float)
        D.flat[::len(ids)+1] += jitter
        values, V = np.linalg.eigh(_symmetric(D))
        try:
            keep = values > _cutoff(K, D, values, None)[0]
        except ValueError:    # an indefinite W has no Nyström approximation
            return np.inf
        U = C @ (V[:, keep] / np.sqrt(values[keep]))
        return float(np.mean(diagonal[:, 0, 0] - np.sum(U*U, axis=1)))
    mean = _checked(rows, "AFN rank estimate", residual)
    return bool((mean if rows is None else rows.max(mean)) < .1*K.noise)


def afn(K: Any, rank: Optional[int] = None, *, landmarks=None, seed: int = 0,
        neighbors: Optional[int] = None, pattern=None, metric=None, workers: int = 1,
        batch_size: Optional[int] = None, jitter=0.) -> Union[AFN, Nystrom]:
    """Build `AFN`, or `Nystrom` when the same landmarks already suffice.

    Without a sparse factor to correct, Nyström takes fewer steps and less
    memory. `AFN` itself always builds the sparse factor.
    """
    rows = getattr(K, "layout", None)
    ids = _checked(rows, "AFN landmarks", _choose, K, rank, landmarks, seed, pattern)
    _same(rows, ids, "AFN landmarks")
    if pattern is not None:
        _build_pattern(K, neighbors, pattern, metric, workers, ids)

    def options():
        k, m = 16 if neighbors is None else neighbors, "scaled" if metric is None else metric
        return (_options(K, k, ids, m, workers)[0], m, workers,
                None if batch_size is None else check_int(batch_size, "batch_size", 1),
                check_real(jitter, "jitter"))
    checked = _checked(rows, "AFN options", options)
    _same(rows, checked, "AFN options")
    # With all neighbors AFN equals K.
    k = checked[0] if pattern is None else pattern.neighbors
    if k < K.shape[0] - len(ids) - 1 and _low_rank(K, ids, seed, checked[-1]):
        return Nystrom(K, landmarks=ids, jitter=checked[-1])
    return AFN(K, landmarks=ids, neighbors=neighbors, pattern=pattern, metric=metric,
               workers=workers, batch_size=batch_size, jitter=jitter)
