"""Geometry-based factored sparse approximate inverses for kernel operators."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from schurilu._params import check_int, check_real
from ._neighbors import NeighborPattern
from ._nystrom import _checked, _Preconditioner, _rhs, _same, _sum, _symmetric
from ._triangular import _Lower


def _build_pattern(K, neighbors, pattern, metric, workers, landmarks=None):
    rows = getattr(K, "layout", None)

    def options():
        if (not getattr(K, "is_self", False) or not getattr(K, "is_symmetric", False)
                or K.derivative_name is not None or not callable(getattr(K, "local_blocks", None))):
            raise ValueError("a symmetric kernel supporting local_blocks is required")
        if pattern is not None:
            if not isinstance(pattern, NeighborPattern):
                raise TypeError("expected a NeighborPattern")
            if neighbors is not None or metric is not None or workers != 1:
                raise ValueError("a stored pattern replaces neighbors, metric and workers")
            if rows is not pattern.layout and (rows is None or not rows.compatible(pattern.layout)):
                raise ValueError("kernel layout does not match the pattern")
            if not np.array_equal(pattern.landmarks, [] if landmarks is None else landmarks):
                raise ValueError("pattern landmarks do not match")
            return pattern.neighbors, pattern.metric, pattern.workers
        return None
    message = _checked(rows, "pattern options", options)
    _same(rows, message, "pattern options")
    if pattern is not None:
        pattern.check(K)
        return pattern
    return NeighborPattern(K, 16 if neighbors is None else neighbors, landmarks=landmarks,
                           metric="scaled" if metric is None else metric, workers=workers)


def _batches(pattern, batch_size, rank=0):
    rows = pattern.layout
    last = len(pattern.X) if rows is None else max(rows.counts)
    if batch_size is None:
        # About 32 MB for the dense blocks of a batch.
        width = pattern.indices.shape[1]
        batch_size = min(512, max(1, 2**22 // (width * max(width, rank))))

    def neighborhoods(start):
        end = min(len(pattern.X), start+batch_size)
        active = np.flatnonzero(pattern.counts[start:end]) + start
        indices = pattern.indices[active]
        valid = indices >= 0
        return active, np.where(valid, indices, indices[:, -1:]), valid

    for start in range(0, last, batch_size):
        yield _checked(rows, "neighborhood indices", neighborhoods, start)


def _block_shift(K, jitter):
    # Adding noise in FP32 can erase it entirely at coincident samples.
    # Keep the existing cached and derivative paths when no promotion is needed.
    if K.dtype == np.float32 and K.derivative_name is None:
        return False, K.noise + jitter
    return True, jitter


def _blocks(K, ids, jitter):
    include_noise, shift = _block_shift(K, jitter)
    values = K.local_blocks(ids, include_noise=include_noise)

    def shifted():
        blocks = values.astype(np.float64, copy=True)
        m = blocks.shape[-1]
        blocks[:, np.arange(m), np.arange(m)] += shift
        return blocks
    return _checked(getattr(K, "layout", None), "neighborhood covariance", shifted)


def _complete(blocks, mask, *, derivative=False):
    # Unused padding is an independent identity block. The center is last.
    blocks[~(mask[:, :, None] & mask[:, None, :])] = 0.
    if not derivative:
        i, j = np.nonzero(~mask)
        blocks[i, j, j] = 1.
    if not np.isfinite(blocks).all():
        raise FloatingPointError("nonfinite neighborhood covariance")
    return _symmetric(blocks)


def _cholesky(blocks, size=None):
    """Lower factors. A pivot of the size of its rounding errors counts as zero.

    `size` is the diagonal from which the blocks were computed, if they are
    differences and their own diagonal can be a rounding error."""
    L = np.linalg.cholesky(blocks)
    pivots = np.diagonal(L, axis1=-2, axis2=-1)**2
    if size is None:
        size = np.diagonal(blocks, axis1=-2, axis2=-1)
    if (pivots <= L.shape[-1] * np.finfo(float).eps * size).any():
        raise np.linalg.LinAlgError("matrix is singular up to rounding errors")
    return L


def _normalize(blocks, size=None):
    # g = L^-T e_last. Use a final singleton axis for NumPy 1.x and 2.x.
    rhs = np.zeros(blocks.shape[:2] + (1,))
    rhs[:, -1] = 1.
    try:
        L = _cholesky(blocks, size)
        G = np.linalg.solve(L.swapaxes(1, 2), rhs)[:, :, 0]
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "neighborhood is not positive definite, consider noise or jitter") from exc
    if not np.isfinite(G).all() or (G[:, -1] <= 0).any():
        raise np.linalg.LinAlgError("unusable inverse factor diagonal")
    return G


class KernelFSAI(_Preconditioner):
    """A triangular inverse factor G defining P^-1 = G.T G on all ranks."""

    def __init__(self, K: Any, neighbors: Optional[int] = None, *, pattern=None,
                 metric=None, workers=1, batch_size=None, jitter=0.):
        pat = _build_pattern(K, neighbors, pattern, metric, workers)
        self._setup(K, pat, batch_size, jitter)
        self._assemble()

    def _setup(self, K, pattern, batch_size, jitter):
        self.kernel = K
        self.layout = getattr(K, "layout", None)
        self.shape, self.dtype = K.shape, np.dtype(K.dtype)
        self.pattern = pattern
        self.batch_size, self.jitter = _checked(
            self.layout, "FSAI options", lambda: (
                None if batch_size is None else check_int(batch_size, "batch_size", 1),
                check_real(jitter, "jitter")))
        _same(self.layout, (self.batch_size, self.jitter), "FSAI options")

    def __repr__(self) -> str:
        return (f"KernelFSAI(n={self.shape[0]}, neighbors={self.pattern.neighbors}, "
                f"dtype={self.dtype})")

    def _neighborhoods(self, ids, valid, active):
        """Blocks to factor, and the size of their entries before any subtraction."""
        return _blocks(self.kernel, ids, self.jitter), None

    def _assemble(self):
        rows = self.layout
        values = _checked(rows, "FSAI allocation", np.zeros, self.pattern.indices.shape)
        for active, ids, valid in _batches(self.pattern, self.batch_size,
                                          getattr(self, "rank", 0)):
            blocks, size = self._neighborhoods(ids, valid, active)

            def compute():
                if len(active):
                    values[active] = _normalize(_complete(blocks, valid), size)
            _checked(rows, "FSAI rows", compute)
        self._G = _Lower(self.pattern, values)

    @property
    def G_local(self):
        """An independent CSR copy, local rows and global columns."""
        return self._G.local_csr()

    @property
    def factor_bytes(self):
        """Local numerical and sparse storage, excluding geometry and the kernel."""
        return self._G.factor_bytes

    @property
    def remote_columns(self):
        """Number of distinct off-rank dependencies for the local factor."""
        return self._G.previous

    def _run(self, X, mode):
        """All communication of an action. The function it returns does the local rest."""
        G = self._G
        if mode == "solve":
            z = G.multiply(G.multiply(X), transpose=True)
        elif mode == "product":
            z = G.substitute(G.substitute(X, transpose=True))
        elif mode == "factor":
            z = G.substitute(X)
        else:
            z = G.multiply(X, transpose=True)
        return lambda: z

    def _action(self, B, mode):
        b, dtype, X = _rhs(self.layout, self._G.nloc, B, self.dtype, mode)
        finish = self._run(X, mode)

        def cast():
            values = np.asarray(finish(), dtype=dtype)
            if not np.isfinite(values).all():
                raise FloatingPointError("inverse factor action overflowed")
            return values if b.ndim == 2 else values[:, 0]
        return _checked(self.layout, "inverse factor result", cast)

    def solve(self, B):
        """Apply the sparse approximate inverse G.T G."""
        return self._action(B, "solve")

    def __matmul__(self, B):
        return self._action(B, "product")

    def factor(self, B, *, inverse_transpose=False):
        """Apply F = G^-1 or F^-T = G.T."""
        return self._action(B, "inverse" if inverse_transpose else "factor")

    def logdet(self) -> float:
        """Compute log det P from the positive diagonal of the inverse factor."""
        total = _checked(self.layout, "log determinant",
                         lambda: np.log(self._G.diagonal).sum())
        return -2.*float(_sum(self.layout, total))

    def derivative(self, name: str, *, axis=None):
        """Differentiate P with geometry, landmark order and jitter fixed."""
        from ._fsai_grad import SparseFactorDerivative
        return SparseFactorDerivative(self, name, axis)


def fsai(K: Any, neighbors: Optional[int] = None, *, pattern=None,
         metric=None, workers: int = 1, batch_size: Optional[int] = None,
         jitter=0.) -> KernelFSAI:
    """Build a geometric FSAI, optionally reusing an existing neighbor pattern."""
    return KernelFSAI(K, neighbors, pattern=pattern, metric=metric, workers=workers,
                      batch_size=batch_size, jitter=jitter)
