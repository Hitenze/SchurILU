"""Local and row-distributed views of a nested representation."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from schurilu._params import check_int
from schurilu.distributed import RowOperator
from .._matrix import KernelOperator, _indices, _ParameterSnapshot
from ._exchange import IndexExchange
from ._products import Representation
from ._ulv import ULV


class _Methods(_ParameterSnapshot):
    def _initialize(self, source, storage, options):
        self.source = source
        self._options = options.copy()
        self.storage = storage
        self.engine = source.engine
        self.X = self.Y = source.X
        self.is_self = True
        self.is_symmetric = source.is_symmetric
        self.kind, self.nu = source.kind, source.nu
        self.length_scale = source.length_scale
        self.amplitude, self.noise = source.amplitude, source.noise
        self.derivative_name, self.derivative_axis = source.derivative_name, source.derivative_axis
        self.derivative_names = source.derivative_names
        self._rep = Representation(source, storage, **options)

    @property
    def capabilities(self):
        options = {"block", "matvec", "matmat", "rmatvec", "rmatmat", "diag", "storage_stats"}
        if self.is_symmetric:
            options.add("symmetric")
            if self.storage == "hss":
                options.update(("factorize", "solve"))
        if self._rep.team.rows is not None:
            options.add("distributed")
        if self.derivative_names:
            options.add("derivative")
        return frozenset(options)

    def storage_stats(self):
        """Owned numerical arrays and global totals. Payload counts exclude MPI headers."""
        factor = getattr(self, "_ulv", None)
        cached = factor.storage_stats() if factor is not None else {}
        return dict(self._rep.stats, last_sent_bytes=self._rep.sent,
                    local_cached_factor_bytes=cached.get("local_bytes", 0),
                    total_cached_factor_bytes=cached.get("total_bytes", 0),
                    last_received_bytes=self._rep.received)

    def _apply_nested(self, x, reverse, *, shift=None):
        team = self._rep.team
        if shift is None:
            shift = self._rep.shift

        def prepare():
            a = np.asarray(x)
            if (a.ndim not in (1, 2) or len(a) != len(self.X)
                    or a.dtype.kind not in "fiuc" or not np.isfinite(a).all()):
                raise ValueError("expected a finite vector or block of local rows")
            dtype = np.result_type(self.source.dtype, a.dtype)
            B = a if a.ndim == 2 else a[:, None]
            return B.astype(np.result_type(dtype, np.float64), copy=False), a.ndim == 1, dtype
        B, vector, dtype = team.checked("hierarchical product input", prepare)
        result = self._rep.product(B, reverse)

        def finish():
            # Keep signal blocks intact even if a large shift would round
            # away their diagonal in the source precision.
            if shift:
                result[:] += shift * B
            data = result.astype(dtype, copy=False)
            if not np.isfinite(data).all():
                raise FloatingPointError("hierarchical product overflowed")
            return data[:, 0] if vector else data
        return team.checked("hierarchical product output", finish)

    def _forward(self, x):
        return self._apply_nested(x, False)

    def _reverse(self, x):
        return self._apply_nested(x, True)

    def with_params(self, **changes):
        """Rebuild geometry, interpolation and interactions for updated parameters."""
        opts = self._options.copy()
        self._rep.team.same("eta" in changes, "hierarchy eta option")
        if self.storage == "hss" and "eta" in changes:
            raise ValueError("eta applies only to H² separation")
        keys = ("compression_tol", "leaf_size", "eta", "max_rank", "sample_size", "max_bytes")
        for key in keys:
            if key in changes:
                opts[key] = changes.pop(key)
        return _compress(self.source.with_params(**changes), self.storage, opts)

    def derivative(self, name, *, axis=None):
        """Compress the corresponding derivative kernel with its own nested bases."""
        D = self.source.derivative(name, axis=axis)
        return _compress(D, self.storage, self._options)

    def diag(self):
        """The diagonal is retained in the dense leaf blocks."""
        return self.source.diag()

    def block(self, rows, cols, *, include_noise=True):
        """Extract entries of the represented matrix in bounded selector batches."""
        N = self._rep
        team, n = N.team, N.tree.n
        i, j, include_noise = team.checked("hierarchy block indices", lambda: (
            _indices(rows, n), _indices(cols, n), bool(include_noise)))
        team.same(include_noise, "block noise")
        result = team.checked("hierarchy block allocation", np.empty, (len(i), len(j)),
                              self.source.dtype)
        offsets = (0, n) if team.rows is None else team.rows.offsets
        fetch = IndexExchange(team, offsets, i)
        width = int(team.maximum(len(j)))
        for begin in range(0, width, 32):
            subset = j[begin:begin+32]
            union = np.unique(np.concatenate(team.all(subset)))
            for start in range(0, len(union), 32):
                chosen = union[start:start+32]
                args = chosen - offsets[team.rank]
                local = np.flatnonzero((args >= 0) & (args < len(self.X)))
                B = np.zeros((len(self.X), len(chosen)), dtype=self.source.dtype)
                B[args[local], local] = 1.
                Y = self._apply_nested(B, False, shift=N.shift if include_noise else 0.)
                pulled = fetch.pull(Y)
                where = np.flatnonzero(np.isin(subset, chosen))
                result[:, begin+where] = pulled[:, np.searchsorted(chosen, subset[where])]
        return result

    def check_error(self, probes=3, *, seed=0) -> float:
        """Observed relative Frobenius error on random products against the source."""
        team = self._rep.team
        n, key = team.checked("check_error", lambda: (check_int(probes, "probes", 1),
                                                       check_int(seed, "seed")))
        team.same((n, key), "check_error probes")
        start = 0 if team.rows is None else team.rows.start
        stream = np.random.PCG64(key).advance(start*n)
        B = np.random.Generator(stream).random((len(self.X), n))
        B = np.where(B > .5, -1., 1.).astype(self.source.dtype)
        ref = (self.source @ B).astype(float, copy=False)
        approx = self._forward(B).astype(float, copy=False)
        # Normalize both products by a shared power of two before subtraction
        # and squaring. A tiny or huge covariance can have an order-one error.
        peak = team.maximum(max(float(np.max(np.abs(v), initial=0.)) for v in (ref, approx)))
        if not np.isfinite(peak):
            raise FloatingPointError("nonfinite kernel error probes")
        exponent = -int(np.frexp(peak)[1])
        with np.errstate(under="ignore"):
            np.ldexp(ref, exponent, out=ref)
            np.ldexp(approx, exponent, out=approx)
            norm = np.linalg.norm if team.rows is None else team.rows.norm
            a, b = float(norm(approx - ref)), float(norm(ref))
        return a/b if b else (0. if not a else np.inf)


class HierarchicalOperator(_Methods, LinearOperator):
    """Compressed nested-basis operator with original sample ordering."""

    def __init__(self, source, storage, options):
        self._initialize(source, storage, options)
        super().__init__(shape=source.shape, dtype=source.dtype)

    _matvec = _matmat = _Methods._forward
    _rmatvec = _rmatmat = _Methods._reverse


class DistributedHierarchy(_Methods, RowOperator):
    """Original layout at the API boundary, spatial ownership within the tree."""

    def __init__(self, source, storage, options):
        self._initialize(source, storage, options)
        super().__init__(source.layout, self._forward, matmat=self._forward,
                         rmatvec=self._reverse, rmatmat=self._reverse, dtype=source.dtype)

    def redistribute(self, layout):
        """Build a fresh distributed representation on each requested subgroup."""
        source = self.source.redistribute(layout)
        return self.layout.checked("subgroup hierarchy", type(self), source,
                                   self.storage, self._options)


class _HSS:
    _ulv = None
    _rep: Any
    _options: Any
    X: Any

    def factorize(self, *, shift=0., max_bytes=None, max_front_bytes=None):
        """Build reusable SPD factors of this HSS approximation plus shift I."""
        return ULV(self, shift=shift, max_bytes=max_bytes, max_front_bytes=max_front_bytes)

    def solve(self, B):
        """Lazily retain unshifted ULV factors and solve the compressed system."""
        if self._ulv is None:
            factor = self.factorize()
            self._check_solutions(factor)
            self._ulv = factor
        return self._ulv.solve(B)

    def _check_solutions(self, factor, count=64):
        """Warn if solutions of the compressed system miss the source by far.

        The compression error grows by up to the condition number. Compare
        the solution for random signs with the source on a few rows.
        """
        rep = self._rep
        tree, team = rep.tree, rep.team
        tol = self._options["compression_tol"]
        stream = np.random.PCG64(0).advance(0 if team.rows is None else team.rows.start)
        b = np.where(np.random.Generator(stream).random(len(self.X)) > .5, -1., 1.)
        try:
            x = np.asarray(factor.solve(b), dtype=float)
        except FloatingPointError:    # out of range for this scale of B only
            return
        x, b = tree.perm.pull(np.column_stack((x, b))).T
        count = min(count, tree.n)
        rows = (2*np.arange(count) + 1)*tree.n//(2*count)
        points = tree.samples(rows)

        def residual():
            r = rep.eval(points, tree.X) @ x
            own = np.flatnonzero((rows >= tree.start) & (rows < tree.stop))
            local = rows[own] - tree.start
            r[own] += rep.shift*x[local] - b[local]
            return r
        r = team.total(team.checked("HSS residual", residual))
        error = float(np.sqrt(np.mean(r*r)))
        if error > 100*tol:
            warnings.warn(
                f"solutions of the HSS system leave a relative residual of about {error:.1g} "
                f"in the kernel system (compression_tol={tol:g}). Reduce "
                "compression_tol, or use factorize() as a preconditioner for pcg",
                RuntimeWarning, stacklevel=3)


class LocalHSS(_HSS, HierarchicalOperator):
    """Single-process HSS with ULV factorization."""


class DistributedHSS(_HSS, DistributedHierarchy):
    """HSS with locally owned ULV factors."""


def _compress(source, storage, options):
    if not isinstance(getattr(source, "_local", source), KernelOperator):
        raise TypeError("compression requires a blocked or cached kernel operator")
    local = getattr(source, "layout", None) is None
    cls: Any = HierarchicalOperator if local else DistributedHierarchy
    if storage == "hss" and source.is_symmetric:
        cls = LocalHSS if local else DistributedHSS
    return cls(source, storage, options)


def hss(K: Any, *, compression_tol=1.e-6, leaf_size=64, sample_size=96,
        max_rank=None, max_bytes=None):
    """Compress off-diagonal sibling blocks into a nested HSS representation.

    Only diagonal leaves are dense. Unlike strong admissibility, every
    distinct sibling pair is compressed, even when its point sets touch.
    """
    return _compress(K, "hss", dict(compression_tol=compression_tol, leaf_size=leaf_size,
                                   sample_size=sample_size, max_rank=max_rank,
                                   max_bytes=max_bytes))


def h2(K: Any, *, compression_tol=1.e-6, leaf_size=64, sample_size=96,
       max_rank=None, max_bytes=None, eta=.5):
    """Compress a local or row-distributed kernel with strong admissibility.

    Far blocks require separation >= eta times the larger cluster diameter.
    The tolerance controls sampled interpolation error, not operator norm.
    Inspect storage_stats() and check_error() for rank and accuracy diagnostics.
    """
    return _compress(K, "h2", dict(compression_tol=compression_tol, leaf_size=leaf_size,
                                  sample_size=sample_size, max_rank=max_rank,
                                  max_bytes=max_bytes, eta=eta))
