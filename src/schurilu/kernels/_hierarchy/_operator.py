"""Local and row-distributed views of a nested representation."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from schurilu._params import check_int
from schurilu.krylov._vectors import layout_of
from .._custom import CustomKernel
from .._matrix import KernelOperator, _indices, _ParameterSnapshot, on_matrices, on_vectors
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
        self._rep = rep = Representation(source, storage, **options)
        if source._cache is None or not isinstance(source.kind, CustomKernel):
            return
        ref, d = source.diag(), self.diag()

        def compare():
            # The entries are computed again, which a function with a state can change.
            if np.any(np.abs(d - ref) > 1e3*np.finfo(ref.dtype).eps*np.abs(ref)):
                raise ValueError("the kernel function no longer returns the cached entries")
        rep.team.checked("cached entries", compare)

    def __setstate__(self, state):
        getattr(super(), "__setstate__", self.__dict__.update)(state)
        self.__dict__.update(X=self.source.X, Y=self.source.X,
                             length_scale=self.source.length_scale)

    def storage_stats(self):
        """Owned numerical arrays and global totals. Payload counts exclude MPI headers."""
        factor = getattr(self, "_ulv", None)
        cached = factor.storage_stats() if factor is not None else {}
        return dict(self._rep.stats, last_sent_bytes=self._rep.sent,
                    local_cached_factor_bytes=cached.get("local_bytes", 0),
                    total_cached_factor_bytes=cached.get("total_bytes", 0),
                    last_received_bytes=self._rep.received)

    def _apply_nested(self, x, reverse, *, shift=None, inner=0.):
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
        result = self._rep.product(B, reverse, inner)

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
        if not isinstance(self.kind, CustomKernel):
            return self.source.diag()
        # The function can have changed since.
        rep = self._rep

        def leaves():
            d = np.empty(len(rep.tree.X))
            for t in rep.tree.levels[-1]:
                d[rep.tree.slice(t)] = rep.near.blocks[t, t].diagonal()
            return d[:, None] + rep.shift
        d = rep.tree.perm.invert_permutation(rep.team.checked("diagonal", leaves))
        return rep.team.checked("diagonal", lambda: d[:, 0].astype(self.source.dtype))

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
        parts = team.all(team.checked("block columns", lambda: (np.unique(i), np.unique(j))))
        unions = team.checked("block columns", lambda: [
            np.unique(np.concatenate(p)) for p in zip(*parts)])
        # One product for each row if there are fewer of them.
        flip = len(unions[0]) < len(unions[1])
        union, out = unions[1 - flip], result.T if flip else result
        if flip:
            i, j = j, i
        fetch = IndexExchange(team, offsets, i)
        for start in range(0, len(union), 32):
            chosen = union[start:start+32]

            def selectors():
                args = chosen - offsets[team.rank]
                local = np.flatnonzero((args >= 0) & (args < len(self.X)))
                B = np.zeros((len(self.X), len(chosen)), dtype=self.source.dtype)
                B[args[local], local] = 1.
                return B
            B = team.checked("block columns", selectors)
            Y = self._apply_nested(B, flip, shift=N.shift if include_noise else 0.)
            pulled = fetch.pull(Y)

            def store():
                where = np.flatnonzero(np.isin(j, chosen))
                out[:, where] = pulled[:, np.searchsorted(chosen, j[where])]
            team.checked("block columns", store)
        return result

    def check_error(self, probes=3, *, seed=0) -> float:
        """Observed relative Frobenius error on random products against the source."""
        team = self._rep.team
        n, key = team.checked("check_error", lambda: (check_int(probes, "probes", 1),
                                                       check_int(seed, "seed")))
        team.same((n, key), "check_error probes")
        start = 0 if team.rows is None else team.rows.start

        def signs():
            stream = np.random.PCG64(key).advance(start*n)
            B = np.random.Generator(stream).random((len(self.X), n))
            return np.where(B > .5, -1., 1.).astype(self.source.dtype)
        B = team.checked("error probes", signs)
        products = self.source @ B, self._forward(B)

        def largest():
            pair = [v.astype(float, copy=False) for v in products]
            return pair, max(float(np.max(np.abs(v), initial=0.)) for v in pair)
        (ref, approx), peak = team.checked("error probes", largest)
        # Normalize both products by a shared power of two before subtraction
        # and squaring. A tiny or huge covariance can have an order-one error.
        peak = team.maximum(peak)
        if not np.isfinite(peak):
            raise FloatingPointError("nonfinite kernel error probes")
        exponent = -int(np.frexp(peak)[1])

        def difference():
            with np.errstate(under="ignore"):
                np.ldexp(ref, exponent, out=ref)
                return np.ldexp(approx, exponent) - ref
        norm = np.linalg.norm if team.rows is None else team.rows.norm
        a = float(norm(team.checked("error probes", difference)))
        b = float(norm(ref))
        return a/b if b else (0. if not a else np.inf)


class HierarchicalOperator(_Methods, LinearOperator):
    """Compressed nested-basis operator with original sample ordering."""

    def __init__(self, source, storage, options):
        self._initialize(source, storage, options)
        super().__init__(shape=source.shape, dtype=source.dtype)

    def _matvec(self, x):
        return on_vectors(self._forward, self.shape[1], x)

    def _matmat(self, X):
        return on_matrices(self._forward, X)

    def _rmatvec(self, x):
        return on_vectors(self._reverse, self.shape[0], x)

    def _rmatmat(self, X):
        return on_matrices(self._reverse, X)


class _HSS:
    _ulv = None
    source: Any
    _rep: Any
    _options: Any
    X: Any

    def factorize(self, *, shift=0., max_bytes=None, max_front_bytes=None):
        """Build reusable SPD factors of this HSS approximation plus shift I."""
        return ULV(self, shift=shift, max_bytes=max_bytes, max_front_bytes=max_front_bytes)

    def solve(self, B):
        """Lazily retain unshifted ULV factors and solve the compressed system."""
        if self._ulv is not None:
            return self._ulv.solve(B)
        factor = self.factorize()
        message = self._solution_warning(factor, B)
        factor.matrix = None    # it would refer back to this object
        self._ulv = factor
        x = factor.solve(B)
        # A filter can turn this into an exception on some of the processes.
        if message:
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return x

    def _solution_warning(self, factor, B, count=1024):
        """A message if solutions of the compressed system miss the source by far.

        The compression error grows by up to the condition number. Compare
        the solution for random signs with the source on some of the rows.
        """
        rep = self._rep
        tree, team = rep.tree, rep.team
        tol = self._options["compression_tol"]

        def signs():
            stream = np.random.PCG64(0).advance(0 if team.rows is None else team.rows.start)
            b = np.where(np.random.Generator(stream).random(len(self.X)) > .5, -1., 1.)
            dtype = np.result_type(self.source.dtype, np.asarray(B).dtype)
            return b.astype(np.zeros(0, dtype).real.dtype)    # solutions are rounded to it
        b = team.checked("HSS residual", signs)
        try:
            x = factor.solve(b)
        except FloatingPointError:    # out of range for this scale of B only
            return None
        if tree.n <= count or self.source._cache is not None:
            Kx = self.source @ np.asarray(x, dtype=float)
            square = team.checked("HSS residual", lambda: float(np.sum((Kx - b)**2)))
            error = float(np.sqrt(team.total(square)/tree.n))
        else:
            error = self._sampled_residual(x, b, count)
        # The compression does not go below the precision of the source.
        eps = float(np.finfo(self.source.dtype).eps)
        if error <= min(100*max(tol, eps), .1):
            return None
        single = self.source.dtype == np.float32 and tol <= 10*eps
        advice = "Use float64 points" if single else "Reduce compression_tol"
        return (f"solutions of the HSS system leave a relative residual of about {error:.1g} "
                f"in the kernel system (compression_tol={float(tol):g}). "
                f"{advice}, or use factorize() as a preconditioner for pcg")

    def _sampled_residual(self, x, b, count):
        """Root mean square of ``K x - b`` on ``count`` rows."""
        rep = self._rep
        tree, team, dtype = rep.tree, rep.team, self.source.dtype
        pairs = tree.perm.pull(team.checked(
            "HSS residual", lambda: np.column_stack((x, b)).astype(float)))
        rows = (2*np.arange(count) + 1)*tree.n//(2*count)
        points = tree.samples(rows)

        def residual():
            r = np.zeros(count)
            for k in range(0, len(tree.X), 4096):    # bound the memory
                block, part = rep.eval(points, tree.X[k:k+4096]), pairs[k:k+4096]
                j = rows - tree.start - k
                i = np.flatnonzero((j >= 0) & (j < len(part)))
                j = j[i]
                block[i, j] = block[i, j].astype(dtype) + rep.shift    # as in the source
                r += block @ part[:, 0]
                r[i] -= part[j, 1]
            return r
        r = team.total(team.checked("HSS residual", residual))
        return float(np.sqrt(np.mean(r*r)))


class LocalHSS(_HSS, HierarchicalOperator):
    """Single-process HSS with ULV factorization."""


def _compress(source, storage, options):
    layout = layout_of(source)

    def check():
        # Entries come from the kernel function, not from the methods of a subclass.
        kinds: list[Any] = [KernelOperator]
        if layout is not None:
            from .._distributed import DistributedKernel
            kinds.append(DistributedKernel)
        if (type(source) is not kinds[-1]
                or type(getattr(source, "_local", source)) is not KernelOperator):
            raise TypeError("compression requires a blocked or cached kernel operator, "
                            "not a subclass")
    cls: Any
    if layout is None:
        check()
        cls = LocalHSS if storage == "hss" and source.is_symmetric else HierarchicalOperator
    else:
        layout.checked("kernel source", check)
        layout.require_same((source._key, storage), "kernel source")
        from ._rows import DistributedHierarchy, DistributedHSS
        cls = DistributedHSS if storage == "hss" and source.is_symmetric else DistributedHierarchy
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
