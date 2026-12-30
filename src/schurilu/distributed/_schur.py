"""Schur complement preconditioner on the interface unknowns of all processes.

Process i orders its interior unknowns first and its interface unknowns, the
ones coupled to other processes, last:

    A_i = [B_i F_i; E_i C_i],    S_i = C_i - E_i inv(B_i) F_i.

After the interior elimination the interface unknowns y of all processes solve

    S_i y_i + sum_j E_ij y_j = g_i,

where E_ij are entries of A. A few GMRES steps solve this system together.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

import numpy as np
import scipy.sparse as sp

from schurilu._params import check_int, check_real
from schurilu.preconditioners import ILUResult

from ._layout import RowLayout, _checked_same, _mpi
from ._local import Host, Local, factor
from ._schwarz import _Exchange, _local_csr, _Preconditioner


class _PartialILU:
    """The two halves of a solve with a partial ILU, around its Schur complement."""

    def __init__(self, result: Any):
        f = getattr(result, "_own", result)
        k = f.nB
        p = getattr(result, "p", None)    # ordering of schurilu.parallel
        self.p = None if p is None else p[:k]
        empty = sp.csr_matrix((k, k), dtype=f.dtype)
        diagonal = f._diagonal()[:k]
        self.lower: Any = ILUResult(f.L[:k, :k], np.ones(k, f.dtype), empty, backend=f.backend)
        self.upper: Any = ILUResult(empty, diagonal, f.U[:k, :k], backend=f.backend)
        if f is not result:
            from schurilu.parallel import prepare
            self.lower, self.upper = prepare(self.lower), prepare(self.upper)
        self.E, self.F, self.S = f.E, f.F, f.S
        self.nB, self.n, self.dtype = k, f.n, f.dtype

    def eliminate(self, b):
        head = b[:self.nB]
        w = self.lower.solve(head if self.p is None else head[self.p])
        return w, b[self.nB:] - self.E @ w

    def back_substitute(self, w, y):
        x = self.upper.solve(w - self.F @ y)
        if self.p is None:
            return np.concatenate((x, y))
        out = np.empty((self.n,) + x.shape[1:], np.result_type(x, y))
        out[self.p] = x
        out[self.nB:] = y
        return out


class _NoInterior:
    """A process whose unknowns are all coupled to other processes."""

    def __init__(self, A):
        self.S, self.dtype = A, A.dtype

    def eliminate(self, b):
        return None, b

    def back_substitute(self, w, y):
        return y


class _Explicit:
    """The interface rows S_i y + E_off y_ghost = g with S_i formed by a partial factorization.

    `partial` holds `S` and `dtype`, and splits a solve with [B F; E C] in two:
    `eliminate(b)` returns (w, g) with g = b_C - E inv(B) b_B, and
    `back_substitute(w, y)` returns [inv(B) (b_B - F y); y]. Only w links the two.
    """

    def __init__(self, partial: Any, solver: Any, off: Any, m: int, arrays: Host):
        if tuple(partial.S.shape) != (m, m):
            raise ValueError(f"the Schur complement must have shape {(m, m)}, got {tuple(partial.S.shape)}")
        self.partial, self.solver, self.S, self.off, self.m = partial, solver, partial.S, off, m
        self.arrays = arrays
        self._promoted: Any = (None, None)
        self.dtype = np.result_type(arrays.dtype(partial), solver.dtype)

    def _finite(self, x):
        if not self.arrays.finite(x):
            raise ValueError("preconditioner returned NaN or Inf")
        return x

    def start(self, r):
        w, g = self.partial.eliminate(r)
        return w, self._finite(g)

    def precondition(self, v, dtype):
        return self.solver(v, dtype)

    def product(self, y, ghosts, dtype):
        known, S = self._promoted
        if known is None or known != dtype:    # np.dtype("d") == None is True
            S = self.arrays.promote(self.S, dtype)
            self._promoted = dtype, S
        x = S @ y
        return x if self.off is None else x + self.off @ ghosts

    def finish(self, w, y, ghosts, dtype):
        return self._finite(self.partial.back_substitute(w, y))


class _Implicit:
    """The same rows multiplied by inv(S_i), using only solves with all of A_i.

    The interface part of inv(A_i) [0; v] is inv(S_i) v.
    """

    def __init__(self, solver: Optional[Local], n: int, off: Any, m: int, arrays: Host):
        self.solver, self.n, self.off, self.m, self.arrays = solver, n, off, m, arrays
        self.dtype = None if solver is None else solver.dtype

    def _coupled(self, ghosts, dtype):
        assert self.solver is not None
        rhs = self.arrays.zeros((self.n, *ghosts.shape[1:]), dtype)
        rhs[self.n - self.m:] = self.off @ ghosts
        return self.solver(rhs, dtype)

    def start(self, r):
        x = r if self.solver is None else self.solver(r, self.arrays.dtype(r))
        return x, x[self.n - self.m:]

    def precondition(self, v, dtype):
        return v

    def product(self, y, ghosts, dtype):
        return y if self.off is None else y + self._coupled(ghosts, dtype)[self.n - self.m:]

    def finish(self, x, y, ghosts, dtype):
        return x if self.off is None else x - self._coupled(ghosts, dtype)


class _Reduction:
    """Sums and maxima that also carry a failure of any process."""

    def __init__(self, layout: RowLayout):
        self.layout = layout
        self.error: Optional[Exception] = None

    def attempt(self, func, *args):
        """Run local work. The next reduction raises its failure on all processes."""
        if self.error is None:
            try:
                return func(*args)
            except Exception as exc:
                self.error = exc
        return None

    def __call__(self, x, maximum=False):
        buf = np.empty(x.size + 1, x.dtype)
        buf[0], buf[1:] = self.error is not None, x.ravel()
        if self.layout.size > 1:
            mpi = _mpi()
            self.layout.comm.Allreduce(mpi.IN_PLACE, buf, op=mpi.MAX if maximum else mpi.SUM)
        if buf[0]:
            self.layout.agree(self.error, "Schur complement solve")
        return buf[1:].reshape(x.shape)


def _interface_gmres(rows, exchange, r, dtype, steps, tol):
    """Flexible GMRES on the interface unknowns, one Krylov space per column.

    Every reduction serves all columns. Return the state of `start`, the
    interface solution and its ghost values.
    """
    arrays, m = rows.arrays, rows.m
    reduce = _Reduction(exchange.layout)
    state, g = reduce.attempt(rows.start, r) or (None, arrays.zeros((m, *r.shape[1:]), dtype))
    shape = tuple(g.shape)
    k = 1 if len(shape) == 1 else shape[1]
    wide = np.result_type(dtype, np.float64)

    # Vectors of the block are stored by column: (k, m). Small arrays stay on the host.
    def load(x):
        return arrays.cast(x.reshape(m, k).T, wide)

    def unload(X):
        return arrays.cast(X.T, dtype).reshape(shape)

    def scale(X, power):
        # Two factors, because 2**power itself can overflow.
        for e in (power // 2, power - power // 2):
            X = X * arrays.like(np.ldexp(1., e))[:, None]
        return X

    def dot(U, W):
        return reduce(arrays.host((U @ W.conj()[:, :, None])[:, :, 0].conj()))

    def norm(W):
        return np.sqrt(reduce(arrays.host((abs(W)**2).sum(1))))

    G = load(g)
    power = np.frexp(reduce(arrays.peak(G), maximum=True))[1]
    G = scale(G, -power)
    beta = norm(G)
    active = beta > 0
    V = arrays.zeros((k, steps + 1, m), wide)
    Z = arrays.zeros((k, steps, m), wide)
    V[:, 0] = G * arrays.like(1 / np.where(active, beta, 1))[:, None]
    H = np.zeros((k, steps + 1, steps), wide)
    rhs = np.zeros((k, steps + 1), wide)
    rhs[:, 0] = beta
    cs, sn = np.zeros((k, steps)), np.zeros((k, steps), wide)
    used = np.zeros(k, np.int64)
    eps = np.finfo(dtype).eps

    for j in range(steps):
        if not active.any():
            break
        v = unload(V[:, j])
        z = reduce.attempt(rows.precondition, v, dtype)
        z = v * 0 if z is None else z
        ghosts = exchange(z)
        w = reduce.attempt(rows.product, z, ghosts, dtype)
        Z[:, j] = load(z)
        W = load(v if w is None else w) * arrays.like(active * 1.)[:, None]
        h = dot(V[:, :j + 1], W)
        size = np.sqrt(np.sum(np.abs(h)**2, axis=1))
        for again in (True, False):
            W = W - (arrays.like(h)[:, None] @ V[:, :j + 1])[:, 0]
            H[:, :j + 1, j] += h
            if again:
                h = dot(V[:, :j + 1], W)
        rest = norm(W)
        size = np.hypot(size, rest)
        rest = np.where(rest > 10 * eps * size, rest, 0.)

        # Givens rotations keep every process on the same branch.
        col = H[:, :, j]
        for i in range(j):
            a, b = col[:, i].copy(), col[:, i + 1].copy()
            col[:, i] = cs[:, i] * a + sn[:, i] * b
            col[:, i + 1] = cs[:, i] * b - sn[:, i].conj() * a
        a = col[:, j].copy()
        pivot = np.hypot(np.abs(a), rest)
        # Without a pivot, or after an overflow, a column keeps its last solution.
        active &= np.isfinite(pivot) & (pivot > 10 * eps * size)
        pivot[~active] = 1
        phase = np.where(a != 0, a / np.where(a != 0, np.abs(a), 1), 1)
        cs[:, j], sn[:, j] = np.abs(a) / pivot, phase * rest / pivot
        col[:, j], col[:, j + 1] = phase * pivot, 0
        t = rhs[:, j].copy()
        rhs[:, j], rhs[:, j + 1] = cs[:, j] * t, -sn[:, j].conj() * t
        used[active] = j + 1
        active &= (np.abs(rhs[:, j + 1]) > tol * beta) & (rest > 0)
        V[:, j + 1] = W * arrays.like(np.where(active, 1 / np.where(active, rest, 1), 0))[:, None]

    t = np.zeros((k, steps), wide)
    for c in range(k):
        for i in range(used[c] - 1, -1, -1):
            u = slice(i + 1, used[c])
            t[c, i] = (rhs[c, i] - H[c, i, u] @ t[c, u]) / H[c, i, i]
    y = unload(scale((arrays.like(t)[:, None] @ Z)[:, 0], power))
    return state, y, exchange(y)


class Schur(_Preconditioner):
    """Eliminate the interior unknowns and solve the coupled interface equations."""

    is_symmetric = is_hermitian = False    # rejected by PCG

    def __init__(self, layout, rows, dtype, arrays, p, exchange, inner, inner_tol):
        super().__init__(layout, rows, dtype, arrays)
        self.inner, self.inner_tol = inner, inner_tol
        self._p, self._exchange = arrays.like(p), exchange
        self.n_interface = int(layout.sum(rows.m))

    @property
    def local(self) -> Any:
        """Factors of this process, or None without local rows."""
        rows = self._local
        return rows.partial if isinstance(rows, _Explicit) else rows.solver and rows.solver.solver

    def _apply(self, b):
        layout, rows, arrays = self.layout, self._local, self._arrays
        a, dtype = _checked_same(layout.comm, "Schur input", self._input, b)
        if not all(a.shape[1:]):
            return arrays.copy(a)
        r = a[self._p]
        if a.ndim == 2 and a.shape[1] == 1:
            r = r[:, 0]
        with np.errstate(all="ignore"):
            if self.n_interface:
                state, y, ghosts = _interface_gmres(rows, self._exchange, r, dtype,
                                                    self.inner, self.inner_tol)
            else:
                state, y = layout.checked("Schur local solve", rows.start, r)
                ghosts = y[:0]

            def finish():
                x = arrays.zeros(a.shape, dtype)
                x[self._p] = arrays.cast(rows.finish(state, y, ghosts, dtype), dtype).reshape(a.shape)
                return x

            return layout.checked("Schur local solve", finish)


def _takes_nB(method):
    try:
        return "nB" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def _local_rows(method, schur_method, options, D, off, nB, arrays):
    """Factor the local rows, with their nB interior unknowns first."""
    n, m = D.shape[0], D.shape[0] - nB
    if not callable(method) or not (schur_method is None or callable(schur_method)):
        raise TypeError("method and schur_method must be factorizations such as schurilu.ilut")
    block = arrays.matrix(D) if n else D
    couplings = arrays.matrix(off) if off.nnz else None
    partial: Any = None
    if m and _takes_nB(method) and "nB" not in options:
        partial = method(block, nB=nB, **options) if nB else _NoInterior(block)
        if not hasattr(partial, "eliminate"):
            # Factors on a device split their solves only if they say how.
            partial = _PartialILU(partial) if arrays.device is None else None
    if partial is None:
        return _Implicit(factor(method, block, options, arrays), n, couplings, m, arrays)
    last = (factor(method, partial.S, options, arrays) if schur_method is None
            else factor(schur_method, partial.S, {}, arrays))
    return _Explicit(partial, last, couplings, m, arrays)


def schur(A: Any, method: Callable, *, inner: int = 5, inner_tol: float = 1e-2,
          schur_method: Optional[Callable] = None, **options: Any) -> Schur:
    """Precondition with the Schur complement of the unknowns that couple processes.

    Each process eliminates its interior unknowns. All processes then solve for
    the interface unknowns together, with at most `inner` GMRES steps or until
    the residual falls by `inner_tol`. The steps are preconditioned by the local
    Schur complements. Use the result with a flexible method such as FGMRES.

    If `method` has an `nB` argument, `method(block, nB=nB, **options)` forms the
    local Schur complement, which `schur_method(S)` or else
    `method(S, **options)` factors. Any other method factors the whole
    diagonal block, and the interface equations use solves with it.
    """
    layout, a, arrays = _local_csr(A)

    def validate():
        return (check_int(inner, "inner", minimum=1),
                check_real(inner_tol, "inner_tol"))

    limits = layout.checked("Schur options", validate)
    layout.require_same(limits, "Schur options")

    def split():
        own = (a.indices >= layout.start) & (a.indices < layout.stop)
        ghosts = np.unique(a.indices[~own]).astype(np.int64)
        kept = np.concatenate(([0], np.cumsum(own, dtype=np.int64)))[a.indptr]
        D = sp.csr_matrix((a.data[own], a.indices[own] - layout.start, kept),
                          shape=(layout.nloc, layout.nloc))
        off = sp.csr_matrix((a.data[~own], np.searchsorted(ghosts, a.indices[~own]), a.indptr - kept),
                            shape=(layout.nloc, len(ghosts)))
        return D, off, ghosts

    D, off, ghosts = layout.checked("Schur splitting", split)
    exchange = _Exchange(layout, ghosts, arrays)

    def factorize():
        coupled = np.diff(off.indptr) > 0
        for _, ids in exchange.send:
            coupled[ids] = True
        p = np.concatenate((np.flatnonzero(~coupled), np.flatnonzero(coupled)))
        nB = int(layout.nloc - coupled.sum())
        position = np.empty(layout.nloc, np.int64)
        position[p] = np.arange(layout.nloc) - nB
        # Ghosts are interface unknowns of their owners, so only the numbers sent change.
        exchange.send = [(q, position[ids]) for q, ids in exchange.send]
        block = D[p][:, p].tocsr()
        block.sort_indices()
        return _local_rows(method, schur_method, options, block, off[p[nB:]], nB, arrays), p

    rows, p = layout.checked("local factorization", factorize)
    return Schur(layout, rows, a.dtype, arrays, p, exchange, *limits)
