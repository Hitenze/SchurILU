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
import warnings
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


class _TwoFactors:
    """The same for a method that only factors whole matrices: the factors of B, and S as an operator."""

    def __init__(self, A: Any, nB: int, method: Callable, options: dict, arrays: Host):
        blocks = A[:nB, :nB], A[:nB, nB:], A[nB:, :nB], A[nB:, nB:]
        B, self.F, self.E, self.C = (arrays.matrix(a.tocsr()) for a in blocks)
        self.arrays, self.shape = arrays, blocks[3].shape
        solver = factor(method, B, options, arrays)
        assert solver is not None    # nB > 0
        self.B = solver
        self.dtype = self.B.dtype

    @property
    def S(self):    # an attribute would be a reference cycle, which keeps the factors alive
        return self

    def times(self, y, scale):
        """scale * S @ y. F and B can be much smaller than the scaled E and C."""
        w = self.B(self.F @ y, self.arrays.dtype(y))
        return self.C @ (y * scale) - self.E @ (w * scale)

    def __matmul__(self, y):
        return self.times(y, 1.)

    def eliminate(self, b):
        k = self.B.n
        w = self.B(b[:k], self.arrays.dtype(b))
        return w, b[k:] - self.E @ w

    def back_substitute(self, w, y):
        return self.arrays.concatenate((w - self.B(self.F @ y, self.arrays.dtype(y)), y))


class _Tail:
    """Solves with S = C - E inv(B) F by factors of [B F; E C]: the last entries of a solve with [0; v]."""

    def __init__(self, whole: Local, m: int):
        self.whole, self.m, self.dtype = whole, m, whole.dtype
        self.solver = whole.solver

    def __call__(self, v, dtype):
        k = self.whole.n - self.m
        b = self.whole.arrays.zeros((self.whole.n, *v.shape[1:]), dtype)
        b[k:] = v
        return self.whole(b, dtype)[k:]


class _NoInterior:
    """A process whose unknowns are all coupled to other processes."""

    def __init__(self, A: Any, dtype: Any):
        self.S, self.dtype = A, dtype

    def eliminate(self, b):
        return None, b

    def back_substitute(self, w, y):
        return y


class _NoInterface:
    """A process that only needs its own factors, or none without rows."""

    m = 0

    def __init__(self, solver: Optional[Local], arrays: Host):
        self.solver, self.arrays = solver, arrays
        self.local = None if solver is None else solver.solver
        self.dtype = None if solver is None else solver.dtype

    def start(self, r):
        x = r if self.solver is None else self.solver(r, self.arrays.dtype(r))
        return x, x[len(x):]

    def precondition(self, v, dtype):
        return v

    def product(self, y, ghosts, dtype):
        return y

    def finish(self, x, y, ghosts, dtype):
        return x


class _Interface:
    """The interface rows S_i y + E_off y_ghost = g of a process.

    `partial` holds `S` and `dtype`, and splits a solve with [B F; E C] in two:
    `eliminate(b)` returns (w, g) with g = b_C - E inv(B) b_B, and
    `back_substitute(w, y)` returns [inv(B) (b_B - F y); y]. Only w links the two.
    """

    def __init__(self, partial: Any, solver: Any, off: Any, m: int, arrays: Host, local: Any,
                 is_complex: bool, scale: float, whole: Optional[Local] = None):
        if tuple(partial.S.shape) != (m, m):
            raise ValueError(f"the Schur complement must have shape {(m, m)}, got {tuple(partial.S.shape)}")
        self.partial, self.solver, self.S, self.off, self.m = partial, solver, partial.S, off, m
        self.arrays, self.local = arrays, local
        self.whole, self.is_complex = whole, is_complex
        self._promoted: Any = (None, None)
        self.dtype = np.result_type(arrays.dtype(partial), solver.dtype)
        if is_complex:    # also for real factors
            self.dtype = np.result_type(self.dtype, np.complex64)
        limit = 2.**(np.finfo(self.dtype).maxexp - 2)
        self.scale = min(max(scale, 1 / limit), limit)

    def _finite(self, x):
        if not self.arrays.finite(x):
            raise ValueError("preconditioner returned NaN or Inf")
        return x

    def start(self, r):
        w, g = self.partial.eliminate(r)
        return w, self._finite(g) * self.scale

    def precondition(self, v, dtype):
        return self.solver(v / self.scale, dtype)

    def _times_S(self, y, scale, dtype):
        known, S = self._promoted
        if known is None or known != dtype:    # np.dtype("d") == None is True
            S = self.arrays.promote(self.S, dtype)
            self._promoted = dtype, S
        return S.times(y, scale) if isinstance(S, _TwoFactors) else self.arrays.times(S, y * scale)

    def product(self, y, ghosts, dtype):
        # Large rows can overflow before they are scaled, small ones can make large vectors overflow.
        before, after = min(self.scale, 1.), max(self.scale, 1.)
        x = self._times_S(y, before, dtype)
        return (x if self.off is None else x + self.arrays.times(self.off, ghosts * before)) * after

    def finish(self, w, y, ghosts, dtype):
        return self.partial.back_substitute(w, y)


class _Scaled:
    """The interface rows of a process times inv(S_i), using solves with all of A_i only.

    The interface part of inv(A_i) [0; v] is inv(S_i) v. This needs no factors
    of B, but loses accuracy if A_i is nearly singular.
    """

    def __init__(self, whole: Local, off: Any, m: int, is_complex: bool):
        self.whole, self.off, self.m, self.arrays = whole, off, m, whole.arrays
        self.local, self.is_complex = whole.solver, is_complex
        self.dtype = np.result_type(whole.dtype, np.complex64) if is_complex else whole.dtype
        self._tail = whole.n - m

    def _coupled(self, ghosts, dtype):
        b = self.arrays.zeros((self.whole.n, *ghosts.shape[1:]), dtype)
        b[self._tail:] = self.arrays.times(self.off, ghosts)
        return self.whole(b, dtype)

    def start(self, r):
        x = self.whole(r, self.arrays.dtype(r))
        return x, x[self._tail:]

    def precondition(self, v, dtype):
        return v

    def product(self, y, ghosts, dtype):
        return y if self.off is None else y + self._coupled(ghosts, dtype)[self._tail:]

    def finish(self, x, y, ghosts, dtype):
        return x if self.off is None else x - self._coupled(ghosts, dtype)


def _miss(solver: Local, A: Any, size: float) -> float:
    """Residual of a solve with random entries in [0, 1), plus the rounding error of the product."""
    b = solver.arrays.like(np.random.default_rng(0).random(solver.n).astype(solver.dtype))
    x = solver(b, solver.dtype)
    return float(abs(A @ x - b).max()) + float(abs(x).max()) * size * float(np.finfo(solver.dtype).eps)


class _Agreement:
    """Local work whose failure every process sees in the next reduction.

    Between two reductions a process only calls `attempt`, `reduce` and the
    exchange, so none can leave while the others wait. The reductions share
    one buffer of bytes. Its caller allocates it.
    """

    def __init__(self, layout: RowLayout, buffer: np.ndarray):
        self.layout, self.buffer = layout, buffer
        self.error: Optional[Exception] = None

    def attempt(self, func, *args):
        if self.error is None:
            try:
                return func(*args)
            except Exception as exc:
                self.error = exc
        return None

    def reduce(self, shape, dtype, func, *args, maximum=False):
        """Combine the host arrays func(*args) of all processes. The next call overwrites the result."""
        buf = self.buffer[:(int(np.prod(shape)) + 1) * np.dtype(dtype).itemsize].view(dtype)

        def fill():
            buf[1:] = func(*args).ravel()

        self.attempt(fill)
        if self.error is not None:
            buf[:] = 1
        else:
            buf[0] = 0
        if self.layout.size > 1:
            mpi = _mpi()
            self.layout.comm.Allreduce(mpi.IN_PLACE, buf, op=mpi.MAX if maximum else mpi.SUM)
        if buf[0] != 0:
            self.layout.agree(self.error, "Schur complement solve")
        return buf[1:].reshape(shape)


class _Krylov:
    """The vectors of one process in the interface GMRES. Every method is local.

    A block of k vectors is stored by column, as (k, m). Inner products are
    host arrays.
    """

    def __init__(self, rows, k, dtype, steps):
        self.rows, self.arrays, self.m, self.k = rows, rows.arrays, rows.m, k
        self.dtype, self.wide, self.steps = dtype, np.result_type(dtype, np.float64), steps

    def begin(self, rhs):
        self.state, g = self.rows.start(rhs())
        self.shape = tuple(g.shape)
        self.W = self._load(g)
        return self.arrays.peak(self.W)

    def _load(self, x):
        return self.arrays.cast(x.reshape(self.m, self.k).T, self.wide)

    def _unload(self, X):
        return self.arrays.cast(X.T, self.dtype).reshape(self.shape)

    def _power2(self, X, power):
        # Two factors, because 2**power itself can overflow.
        for e in (power // 2, power - power // 2):
            X = X * self.arrays.like(np.ldexp(1., e))[:, None]
        return X

    def scale(self, power):
        self.W = self._power2(self.W, -power)
        self.V = self.arrays.zeros((self.k, self.steps + 1, self.m), self.wide)
        self.Z = self.arrays.zeros((self.k, self.steps, self.m), self.wide)
        # The small arrays too, before the reduction that agrees on failures.
        self.H = np.zeros((self.k, self.steps + 1, self.steps), self.wide)
        self.rhs = np.zeros((self.k, self.steps + 1), self.wide)
        self.cs = np.zeros((self.k, self.steps))
        self.sn = np.zeros((self.k, self.steps), self.wide)
        self.t = np.zeros((self.k, self.steps), self.wide)
        self.used = np.zeros(self.k, np.int64)
        return self.squares()

    def squares(self):
        return self.arrays.host((abs(self.W)**2).sum(1))

    def direction(self, j, norms, active):
        """Append the normalized W to the basis and precondition it."""
        self.V[:, j] = self.arrays.scaled(self.W, 1 / np.where(active, norms, 1), active)
        z = self.rows.precondition(self._unload(self.V[:, j]), self.dtype)
        self.Z[:, j] = self._load(z)
        return z

    def expand(self, j, z, ghosts, active):
        w = self._load(self.rows.product(z, ghosts, self.dtype))
        self.W = self.arrays.scaled(w, np.ones(self.k), active)
        return self.products(j)

    def products(self, j):
        # Conjugate W rather than the whole basis.
        return self.arrays.host(self.arrays.times(self.V[:, :j + 1], self.W.conj()[:, :, None])[:, :, 0].conj())

    def orthogonalize(self, h, j=None):
        """Subtract the combination h of the basis. Return the new products or squares."""
        self.W = self.W - self.arrays.times(self.arrays.like(h)[:, None], self.V[:, :h.shape[1]])[:, 0]
        return self.squares() if j is None else self.products(j)

    def combine(self, t, power):
        return self._unload(self._power2(self.arrays.times(self.arrays.like(t)[:, None], self.Z)[:, 0], power))


def _interface_gmres(rows, exchange, layout, rhs_rows, k, dtype, steps, tol, buffer):
    """Flexible GMRES on the interface unknowns, one Krylov space per column.

    Every reduction serves all columns. Return the function that completes
    the solution of this process. It raises an error of the last local work.
    """
    local = _Krylov(rows, k, dtype, steps)
    agreement = _Agreement(layout, buffer)
    reduce, width = agreement.reduce, k * dtype.itemsize

    def swap(x):
        # Take part in the messages even after a local failure.
        try:
            return exchange(x, width)
        except Exception as exc:
            agreement.error = agreement.error or exc
        return None

    peak = reduce(k, np.float64, local.begin, rhs_rows, maximum=True)
    power = np.frexp(peak)[1]
    beta = np.sqrt(reduce(k, np.float64, local.scale, power))
    active = beta != 0    # a NaN after an overflow has to raise in the first solve
    H, rhs, cs, sn, t, used = local.H, local.rhs, local.cs, local.sn, local.t, local.used
    rhs[:, 0] = rest = beta
    eps = np.finfo(dtype).eps

    for j in range(steps):
        if not active.any():
            break
        z = agreement.attempt(local.direction, j, rest, active)
        ghosts = swap(z)
        h = reduce((k, j + 1), local.wide, local.expand, j, z, ghosts, active)
        size = np.sqrt(np.sum(np.abs(h)**2, axis=1))
        H[:, :j + 1, j] = h
        h = reduce((k, j + 1), local.wide, local.orthogonalize, h, j)
        H[:, :j + 1, j] += h
        rest = np.sqrt(reduce(k, np.float64, local.orthogonalize, h))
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
        # Before the first solution an overflow makes the result NaN, which raises.
        finite = np.isfinite(pivot)
        t[active & ~finite & (used == 0)] = np.nan
        active &= finite & (pivot > 10 * eps * size)
        pivot[~active] = 1
        phase = np.where(a != 0, a / np.where(a != 0, np.abs(a), 1), 1)
        cs[:, j], sn[:, j] = np.abs(a) / pivot, phase * rest / pivot
        col[:, j], col[:, j + 1] = phase * pivot, 0
        a = rhs[:, j].copy()
        rhs[:, j], rhs[:, j + 1] = cs[:, j] * a, -sn[:, j].conj() * a
        used[active] = j + 1
        active &= (np.abs(rhs[:, j + 1]) > tol * beta) & (rest > 0)

    for c in range(k):
        for i in range(used[c] - 1, -1, -1):
            u = slice(i + 1, used[c])
            t[c, i] = (rhs[c, i] - H[c, i, u] @ t[c, u]) / H[c, i, i]
    y = agreement.attempt(local.combine, t, power)
    ghosts = swap(y)

    def finish():
        if agreement.error is not None:
            raise agreement.error
        return rows.finish(local.state, y, ghosts, dtype)

    return finish


class Schur(_Preconditioner):
    """Eliminate the interior unknowns and solve the coupled interface equations."""

    is_symmetric = is_hermitian = False    # rejected by PCG

    def __init__(self, layout, rows, dtype, arrays, p, exchange, inner, inner_tol):
        super().__init__(layout, rows, dtype, arrays)
        self.inner, self.inner_tol = inner, inner_tol
        self._p, self._exchange = p, exchange
        self.n_interface = int(layout.sum(rows.m))

    @property
    def local(self) -> Any:
        """Factors of this process, or None without local rows."""
        return self._local.local

    def _apply(self, b):
        layout, rows, arrays = self.layout, self._local, self._arrays
        # The Krylov space cannot grow beyond the interface.
        steps = min(self.inner, self.n_interface)

        def prepare():
            (a, dtype), metadata = self._input(b)
            k = 1 if a.ndim == 1 else a.shape[1]
            return (a, dtype, k, np.empty((k * steps + 1) * 16, np.uint8)), metadata

        a, dtype, k, buffer = _checked_same(layout.comm, "Schur input", prepare)
        if not k:
            return arrays.copy(a)

        def rhs():
            return (a if a.ndim == 1 or k > 1 else a[:, 0])[self._p]

        def result(finish):
            x = arrays.zeros(a.shape, dtype)
            x[self._p] = arrays.cast(finish(), dtype).reshape(a.shape)
            if not arrays.finite(x):
                raise ValueError("preconditioner returned NaN or Inf")
            return x

        with np.errstate(all="ignore"):
            if self.n_interface:
                finish = _interface_gmres(rows, self._exchange, layout, rhs, k, dtype,
                                          steps, self.inner_tol, buffer)
            else:
                def finish():
                    return rows.start(rhs())[0]
            return layout.checked("Schur local solve", result, finish)


def _join_empty(D, coupled):
    """Add interior unknowns whose row or column in B is zero, such as multipliers, to the interface."""
    if not coupled.any():
        return
    P = sp.csr_matrix((D.data != 0, D.indices, D.indptr), shape=D.shape, copy=True)
    P.eliminate_zeros()
    interior = (~coupled).astype(np.int64)
    rows, cols = P @ interior, P.T @ interior    # entries left in B
    found = np.flatnonzero(~coupled & ((rows == 0) | (cols == 0))).tolist()
    T = P.tocsc() if found else P
    while found:
        i = found.pop()
        if not coupled[i]:
            coupled[i] = True
            for M, left in ((P, cols), (T, rows)):
                j = M.indices[M.indptr[i]:M.indptr[i + 1]]
                left[j] -= 1
                found.extend(j[left[j] == 0].tolist())


def _row_scale(*rows):
    """A power of two near 1 / the largest entry, so that GMRES weighs all processes alike.

    Entries of A rather than of S_i, which can be tiny beside the couplings or
    huge after a small pivot.
    """
    size = max((float(abs(a).max()) for a in rows if len(a)), default=0.)
    return float(np.ldexp(1., np.clip(-np.frexp(size)[1], -1022, 1022))) if size > 0 else 1.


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
    if schur_method is not None and not _takes_nB(method):
        raise TypeError("schur_method needs a method with an nB argument, such as schurilu.ilut")
    last_method, last_options = (method, options) if schur_method is None else (schur_method, {})
    if not m:
        return _NoInterface(factor(method, arrays.matrix(D) if n else D, options, arrays), arrays)
    scale = _row_scale(D.data[D.indptr[nB]:], off.data)
    off, is_complex = arrays.matrix(off) if off.nnz else None, D.dtype.kind == "c"
    if not nB:
        last = factor(last_method, arrays.given(D), last_options, arrays)
        assert last is not None
        return _Interface(_NoInterior(arrays.matrix(D), last.dtype), last, off, m, arrays, last.solver, is_complex, scale, last)
    if _takes_nB(method) and "nB" not in options:
        partial = method(arrays.given(D), nB=nB, **options)
        if not hasattr(partial, "eliminate") and arrays.device is None:
            partial = _PartialILU(partial)
        # Factors on a device split their solves only if they say how.
        if hasattr(partial, "eliminate"):
            last = factor(last_method, arrays.given(partial.S), last_options, arrays)
            assert last is not None
            return _Interface(partial, last, off, m, arrays, partial, is_complex, scale)
        if schur_method is not None:
            raise TypeError("schur_method needs factors with eliminate and back_substitute")
    whole = factor(method, arrays.given(D), options, arrays)
    assert whole is not None
    # B can be singular although A_i is not, as in saddle point problems.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            partial = _TwoFactors(D, nB, method, options, arrays)
            size = float(abs(D.data).max())
            B = arrays.matrix(D[:nB, :nB].tocsr())
            accurate = _miss(partial.B, B, size) <= 3 * _miss(whole, arrays.matrix(D), size)
        except Exception:
            accurate = False
    if not accurate:
        return _Scaled(whole, off, m, is_complex)
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return _Interface(partial, _Tail(whole, m), off, m, arrays, whole.solver, is_complex, scale, whole)


def schur(A: Any, method: Callable, *, inner: int = 5, inner_tol: float = 0.,
          schur_method: Optional[Callable] = None, **options: Any) -> Schur:
    """Precondition with the Schur complement of the unknowns that couple processes.

    Each process eliminates its interior unknowns. All processes then solve for
    the interface unknowns together, with `inner` GMRES steps, or fewer once the
    residual falls by a positive `inner_tol`. The steps are preconditioned by the
    local Schur complements. Use the result with a flexible method such as FGMRES.

    If `method` has an `nB` argument, `method(block, nB=nB, **options)` forms the
    local Schur complement, which `schur_method(S)` or else
    `method(S, **options)` factors. Any other method factors the whole
    diagonal block and its interior part, and the interface equations use
    solves with both. If the interior part of any process is singular or its
    factors are much less accurate, all processes use the whole block only.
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
        coupled[exchange.halo.positions] = True
        _join_empty(D, coupled)
        p = np.concatenate((np.flatnonzero(~coupled), np.flatnonzero(coupled)))
        nB = int(layout.nloc - coupled.sum())
        position = np.empty(layout.nloc, np.int64)
        position[p] = np.arange(layout.nloc) - nB
        # Ghosts are interface unknowns of their owners, so only the numbers sent change.
        exchange.renumber(position)
        block = D[p][:, p].tocsr()
        block.sort_indices()
        return _local_rows(method, schur_method, options, block, off[p[nB:]], nB, arrays), arrays.like(p)

    rows, p = layout.checked("local factorization", factorize)
    # Equations of both forms have different units, and GMRES would favour one of them.
    if layout.sum(isinstance(rows, _Scaled)) and getattr(rows, "whole", None) is not None:
        rows = _Scaled(rows.whole, rows.off, rows.m, rows.is_complex)
    return Schur(layout, rows, a.dtype, arrays, p, exchange, *limits)
