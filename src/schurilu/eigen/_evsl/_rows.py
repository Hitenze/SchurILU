# SPDX-License-Identifier: LGPL-2.1-only
"""eigen.evsl on MPI processes: groups of processes share the slices, and the processes of a
group share the rows of its vectors."""

from __future__ import annotations

import time
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from schurilu import backend as _backend
from schurilu.distributed._halo import private_comm
from schurilu.distributed._layout import RowLayout, _mpi
from schurilu.distributed._matrix import DistributedMatrix
from schurilu.distributed._messages import allgather, alltoall
from schurilu.distributed._operator import RowOperator, _invoke
from schurilu.distributed._schwarz import _fetch
from schurilu.eigen._evsl._hermitian import HermitianPencil
from schurilu.eigen._evsl._operators import OperatorPencil
from schurilu.eigen._evsl._ops import Pencil
from schurilu.eigen._params import component_maximum


class RowMatrix:
    """A distributed matrix or operator as the serial code uses a sparse matrix."""

    checked = blocks = True

    def __init__(self, op: RowOperator):
        self.op: Any = op
        self.layout, self.shape, self.dtype = op.layout, op.shape, op.dtype
        # Without the checks of matvec. A function of the caller gets a copy.
        self._product: Callable = getattr(op, "product", self._apply)
        self.explicit = isinstance(op, DistributedMatrix)
        self._abs: Any = None
        self._step: Any = None

    def _apply(self, X: np.ndarray) -> np.ndarray:
        return self.op.matvec(X.copy()) if X.ndim == 1 else self.op.matmat(X.copy())

    def __matmul__(self, X: np.ndarray) -> np.ndarray:
        return self._product(X)

    def __abs__(self) -> "RowMatrix":
        if self._abs is None:
            self._abs = RowMatrix(self.op._with_rows(abs(self.op._local_rows)))
        return self._abs

    def diagonal(self) -> np.ndarray:
        """The local part."""
        rows = self.layout
        return self.op._local_rows.diagonal(rows.start) if rows.nloc else np.zeros(0)

    def scaled(self, d: np.ndarray) -> "RowMatrix":
        """``D A D`` with the local part ``d`` of the diagonal of ``D``."""
        if not self.explicit:
            return RowMatrix(RowOperator(self.layout, lambda x: d * self._apply(d * x),
                                         dtype=self.dtype))
        everywhere = self.layout.allgather(d)
        return RowMatrix(self.op._with_rows(
            (sp.diags(d) @ self.op._local_rows @ sp.diags(everywhere)).tocsr()))

    def pencil(self, hermitian: bool) -> Callable:
        return HermitianRowPencil if hermitian else RowPencil

    def compiled_series(self, x: np.ndarray, backend: Optional[str]) -> bool:
        return (self.explicit and x.ndim == 1 and x.dtype == np.float64
                and self.dtype.kind == "f" and _backend._resolve(backend) == "cpp")

    def series(self, mu: np.ndarray, cc: float, dd: float, v: np.ndarray) -> np.ndarray:
        """``cheb_apply`` for the local rows, with the same bits."""
        halo, n = self.op._halo, len(v)
        if self._step is None:
            # The entries keep their order, with the ghost columns after the own ones.
            csr, rows = self.op._local_rows, self.layout
            own = (csr.indices >= rows.start) & (csr.indices < rows.stop)
            col = np.where(own, csr.indices - rows.start,
                           n + np.searchsorted(self.op.ghosts, csr.indices))
            self._step = sp.csr_matrix((csr.data.astype(np.float64), col, csr.indptr),
                                       shape=(n, n + halo.nghost))
        args = _backend._csr_args(self._step)
        halo.reserve(v.itemsize)
        old, new = np.empty((2, n + halo.nghost))
        new[:n], y = v, mu[0] * v
        for j in range(1, len(mu)):
            old, new = new, old
            pending, failure = halo.send(old[:n], v.itemsize)
            _mpi().Request.Waitall(pending)
            if failure is not None:
                raise failure
            old[n:] = halo.view(old, ghost=True)
            _backend._core.cheb_step(*args, n, j == 1, mu[j], cc, dd, old, new, y)
        return y


class _Rows(Pencil):
    """Local rows in the vectors of a pencil, whose own methods do the local part."""

    A: RowMatrix

    @property
    def nloc(self) -> int:
        return self.rows.nloc

    def dot(self, X: np.ndarray, Y: np.ndarray) -> Any:
        return self.total(super().dot(X, Y))

    def random(self, rng: np.random.Generator, k: Optional[int] = None) -> np.ndarray:
        """The local rows of the serial vectors."""
        return super().random(rng, k)[self.rows.rows]

    def total(self, x: Any) -> Any:
        x, shape = np.ascontiguousarray(x), np.shape(x)
        out = np.empty_like(x)
        self.rows.comm.Allreduce(x, out)
        return out.reshape(shape)[()]

    def small(self, f: Callable, *args: Any, **options: Any) -> Any:
        comm = self.rows.comm
        return comm.bcast(self.rows.checked(
            "projected eigenproblem", lambda: f(*args, **options) if comm.rank == 0 else None))

    def norms(self, X: np.ndarray) -> np.ndarray:
        return self.rows.column_norms(X)

    def peak(self, X: np.ndarray, axis: Optional[int] = None) -> Any:
        return self.rows.max(component_maximum(X, axis=axis))


def _function(f: Any, name: str, A: RowMatrix, dtype: type = np.float64) -> Any:
    """``f`` of local rows. All processes raise if it fails or is not finite on one."""
    rows = A.layout
    return (lambda x: rows.checked(name, _invoke, f, x, rows.nloc, np.dtype(dtype))
            ) if callable(f) else f


def _solver(bsolve: Any) -> Any:
    # There is no distributed factorization.
    return "poly" if bsolve is None or isinstance(bsolve, str) and bsolve == "lu" else bsolve


class RowPencil(_Rows, OperatorPencil):
    def __init__(self, A: RowMatrix, M: Optional[RowMatrix] = None, *, bsolve: Any = None,
                 bsqrt: Any = None, tol: float = 1e-12, cap: int = 500, rng: Any = None,
                 seed: int = 0):
        self.rows = A.layout
        super().__init__(A, M, bsolve=_function(_solver(bsolve), "bsolve", A),
                         bsqrt=_function(bsqrt, "bsqrt", A), poly_tol=tol, poly_deg=cap, rng=rng)


class HermitianRowPencil(_Rows, HermitianPencil):
    def __init__(self, A: RowMatrix, M: Optional[RowMatrix] = None, *, bsolve: Any = None,
                 bsqrt: Any = None, tol: float = 1e-12, cap: int = 500, rng: Any = None,
                 seed: int = 0):
        self.rows = A.layout
        super().__init__(A, M, bsolve=_function(_solver(bsolve), "bsolve", A, np.complex128),
                         bsqrt=_function(bsqrt, "bsqrt", A, np.complex128), tol=tol, cap=cap,
                         seed=seed)


class Groups:
    """Splits the processes of ``A`` into ``count`` groups that take the slices in turn.

    ``A`` and ``M`` become the matrices of this group, scaled to a unit diagonal of ``M`` by
    ``dscale`` if ``scale``. With one process in every group they are complete.
    """

    def __init__(self, A: RowMatrix, M: Optional[RowMatrix], count: int, scale: bool,
                 hermitian: bool):
        self.rows, self.comm, self.count = A.layout, A.layout.comm, count
        self.given, self.hermitian = (A, M), hermitian
        self.local_scale: Optional[np.ndarray] = None
        self.busy = 0.    # Seconds in the slices of this group.
        size = self.comm.size
        self.index = self.comm.rank * count // size
        if scale and M is not None and M.explicit:
            d = M.diagonal().real
            # Other diagonals cannot belong to a definite M, which the solver reports.
            if not self.rows.max(float(np.any(d <= 0.))):
                self.local_scale = d = 1. / np.sqrt(d)
                A, M = A.scaled(d), M.scaled(d)
        self.whole = A, M
        self.A, self.M, self.dscale = A, M, self.local_scale
        self.team = self.comm.Split(self.index, self.comm.rank)
        self.layout = self.rows
        if count > 1:
            self.layout = RowLayout.from_global_size(self.rows.n, self.team)
            self.A = self._take(A)
            self.M = None if M is None else self._take(M)
            if self.local_scale is not None:
                self.dscale = self.rows.allgather(self.local_scale)[self.layout.rows]

    def close(self) -> None:
        self.team.Free()

    def _take(self, A: RowMatrix) -> Any:
        """The rows of this process in its group."""
        mine = _fetch(self.rows, A.op._local_rows, np.arange(self.layout.start, self.layout.stop))
        return mine if self.count == self.comm.size else RowMatrix(
            DistributedMatrix(mine, self.layout))

    def share(self, items: Iterable[Any], f: Callable) -> List[Any]:
        """``f`` of each item, each found by one group. All groups get all results."""
        mine: List[Any] = []
        error = None
        try:
            mine = [(i, f(x)) for i, x in enumerate(items) if i % self.count == self.index]
        except Exception as exc:
            error = exc
        parts = allgather(self.comm, (mine if self.team.rank == 0 else [], error))
        for _, e in parts:
            if e is not None:
                raise e
        return [r for _, r in sorted((t for part, _ in parts for t in part), key=lambda t: t[0])]

    def solve(self, tasks: Sequence[Any], f: Callable, dtype: Any
              ) -> Tuple[List[Any], List[np.ndarray], List[float]]:
        """``f`` of each slice: its record, the rows of ``A`` of its vectors, and its limit."""
        vectors = {}

        def run(task: Any) -> Any:
            start = time.perf_counter()
            rec, Y, used = f(*task)
            self.busy += time.perf_counter() - start
            vectors[task[0]] = Y
            return rec, used

        found = self.share(tasks, run)
        records, limits = [r for r, _ in found], [u for _, u in found]
        if self.count == 1:
            return records, [vectors[t[0]] for t in tasks], limits
        first, last, ends = self.layout.start, self.layout.stop, self.rows.offsets
        # Each process sends the rows it has to their owners. They arrive in the order of the
        # processes, and so of the rows, since each group has all rows.
        send = [[(i, Y[max(lo - first, 0):max(min(hi, last) - first, 0)])
                 for i, Y in vectors.items()] for lo, hi in zip(ends[:-1], ends[1:])]
        pieces: dict = {t[0]: [] for t in tasks}
        for part in alltoall(private_comm(self.comm), send):
            for i, Y in part:
                pieces[i].append(Y)
        vecs = [np.vstack(pieces[t[0]]).astype(dtype, copy=False) for t in tasks]
        return records, vecs, limits

    def products(self, solver: Pencil, merger: Pencil) -> np.ndarray:
        """Products and solves of all groups."""
        counts = np.array([solver.matvecs, solver.solves])
        if self.count > 1:
            counts = self.comm.allreduce(counts if self.team.rank == 0 else 0 * counts)
        if merger is not solver:
            counts = counts + [merger.matvecs, merger.solves]
        return counts

    def merger(self, pencil: Pencil) -> Pencil:
        """A pencil over all processes, which merges the slices."""
        if self.count == 1:
            return pencil
        A, M = self.whole
        # Nothing is solved any more.
        whole = A.pencil(self.hermitian)(A, M, bsolve=None if M is None else np.negative)
        if self.local_scale is not None:
            whole.residual_scale = 1. / self.local_scale
        return whole
