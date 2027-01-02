"""Sampling plans for replicated operators or a single row-distributed operator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse

import schurilu
from schurilu._operators import belongs, block_product, on_columns, own_action, takes_blocks
from schurilu._params import check_int
from schurilu.krylov._vectors import require_serial
from schurilu.krylov.planczos import _check_entries, _check_hermitian, _rounding_error


def _stderr(samples, random=True):
    """Standard error of the mean over the probes, NaN where it is not known."""
    if not random or len(samples) < 2:
        return np.full(samples.shape[1:], np.nan)
    return samples.std(axis=0, ddof=1)/np.sqrt(len(samples))


@dataclass(frozen=True)
class TraceEstimate:
    """Estimates in global probe order. The offset is included in each sample.

    `tail` holds what the second half of the Lanczos steps added to each sample.
    """

    samples: np.ndarray
    steps: np.ndarray
    seed: Optional[int]
    probe_ids: np.ndarray
    probe_kind: str
    offset: float
    tail: np.ndarray

    @property
    def value(self) -> float:
        return float(self.samples.mean())

    @property
    def stderr(self) -> float:
        """Sampling error only, NaN for user probes or fewer than two draws."""
        return float(_stderr(self.samples, self.seed is not None))

    @property
    def truncation(self) -> float:
        """How much the value changed over the second half of the Lanczos steps.

        Far below the wanted accuracy, the number of steps is large enough. Infinite for a
        single step, which has no second half.
        """
        return abs(float(self.tail.mean()))


def _real(x, what):
    v = np.asarray(x)
    if v.ndim or v.dtype.kind not in "fiu" or not np.isfinite(v):
        raise ValueError(f"{what} must be a finite real scalar")
    return float(v)


def _validate(value, shape, dtype):
    array = np.asarray(value)
    if (array.shape != shape or array.dtype.kind not in "fiuc"
            or not np.can_cast(array.dtype, dtype, casting="same_kind")
            or not np.isfinite(array).all()):
        raise ValueError("expected a finite product with compatible shape and dtype")
    return np.array(array, dtype=dtype, copy=True)


class _Probes:
    """Generate independent probes without advancing through remote rows."""

    def __init__(self, A, probes, seed, start, probe_comm, P=None, symmetric=True):
        self.rows = getattr(A, "layout", None)
        if self.rows is not None and not isinstance(self.rows, schurilu.distributed.RowLayout):
            raise TypeError("expected a NumPy or SciPy matrix, or an operator with a RowLayout")
        self.group = self.rows.comm if self.rows is not None else (
            None if probe_comm is None else schurilu.distributed._layout._comm(probe_comm))
        self.explicit: Any = None
        # A float64 matrix can hold entries that were computed in float32.
        limit = np.sqrt(np.finfo(np.float32).eps)

        def setup():
            if self.rows is not None and probe_comm is not None:
                raise ValueError("probe_comm requires replicated operators")
            shape: Any = getattr(A, "shape", ())
            if len(shape) != 2 or shape[0] != shape[1] or not shape[0]:
                raise ValueError("A must be a nonempty square operator")
            self.n = check_int(shape[0], "n", 1)
            dtype = np.dtype(getattr(A, "dtype", float))
            if dtype.kind not in "fciu":
                raise TypeError("expected a numeric operator")
            _check_hermitian(A, P, dtype)
            _check_entries(A, "A", limit, symmetric)
            if self.rows is None:
                require_serial("give the distributed matrix itself", A=A, P=P)
            self.begin, self.end = 0, self.n
            if self.rows is not None:
                if (self.rows.n != self.n or
                        not self.rows.compatible(getattr(A, "column_layout", self.rows))):
                    raise ValueError("A must have matching row and column layouts")
                self.begin, self.end = self.rows.start, self.rows.stop
            self.nloc = self.end - self.begin
            if P is not None:
                size: Any = getattr(P, "shape", shape)
                # P of a distributed solve can act on the rows of this process alone.
                local = self.rows is not None and getattr(P, "layout", None) is None
                if size != shape and not (local and size == (self.nloc, self.nloc)):
                    raise ValueError("P must match A")
                if self.rows is None:
                    if getattr(P, "layout", None) is not None:
                        raise ValueError("P must be local")
                elif not local and not self.rows.compatible(P.layout):
                    raise ValueError("P must use the same layout as A")
                dtype = np.result_type(dtype, getattr(P, "dtype", dtype))
            self.seed = check_int(seed, "seed")
            self.start = check_int(start, "probe_start")
            if isinstance(probes, str):
                if probes != "basis":
                    raise ValueError("use an integer, a probe matrix or 'basis'")
                self.kind, self.count = "basis", self.n
            elif np.ndim(probes) == 0:
                self.kind, self.count = "random", check_int(probes, "probes", 1)
            else:
                x = np.asarray(probes)
                if (x.ndim != 2 or x.shape[0] != self.nloc or x.shape[1] < 1 or
                        x.dtype.kind not in "fiuc" or not np.isfinite(x).all()):
                    raise ValueError("probes must have finite local rows and at least one column")
                self.kind, self.count, self.explicit = "explicit", x.shape[1], x
                dtype = np.result_type(dtype, x.dtype)
            if self.kind != "random" and self.start:
                raise ValueError("probe_start requires random probes")
            if self.start + self.count > np.iinfo(np.int64).max:
                raise ValueError("probe IDs exceed int64 range")
            self.dtype = np.dtype(np.result_type(dtype, np.float32))
            if self.dtype.char not in "fdFD":
                raise TypeError("expected single or double precision")
            return (self.n, self.kind, self.count, self.seed, self.start, self.dtype.str, P is None)

        self.same(self.all("sampling options", setup), "sampling options")
        if self.rows is not None:
            schurilu.distributed._statistics._check_row_entries(A, "A", limit, symmetric)
        self.workers = probe_comm

    def all(self, stage, fn, *args):
        if self.group is None:
            return fn(*args)
        return schurilu.distributed._layout._checked(self.group, stage, fn, *args)

    def same(self, value, name):
        if self.group is not None:
            schurilu.distributed._layout._same(self.group, value, name)

    def local(self, stage, fn, *args):
        if self.rows is None:
            return fn(*args)
        return self.rows.checked(stage, fn, *args)

    def product(self, D, V, dtype):
        """D V for an operator, a callback on columns or an object that only has @."""
        whole = callable(getattr(D, "__matmul__", None))
        if self.rows is None or not whole:
            array = isinstance(D, np.ndarray) or issparse(D)
            if array or whole and own_action(D, False, blocks=True):
                return _validate(D @ V.copy(), V.shape, dtype)
            return self.local("operator product", on_columns(D, self.nloc, dtype, False), V)
        # A distributed product communicates, so the copies around it are separate steps.
        x = self.local("operator input", np.array, V)

        def apply():
            if getattr(D, "matvec", None) is None or not belongs(D, "matvec", "__matmul__"):
                single, block = D.__matmul__, D.__matmul__ if takes_blocks(D, False) else None
            else:
                single, block = D.matvec, block_product(D)
            # An operator can return the same array each time.
            return (np.column_stack([np.array(single(v.copy())) for v in x.T]) if block is None
                    else block(x))
        out = self.local("operator product", apply)
        return self.local("operator output", _validate, out, V.shape, dtype)

    def vector(self, i):
        if self.kind == "explicit":
            return np.array(self.explicit[:, i], dtype=self.dtype, copy=True)
        if self.kind == "basis":
            v = np.zeros(self.nloc, dtype=self.dtype)
            if self.begin <= i < self.end:
                v[i - self.begin] = np.sqrt(self.n)
            return v
        key = self.start + i
        seq = np.random.SeedSequence(self.seed, spawn_key=(key >> 32, key & 0xffffffff))
        # One PCG64 word per global row, independent of the requested dtype.
        bits = np.random.PCG64(seq).advance(self.begin)
        u = np.random.Generator(bits).random(self.nloc)
        if self.dtype.kind == "c":
            return np.array([1., -1., 1j, -1j], dtype=self.dtype)[(u*4).astype(np.intp)]
        return np.where(u < .5, -1., 1.).astype(self.dtype, copy=False)

    def dot(self, x, y):
        if self.rows is not None:
            return self.rows.dot(x, y)
        dt = np.result_type(x, y, np.float64)
        return x.astype(dt, copy=False).conj().T @ y.astype(dt, copy=False)

    def forms(self, apply, X, Y, name):
        """The real forms x* y of the columns of X and Y = apply(X)."""
        dtype = np.result_type(Y, np.float64)
        v = self.local("quadratic forms", lambda: np.einsum("ij,ij->j", X.conj(), Y, dtype=dtype))
        if self.rows is not None:
            v = self.rows.sum(v)
        if not np.isfinite(v).all():
            raise FloatingPointError(f"products with {name} are not finite")
        # The local parts of a Hermitian form can be complex. Near the null space the whole form
        # can be too, from rounding errors.
        if np.any(v.imag):
            size, imag = self.column_norms(X), np.abs(v.imag)
            for j in np.flatnonzero(imag > .05*size*self.column_norms(Y)):
                if not imag[j] <= 10.*size[j]*self.rounding_error(apply, X[:, j]):
                    raise ValueError(f"{name} must be Hermitian")
        return v.real

    def rounding_error(self, apply, x):
        def product(v):
            return apply(v[:, None])[:, 0]
        if self.rows is None:
            return _rounding_error(product, x)
        return schurilu.distributed._statistics._rounding_error(self.rows, product, x)

    def column_norms(self, X):
        if self.rows is not None:
            return self.rows.column_norms(X)
        wide = np.result_type(X, np.float64)
        return np.array([norm(column.astype(wide, copy=False)) for column in X.T])

    def map_batches(self, width, evaluate):
        """Map independent batches. Communicate only the scalar observations."""
        rank, size = (0, 1) if self.workers is None else (self.workers.rank, self.workers.size)
        width = min(width, -(-self.count // size))    # no process is left without probes

        def work():
            result: list[Any] = []
            for first in range(rank*width, self.count, width*size):
                ids = list(range(first, min(first + width, self.count)))
                block = self.local("draw probes",
                                   lambda: np.column_stack([self.vector(i) for i in ids]))
                vals = self.local("evaluate probes", evaluate, block, ids)
                if len(ids) != len(vals):
                    raise RuntimeError("incomplete probe batch")
                result.extend(zip(ids, vals))
            return result
        output = self.all("probe batch", work)
        if self.workers is not None:
            output = [item for part in self.workers.allgather(output) for item in part]
        return [v for _, v in sorted(output)]

    def result(self, samples, steps, offset=0., tail=None):
        values = np.asarray(samples, dtype=float)
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite probe estimate")
        return TraceEstimate(values, np.asarray(steps, dtype=np.int64),
                             self.seed if self.kind == "random" else None,
                             np.arange(self.count, dtype=np.int64) + self.start, self.kind, offset,
                             np.asarray([0.]*len(values) if tail is None else tail, dtype=float))
