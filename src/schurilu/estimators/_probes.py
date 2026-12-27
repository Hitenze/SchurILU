"""Sampling plans for replicated operators or a single row-distributed operator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.linalg import norm

from schurilu._params import check_int
from schurilu.distributed._layout import RowLayout, _checked, _comm, _same


def _mean(samples):
    """Average the leading axis even when the sum exceeds float64 range."""
    with np.errstate(over="ignore", invalid="ignore"):
        result = samples.mean(axis=0)
    if np.isfinite(result).all():
        return result
    peak = np.abs(samples).max(axis=0)
    scale = np.where(np.isfinite(result), 1., peak)
    return (samples/scale).mean(axis=0)*scale


def _stderr(samples):
    """Avoid overflow and underflow when squaring centered probe values."""
    exponent = np.frexp(np.abs(samples).max(axis=0))[1]
    scaled = np.ldexp(samples, -exponent)
    scaled -= scaled[0].copy()
    return np.ldexp(scaled.std(axis=0, ddof=1)/np.sqrt(len(samples)), exponent)


@dataclass(frozen=True)
class TraceEstimate:
    """Estimates in global probe order. The offset is included in each sample."""

    samples: np.ndarray
    steps: np.ndarray
    seed: Optional[int]
    probe_ids: np.ndarray
    probe_kind: str
    offset: float

    @property
    def value(self) -> float:
        return float(_mean(self.samples))

    @property
    def stderr(self) -> Optional[float]:
        """Sampling error only. Unknown for user probes or fewer than two draws."""
        if self.seed is None or self.samples.size < 2:
            return None
        return float(_stderr(self.samples))


def _real(x, what):
    v = np.asarray(x)
    if v.ndim or v.dtype.kind not in "fiu" or not np.isfinite(v):
        raise ValueError(f"{what} must be a finite real scalar")
    return float(v)


class _Probes:
    """Generate independent probes without advancing through remote rows."""

    def __init__(self, A, probes, seed, start, probe_comm, P=None):
        self.rows = getattr(A, "layout", None)
        if self.rows is not None and not isinstance(self.rows, RowLayout):
            raise TypeError("expected an operator with a RowLayout")
        self.group = self.rows.comm if self.rows is not None else (
            None if probe_comm is None else _comm(probe_comm))
        self.explicit: Any = None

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
            flags = ("is_hermitian",) if dtype.kind == "c" else ("is_hermitian", "is_symmetric")
            for flag in flags:
                declared = getattr(A, flag, None)
                if declared is not None and not declared:
                    raise ValueError("expected a Hermitian operator")
            self.begin, self.end = 0, self.n
            if self.rows is not None:
                if (self.rows.n != self.n or
                        not self.rows.compatible(getattr(A, "column_layout", self.rows))):
                    raise ValueError("A must have matching row and column layouts")
                self.begin, self.end = self.rows.start, self.rows.stop
            self.nloc = self.end - self.begin
            if P is not None:
                if getattr(P, "shape", shape) != shape:
                    raise ValueError("P must match A")
                if self.rows is None:
                    if getattr(P, "layout", None) is not None:
                        raise ValueError("P must be local")
                elif not self.rows.compatible(getattr(P, "layout", self.rows)):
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
        self.workers = probe_comm

    def all(self, stage, fn, *args):
        if self.group is None:
            return fn(*args)
        return _checked(self.group, stage, fn, *args)

    def same(self, value, name):
        if self.group is not None:
            _same(self.group, value, name)

    def local(self, stage, fn, *args):
        if self.rows is None:
            return fn(*args)
        return self.rows.checked(stage, fn, *args)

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

    def column_norms(self, X):
        if self.rows is not None:
            return self.rows.column_norms(X)
        wide = np.result_type(X, np.float64)
        return np.array([norm(column.astype(wide, copy=False)) for column in X.T])

    def map_batches(self, width, evaluate):
        """Map independent batches. Communicate only the scalar observations."""
        rank, size = (0, 1) if self.workers is None else (self.workers.rank, self.workers.size)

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

    def result(self, samples, steps, offset=0.):
        values = np.asarray(samples, dtype=float)
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite probe estimate")
        return TraceEstimate(values, np.asarray(steps, dtype=np.int64),
                             self.seed if self.kind == "random" else None,
                             np.arange(self.count, dtype=np.int64) + self.start, self.kind, offset)
