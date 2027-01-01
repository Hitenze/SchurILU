"""Contiguous row ownership, collective checks and MPI buffer operations."""

from __future__ import annotations

import pickle
import threading
from dataclasses import dataclass
from itertools import accumulate
from math import prod, sqrt
from typing import Any, Callable, Optional, Sequence, Tuple, TypeVar, cast

import numpy as np

from schurilu._params import check_int

from ._messages import row_type

_T = TypeVar("_T")


def _mpi():
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise ImportError("schurilu.distributed requires MPI and 'pip install schurilu[distributed]'") from exc
    return MPI


def _comm(comm):
    MPI = _mpi()
    if comm is None:
        return MPI.COMM_WORLD
    if not isinstance(comm, MPI.Comm):
        raise TypeError("comm must be an mpi4py communicator")
    if comm == MPI.COMM_NULL or comm.Is_inter():
        raise ValueError("comm must be a valid MPI intracommunicator")
    return comm


class _Nested(threading.local):
    """How many checked steps of each communicator this process is inside of.

    Also the number of checks so far, which tells whether a function communicates.
    """

    def __init__(self):
        self.levels: dict[int, int] = {}
        self.checks = 0


_nested = _Nested()


def _agreed(error: Any):
    """Mark an exception that every rank raises. No frame of its traceback may hold it."""
    error._agreed = True
    return error


def _agree(comm, error, stage, value=None):
    """Raise a failure of any rank everywhere, or return the values of all ranks."""
    # Exchange strings, never arbitrary exception objects. A rank can fail
    # during validation while its peers are about to enter a buffer collective.
    failure = None
    if error is not None:
        try:
            text = str(error)
        except Exception:
            text = "no readable message"
        failure = type(error).__name__, text, getattr(error, "_agreed", False)
    _nested.checks += 1
    level = _nested.levels.get(comm.py2f(), 0)
    status = stage, level, failure, value if error is None else None
    while True:
        statuses: Any = comm.allgather(status) if comm.size > 1 else [status]
        for s in statuses:
            if s[0] != stage or s[1] != level or s[2] is not None:
                break
        else:
            return [s[3] for s in statuses]
        # A rank that leaves a user's function early meets the others in a check inside of it.
        # They raise there and come back to this step, so wait for them.
        if all(s[1] <= level for s in statuses):
            break
    failures: Any = [(s[2][2], rank, s[0], *s[2][:2]) for rank, s in enumerate(statuses) if s[2]]
    if not failures:
        raise _agreed(ValueError("different collective stages across ranks"))
    # Name the first cause instead of the ranks that it was passed to.
    agreed, rank, where, name, text = min(failures)
    kind = {"ValueError": ValueError, "TypeError": TypeError,
            "OverflowError": OverflowError, "IndexError": IndexError,
            "FloatingPointError": FloatingPointError, "MemoryError": MemoryError,
            "LinAlgError": np.linalg.LinAlgError, "ImportError": ImportError,
            "NotImplementedError": NotImplementedError}.get(name, RuntimeError)
    # An inner check has named the step and the rank already.
    message = text if agreed else f"{where} failed on rank {rank} ({name}): {text}"
    raise _agreed(kind(message)) from error


def attempted(comm, func, *args, **kwargs):
    """Return func() and None, or None and its exception.

    `_agree` then knows that peers can still be in a check inside of func.
    """
    key = comm.py2f()
    level = _nested.levels.get(key, 0)
    _nested.levels[key] = level + 1
    try:
        return func(*args, **kwargs), None
    except Exception as exc:
        return None, exc
    finally:
        _nested.levels[key] = level


def _checked(comm, stage: str, func: Callable[..., _T], *args, **kwargs) -> _T:
    result, error = attempted(comm, func, *args, **kwargs)
    try:
        _agree(comm, error, stage)
    finally:
        del error    # its traceback refers to this frame
    return cast(_T, result)


def _gathered(comm, stage, func, *args):
    """Like `_checked` for a function that also returns plain data. Return its result and
    the data of all ranks."""
    result, error = attempted(comm, func, *args)
    try:
        return result and result[0], _agree(comm, error, stage, result and result[1])
    finally:
        del error


def _checked_same(comm, stage, func, *args):
    """Like `_checked` for a function that also returns plain metadata, which
    must agree across ranks. One exchange serves both checks."""
    result, metadata = _gathered(comm, stage, func, *args)
    if any(m != metadata[comm.rank] for m in metadata):
        raise ValueError(f"{stage} metadata must be the same on all ranks")
    return result


def _identical(a, b) -> bool:
    """Whether plain data have the same types and values. NaN equals NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_identical, a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_identical(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and _identical(a.tolist(), b.tolist())
    try:
        return bool(a == b or (a != a and b != b))
    except Exception:    # objects with arrays inside have no single truth value
        return False


def _same(comm, value: Any, name: str):
    if comm.size > 1:
        # Compare small metadata even when it contains arrays. Serializing it
        # before the collective makes a local serialization failure recoverable.
        packed = _checked(comm, name, pickle.dumps, value, 4)
        first, *others = dict.fromkeys(comm.allgather(packed))

        # The bytes also depend on object identity and on the order of a dict.
        def same():
            value = pickle.loads(first)
            return all(_identical(value, pickle.loads(v)) for v in others)
        if others and not _checked(comm, name, same):
            raise ValueError(f"{name} must be the same on all ranks")


def _buffer(x: Any, n: Optional[int] = None) -> np.ndarray:
    # A function computes the array here, where a failure is raised on all ranks. An array can
    # be callable too, such as np.poly1d.
    if callable(x) and not (hasattr(x, "__array__") or hasattr(x, "__getitem__")):
        x = x()
    a = np.asarray(x)
    if n is not None and (a.ndim not in (1, 2) or a.shape[0] != n):
        raise ValueError(f"expected a ({n},) vector or ({n}, k) block, got {a.shape}")
    if not a.dtype.isnative or a.dtype.char not in "?bBhHiIlLqQfdFD":
        raise TypeError(f"unsupported MPI array dtype {a.dtype}")
    return a if a.flags.c_contiguous else np.ascontiguousarray(a)


@dataclass(frozen=True, eq=False, init=False)
class RowLayout:
    """Contiguous, possibly empty row blocks on a borrowed MPI communicator.

    Construct collectively with `from_global_size`, `from_local_size` or
    an explicit sequence of `counts` identical across ranks. `size` counts
    processes, `n` counts global rows and `nloc` counts the local rows.
    The communicator defaults to MPI.COMM_WORLD and remains caller-owned.
    """

    comm: Any
    counts: Tuple[int, ...]
    offsets: Tuple[int, ...]

    def __init__(self, counts: Sequence[int], comm: Any = None):
        comm = _comm(comm)

        def checked_counts():
            values = tuple(check_int(n, "row count") for n in counts)
            if len(values) != comm.size:
                raise ValueError("expected one row count per process")
            if sum(values) > np.iinfo(np.intp).max:
                raise OverflowError("global row count exceeds the platform index range")
            return values

        values = _checked(comm, "row counts", checked_counts)
        _same(comm, values, "row counts")
        object.__setattr__(self, "comm", comm)
        object.__setattr__(self, "counts", values)
        object.__setattr__(self, "offsets", (0, *accumulate(values)))

    @classmethod
    def from_local_size(cls, n_local: int, comm: Any = None) -> RowLayout:
        """Each rank supplies its own nonnegative length."""
        comm = _comm(comm)
        n = _checked(comm, "local size", check_int, n_local, "n_local")
        return cls(comm.allgather(n), comm)

    @classmethod
    def from_global_size(cls, n: int, comm: Any = None) -> RowLayout:
        """Split at floor(n * rank / size), as in the MPI EVSL row layout."""
        comm = _comm(comm)
        n = _checked(comm, "global size", check_int, n, "n")
        p = comm.size
        return cls([(r + 1) * n // p - r * n // p for r in range(p)], comm)

    @property
    def rank(self) -> int:
        return self.comm.rank

    @property
    def size(self) -> int:
        return self.comm.size

    @property
    def n(self) -> int:
        return self.offsets[-1]

    @property
    def nloc(self) -> int:
        return self.counts[self.rank]

    @property
    def start(self) -> int:
        return self.offsets[self.rank]

    @property
    def stop(self) -> int:
        return self.offsets[self.rank + 1]

    @property
    def rows(self) -> slice:
        return slice(self.start, self.stop)

    def compatible(self, other: Any) -> bool:
        """Whether ownership and the MPI communication context coincide."""
        return (isinstance(other, RowLayout) and self.comm == other.comm
                and self.counts == other.counts)

    def agree(self, error: Optional[BaseException], stage: str = "local work") -> None:
        """Raise on all ranks if any supplied a local exception."""
        _agree(self.comm, error, stage)

    def checked(self, stage: str, func: Callable[..., _T], *args, **kwargs) -> _T:
        """Do local work and propagate failures before the next collective.

        A callback performing its own communication must itself arrange for
        every rank to enter that communication in the same order.
        """
        return _checked(self.comm, stage, func, *args, **kwargs)

    def require_same(self, value: Any, name: str = "options") -> None:
        """Collectively check exact agreement of small serializable metadata."""
        _same(self.comm, value, name)

    def local(self, x: Any) -> np.ndarray:
        """Copy this process's rows of a complete vector or block, locally."""
        return _buffer(x, self.n)[self.rows].copy()

    def random(self, seed: int = 0, columns: Optional[int] = None) -> np.ndarray:
        """Local rows of a global PCG64 uniform vector or block, without communication."""
        seed = check_int(seed, "seed")
        k = 1 if columns is None else check_int(columns, "columns")
        rng = np.random.Generator(np.random.PCG64(seed).advance(self.start * k))
        return rng.random(self.nloc if columns is None else (self.nloc, k))

    def _root(self, root):
        r = self.checked("root", check_int, root, "root")
        self.require_same(r, "root")
        if r >= self.size:
            raise ValueError("root must be a rank in the communicator")
        return r

    def _allgather_rows(self, a, out):
        """Fill `out` with the C-contiguous rows `a` of all ranks, without checks."""
        if out.size:
            with row_type(out[0].size, out.itemsize) as kind:
                self.comm.Allgatherv([a, self.nloc, kind],
                                     [out, (self.counts, self.offsets[:-1]), kind])

    def _gather(self, x, root):
        def prepare():
            a = _buffer(x, self.nloc)
            tail = a.shape[1:]
            out = np.empty((self.n,) + tail, a.dtype) if root is None or self.rank == root else None
            # Different layouts can share a communicator and a global size.
            # Exchange one count per rank to keep metadata linear in group size.
            metadata = root, tail, a.dtype.str
            return (a, out, metadata), (self.nloc, metadata)

        (a, out, metadata), reports = _gathered(self.comm, "gather rows", prepare)
        # A rank can hold another partition without a change of its own size.
        # Then only some ranks see a difference, so agree on the outcome.
        same = all(report == (n, metadata) for n, report in zip(self.counts, reports))
        self.agree(None if same else ValueError("gather metadata must be the same on all ranks"),
                   "gather rows")
        if root is None:
            self._allgather_rows(a, out)
        elif self.n and all(a.shape[1:]):
            with row_type(prod(a.shape[1:]), a.itemsize) as kind:
                rows = None if out is None else [out, (self.counts, self.offsets[:-1]), kind]
                self.comm.Gatherv([a, self.nloc, kind], rows, root=root)
        return out

    def gather(self, x: Any, root: int = 0) -> Optional[np.ndarray]:
        """Collect local rows on one rank. Other ranks return None."""
        return self._gather(x, self._root(root))

    def allgather(self, x: Any) -> np.ndarray:
        """Collect local rows on every rank."""
        return self._gather(x, None)

    def scatter(self, x: Any, root: int = 0) -> np.ndarray:
        """Distribute a vector or block held on root. Other ranks may pass None."""
        root = self._root(root)
        a = self.checked("scatter rows", lambda: _buffer(x, self.n) if self.rank == root else None)
        metadata = None if a is None else (self.counts, a.shape[1:], a.dtype.str)
        counts, tail, dtype = self.comm.bcast(metadata, root=root)

        def prepare():
            if counts != self.counts:
                raise ValueError("scatter row counts must be the same on all ranks")
            return np.empty((self.nloc,) + tail, dtype)

        out = self.checked("scatter allocation", prepare)
        if self.n and all(tail):
            with row_type(prod(tail), out.itemsize) as kind:
                rows = None if a is None else [a, (self.counts, self.offsets[:-1]), kind]
                self.comm.Scatterv(rows, [out, self.nloc, kind], root=root)
        return out

    def _reduce(self, x, op, name, operand_shapes=None):
        a = self.checked(name, _buffer, x)
        # Norms and Gram products can hide incompatible column dimensions
        # behind identical result shapes. Check both in the same exchange.
        self.require_same((a.shape, a.dtype.str, operand_shapes), name)
        dtype = a.dtype
        if name == "max" and dtype.kind == "c":
            raise TypeError("max requires real inputs")

        # The caller can go on to another collective. A rank that ran out of memory after
        # this one would leave the others waiting there, so nothing is allocated then.
        def buffers(a):
            marks = None
            if name != "max":
                a = np.asarray(np.sum(a, axis=()))    # in the dtype of np.sum
            elif dtype.kind == "b":
                a = a.astype(np.uint8)
            elif dtype.kind == "f":
                # MPI leaves the maximum with a NaN undefined.
                nan = np.isnan(a)
                a = np.stack([np.where(nan, -np.inf, a).astype(dtype), nan])
                marks = np.empty(nan.shape, bool), np.zeros((), dtype), np.array(np.nan, dtype)
            return a, np.empty_like(a), marks
        a, out, marks = self.checked("reduction allocation", buffers, a)
        self.comm.Allreduce(a, out, op=op)
        if marks is not None:
            nan, zero, value = marks
            np.greater(out[1, ...], zero, out=nan)
            out = out[0, ...]
            np.copyto(out, value, where=nan)
        elif name == "max":
            out = out.view(dtype)
        return out[()] if out.ndim == 0 else out

    def sum(self, x: Any) -> Any:
        """Sum a scalar or identically shaped array across ranks.

        Integers and booleans are summed as in np.sum, small ones in 64 bits.
        """
        return self._reduce(x, _mpi().SUM, "sum")

    def max(self, x: Any) -> Any:
        """Elementwise maximum of a real scalar or array across ranks.

        The dtype is kept. NaN on any rank gives NaN, as in np.max.
        """
        return self._reduce(x, _mpi().MAX, "max")

    def dot(self, x: Any, y: Any) -> Any:
        """Hermitian inner product or Gram matrix of distributed columns."""
        def local_product():
            a, b = _buffer(x, self.nloc), _buffer(y, self.nloc)
            dtype = np.result_type(a, b, np.float64)
            value = a.astype(dtype, copy=False).conj().T @ b.astype(dtype, copy=False)
            return value, (a.shape[1:], b.shape[1:])
        value, shapes = self.checked("local dot", local_product)
        return self._reduce(value, _mpi().SUM, "dot", shapes)

    def _norms(self, x, columns):
        def components():
            a = _buffer(x, self.nloc)
            if columns and a.ndim != 2:
                raise ValueError("expected a matrix for column_norms")
            real = a.real.astype(np.float64, copy=False)
            imag = a.imag.astype(np.float64, copy=False) if a.dtype.kind == "c" else None
            if not np.isfinite(a).all():
                raise ValueError("norm argument must be finite")
            top = np.max(np.abs(real), axis=axis, initial=0.)
            if imag is not None:
                top = np.maximum(top, np.max(np.abs(imag), axis=axis, initial=0.))
            return real, imag, top

        def squares():
            # Tiny components can round to zero on just one rank. Each nonzero
            # norm already has a scaled component of magnitude one globally.
            safe = np.where(scale > 0, scale, 1.)
            with np.errstate(all="ignore"):
                q = np.sum(np.square(real / safe), axis=axis)
                if imag is not None:
                    q += np.sum(np.square(imag / safe), axis=axis)
            return q

        axis = 0 if columns else None
        real, imag, top = self.checked("norm argument", components)
        scale = self._reduce(top, _mpi().MAX, "max", real.shape[1:])
        q = self.sum(squares)
        if not columns:
            return scale * sqrt(q)
        np.sqrt(q, out=q)
        q *= scale
        return q

    def norm(self, x: Any) -> float:
        """Scaled Euclidean vector norm, or Frobenius norm for a block."""
        return float(self._norms(x, False))

    def column_norms(self, x: Any) -> np.ndarray:
        """Scaled Euclidean norm of each column of a block."""
        return self._norms(x, True)
