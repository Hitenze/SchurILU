"""Block Jacobi and restricted additive Schwarz with any local factorization."""

from __future__ import annotations

from typing import Any, Callable, List, Tuple

import numpy as np
import scipy.sparse as sp

from schurilu._params import check_int

from ._halo import Halo
from ._layout import RowLayout, _checked_same, _mpi
from ._local import Host, arrays_of, factor, row_bytes
from ._messages import alltoall
from ._operator import as_row_operator


class _Exchange:
    """Copy selected rows of other ranks, on the private communicator of the library."""

    def __init__(self, layout: RowLayout, wanted: np.ndarray, arrays: Host = Host()):
        # wanted holds sorted global row numbers, none of them local.
        self.arrays = arrays
        self.halo = Halo(layout, wanted, arrays.device, arrays.gpu_aware)

    def renumber(self, position: np.ndarray) -> None:
        """Send row position[i] in place of the local row i."""
        halo = self.halo
        halo.positions = position[halo.positions]
        if halo.index is not None:
            halo.index = halo._to_device(halo.positions)

    def __call__(self, x: Any, width: int) -> Any:
        """The wanted rows of x, whose rows have `width` bytes on every process.

        A process that failed to compute x passes None and completes the
        messages of the others. An error raised here is agreed or arises after
        the messages, so the caller has to agree on it.
        """
        halo, error = self.halo, None
        if width:
            halo.reserve(width)
            if x is not None:
                try:
                    halo.pack(x)
                except Exception as exc:
                    error = exc
            _mpi().Request.Waitall(halo.start(width))
        if error is not None:
            raise error
        return None if x is None else self.arrays.ghosts(halo, x, width)


def _local_csr(A) -> Tuple[RowLayout, sp.csr_matrix, Host]:
    """The layout of A, its local rows with sorted global column numbers and its array functions."""
    op = as_row_operator(A)
    rows = getattr(op, "_local_rows", None)

    def convert():
        if rows is None:
            raise TypeError("A must hold its local rows, as RowOperator.from_local_matrix does")
        a = sp.csr_matrix(rows, copy=True)
        a.sum_duplicates()
        return a, arrays_of(op)

    a, arrays = op.layout.checked("local rows", convert)
    return op.layout, a, arrays


def _fetch(layout: RowLayout, A: sp.csr_matrix, wanted: np.ndarray) -> sp.csr_matrix:
    """Rows `wanted` of the distributed matrix, sent by their owners."""
    halo = Halo(layout, wanted)

    def pack():
        parts: List[Any] = [None] * layout.size
        for q, start, stop in halo.sends:
            a = A[halo.positions[start:stop]]
            parts[q] = np.diff(a.indptr), a.indices, a.data
        return parts

    parts = alltoall(layout.comm, layout.checked("overlap rows", pack))

    def unpack():
        found = [parts[q] for q, _, _ in halo.receives]
        if not found:
            return sp.csr_matrix((0, layout.n), dtype=A.dtype)
        count, cols, values = map(np.concatenate, zip(*found))
        ptr = np.concatenate(([0], np.cumsum(count, dtype=np.int64)))
        return sp.csr_matrix((values, cols, ptr), shape=(len(wanted), layout.n))

    return layout.checked("overlap rows", unpack)


def _overlapping_block(layout: RowLayout, A: sp.csr_matrix, overlap: int):
    """The diagonal block of the local rows and `overlap` layers around them, in global order.

    Also return the global numbers of the added rows.
    """
    new, ghosts, blocks = A, np.empty(0, np.int64), [A]
    for _ in range(overlap):
        def neighbours():
            cols = np.unique(new.indices).astype(np.int64)
            layer = np.setdiff1d(cols[(cols < layout.start) | (cols >= layout.stop)], ghosts)
            return layer, np.concatenate((ghosts, layer))

        layer, ghosts = layout.checked("overlap", neighbours)
        if not layout.sum(len(layer)):
            break
        new = _fetch(layout, A, layer)
        blocks.append(new)

    def assemble():
        order = np.argsort(ghosts)
        added = sp.vstack(blocks[1:], format="csr")[order] if len(ghosts) else A[:0]
        outer = ghosts[order]
        low = int(np.searchsorted(outer, layout.start))
        numbers = np.concatenate((outer[:low], np.arange(layout.start, layout.stop), outer[low:]))
        rows = sp.vstack((added[:low], A, added[low:]), format="csr")
        # The numbering is increasing, so the columns of a row stay sorted.
        col = np.searchsorted(numbers, rows.indices)
        keep = col < len(numbers)
        keep[keep] = numbers[col[keep]] == rows.indices[keep]
        ptr = np.concatenate(([0], np.cumsum(keep, dtype=np.int64)))[rows.indptr]
        n = len(numbers)
        return sp.csr_matrix((rows.data[keep], col[keep], ptr), shape=(n, n)), outer

    return layout.checked("overlap", assemble)


class _Preconditioner:
    """Collective approximate inverse with the layout of the matrix."""

    accepts_blocks = True

    def __init__(self, layout: RowLayout, local: Any, dtype: Any, arrays: Host):
        self.layout, self._arrays = layout, arrays
        self.shape = (layout.n, layout.n)
        found = layout.comm.allgather(None if local is None else local.dtype)
        self.dtype = np.result_type(*[t for t in found if t is not None] or [dtype])
        self._local = local

    def _declare_symmetry(self):
        """Pass on what the local solver declares. PCG rejects a nonsymmetric one."""
        for name in ("is_symmetric", "is_hermitian"):
            if hasattr(self.local, name):
                setattr(self, name, getattr(self.local, name))

    @property
    def local(self) -> Any:
        """Factors of this process, or None without local rows."""
        return None if self._local is None else self._local.solver

    def _input(self, b):
        a = self._arrays.vector(b, self.layout.nloc)
        dtype = np.result_type(self._arrays.dtype(a), self.dtype)
        if dtype.char not in "fdFD":
            raise TypeError(f"unsupported dtype {dtype}")
        return (self._arrays.cast(a, dtype), dtype), (tuple(a.shape[1:]), dtype.str)

    def _apply(self, b):
        raise NotImplementedError

    def solve(self, b: Any) -> Any:
        """Apply to local rows (n,) or (n, k). The result has the kind of b."""
        return self._arrays.wrap(self._apply(b), b)

    __call__ = solve


class BlockJacobi(_Preconditioner):
    """Solve with the factors of the diagonal block of each process."""

    def __init__(self, layout: RowLayout, local: Any, dtype: Any, arrays: Host):
        super().__init__(layout, local, dtype, arrays)
        self._declare_symmetry()

    def _apply(self, b):
        def work():
            (a, dtype), metadata = self._input(b)
            return a if self._local is None else self._local(a, dtype), metadata

        return _checked_same(self.layout.comm, "block Jacobi solve", work)


class RAS(_Preconditioner):
    """Solve on overlapping blocks and keep the rows that each process owns."""

    def __init__(self, layout: RowLayout, local: Any, dtype: Any, arrays: Host,
                 ghosts: np.ndarray, overlap: int):
        super().__init__(layout, local, dtype, arrays)
        self.overlap = overlap
        if overlap:
            self.is_symmetric = self.is_hermitian = False    # rejected by PCG
        else:
            self._declare_symmetry()
        self._low = int(np.searchsorted(ghosts, layout.start))
        self._exchange = _Exchange(layout, ghosts, arrays)

    def _apply(self, b):
        rows, low = self.layout, self._low

        def prepare():
            (a, dtype), metadata = self._input(b)
            return (a, dtype, row_bytes(a, dtype)), metadata

        # From here on every process has to reach the messages.
        a, dtype, width = _checked_same(rows.comm, "RAS input", prepare)
        g: Any = None
        error = None
        try:
            g = self._exchange(a, width)
        except Exception as exc:
            error = exc

        def work():
            if error is not None:
                raise error
            if self._local is None:
                return a
            x = self._local(self._arrays.concatenate((g[:low], a, g[low:])), dtype)
            return self._arrays.copy(x[low:low + rows.nloc])

        return rows.checked("RAS solve", work)


def _build(A, method, overlap, options):
    layout, rows, arrays = _local_csr(A)
    overlap = layout.checked("overlap", check_int, overlap, "overlap")
    layout.require_same(overlap, "overlap")
    block, ghosts = _overlapping_block(layout, rows, overlap)

    def local():
        return factor(method, arrays.matrix(block) if block.shape[0] else block, options, arrays)

    return (layout, layout.checked("local factorization", local), rows.dtype, arrays,
            ghosts, overlap)


def block_jacobi(A: Any, method: Callable, **options: Any) -> BlockJacobi:
    """Factor the diagonal block of each process with `method(block, **options)`.

    `method` is a factorization such as `schurilu.ilut`, or any function that
    returns an object with a `solve` method. Hermitian positive definite local
    solvers give a preconditioner for PCG.
    """
    return BlockJacobi(*_build(A, method, 0, options)[:4])


def ras(A: Any, method: Callable, *, overlap: int = 1, **options: Any) -> RAS:
    """Restricted additive Schwarz.

    Each process factors its diagonal block enlarged by `overlap` layers of
    neighbouring rows with `method(block, **options)` and keeps its own part
    of the local solutions. The preconditioner is nonsymmetric.
    """
    return RAS(*_build(A, method, overlap, options))
