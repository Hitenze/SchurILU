"""Sparse matrices distributed by rows, with products that read neighbours only."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from schurilu.utils._helpers import ensure_csr

from ._halo import Halo, row_items
from ._layout import RowLayout, _checked_same, _comm, _mpi
from ._operator import RowOperator


def _host_rows(A):
    """CSR storage that later changes of A do not reach, in a floating-point dtype."""
    source = getattr(A, "_matrix", None)
    # The matrices of this package already own a copy.
    own = source is not None and type(A).__module__.startswith("schurilu.")
    if source is None and not sp.issparse(A) and not isinstance(A, (np.ndarray, list, tuple)):
        raise TypeError("A_local must be a sparse matrix, an array or a SpMV of the local rows")
    csr = sp.csr_matrix(ensure_csr(A if source is None else source, finite=True),
                        copy=not own)
    if csr.dtype.kind not in "biufc":
        raise TypeError("matrix must be numeric")
    return csr if csr.dtype.kind in "fc" else csr.astype(np.float64)


def _adjoint(csr):
    return csr.conj().T.tocsr()


class DistributedMatrix(RowOperator):
    """Local rows of a sparse matrix, split into own and ghost columns.

    `diag` holds the columns this rank owns and `offdiag` the others, in the
    order of the global numbers `ghosts`. Both are CSR matrices with local
    column numbers. `local` is `diag` in the form the matrix was given in,
    for example a `SpMV`. Construct collectively with `distributed.matrix`.
    """

    def __init__(self, matrix: Any, layout: RowLayout, column_layout: Optional[RowLayout] = None,
                 *, gpu_aware: bool = False):
        source = layout if column_layout is None else column_layout
        self.gpu_aware = bool(gpu_aware)

        def split():
            place = getattr(matrix, "device", None)
            # Products of a GPU matrix take tensors. Those of a CPU matrix take arrays.
            tensors = getattr(matrix, "tensors", False) or (
                place is not None and not str(place).startswith("cpu"))
            self._kind = type(matrix) if hasattr(matrix, "_matrix") else None
            rows = _host_rows(matrix)
            if rows.shape != (layout.nloc, source.n):
                raise ValueError(f"expected local rows of shape {(layout.nloc, source.n)} with "
                                 f"global column numbers, got {rows.shape}")
            own = rows[:, source.start:source.stop].tocsr()
            outside = (rows.indices < source.start) | (rows.indices >= source.stop)
            ghosts, columns = np.unique(rows.indices[outside], return_inverse=True)
            ends = np.concatenate([[0], np.cumsum(outside)])[rows.indptr]
            other = sp.csr_matrix((rows.data[outside], columns.reshape(-1), ends),
                                  shape=(layout.nloc, len(ghosts)))
            own.sort_indices()
            # Only the rows with ghost columns take part in the second product.
            boundary = np.flatnonzero(np.diff(other.indptr))
            return (rows, own, other, ghosts.astype(np.int64), boundary, other[boundary],
                    place if tensors else None)

        (rows, self.diag, self.offdiag, self.ghosts, self._boundary, coupling,
         place) = layout.checked("local matrix", split)
        forward, adjoint = self.product, self._adjoint_product
        super().__init__(layout, forward, matmat=forward, rmatvec=adjoint, rmatmat=adjoint,
                         column_layout=source, dtype=rows.dtype, device=place)
        if type(self) is DistributedMatrix:    # a subclass may override the products
            self._local_rows = rows
        self._halo = Halo(source, self.ghosts, self.device, self.gpu_aware)
        self.local, self._coupling = layout.checked(
            "local products", lambda: (self._like(self.diag), self._like(coupling)))
        if self.device is not None:
            self._boundary = layout.checked("local products", self._halo._to_device, self._boundary)
        self._reverse: Any = None
        # Bound methods stored in the object would keep it alive after its last reference.
        del self._mv, self._mm, self._rmv, self._rmm

    def _like(self, csr):
        """csr in the form of the given matrix."""
        if self._kind is None:
            return csr
        return self._kind(csr) if self.device is None else self._kind(csr, device=self.device)

    def _with_rows(self, matrix: Any) -> RowOperator:
        local = self.layout.checked("local products", self._like, matrix)
        return DistributedMatrix(local, self.layout, self.column_layout, gpu_aware=self.gpu_aware)

    @classmethod
    def from_local_matrix(cls, layout: RowLayout, matrix: Any, *,
                          column_layout: Optional[RowLayout] = None) -> RowOperator:
        """The same as `distributed.matrix` with explicit layouts."""
        return cls(matrix, layout, column_layout)

    def product(self, x: Any) -> Any:
        """The product with local rows x, without checks. For solvers.

        x needs the same dtype and width on every rank. A local failure is
        raised on that rank only, after its messages are complete, so the
        caller has to agree on it before the next collective call.
        """
        if type(self).product is not DistributedMatrix.product:
            # The override can fail on one rank before it gets here. The others meet it in
            # this step.
            self.layout.checked("product", bool)
        halo = self._halo
        width = _row_bytes(x)
        if not width:
            return self.local @ x
        halo.reserve(width)
        pending, failure = halo.send(x, width)
        try:
            if failure is not None:
                raise failure
            y = self.local @ x
        finally:
            failure = None    # the traceback of the exception refers to x
            _mpi().Request.Waitall(pending)
        if halo.nghost:
            ghost = halo.view(x, ghost=True)
            if self.device is None:
                y[self._boundary] += self._coupling @ ghost
            else:
                y.index_add_(0, self._boundary, self._coupling @ ghost.to(self.device))
        return y

    def _adjoint_product(self, y):
        halo = self._halo
        width = _row_bytes(y)
        if self._reverse is None:
            self._reverse = self.layout.checked("adjoint", lambda: tuple(
                self._like(_adjoint(a)) for a in (self.diag, self.offdiag)))
        local, coupling = self._reverse
        halo.reserve(width)

        def contributions():
            if halo.nghost:
                out = halo.view(y, ghost=True)
                if self.device is None:
                    out[...] = coupling @ y
                else:
                    out.copy_(coupling @ y)
            halo.finish_kernels()

        self.layout.checked("local adjoint", contributions)
        pending = halo.start(width, reverse=True)
        try:
            x = local @ y
        finally:
            _mpi().Request.Waitall(pending)
        if len(halo.positions):
            extra = halo.view(y, ghost=False)
            if self.device is not None:
                extra = extra.to(self.device)
            # One neighbour at a time: its rows are distinct, so the sums have a fixed order.
            for _, a, b in halo.sends:
                if self.device is None:
                    x[halo.positions[a:b]] += extra[a:b]
                else:
                    x.index_add_(0, halo.index[a:b], extra[a:b])
        return x

    # Look the products up at each call, since a subclass may override them.
    def _mv(self, x):
        return self.product(x)

    def _rmv(self, y):
        return self._adjoint_product(y)

    _mm, _rmm = _mv, _rmv

    def exchange(self, x: Any) -> Any:
        """The ghost rows of x, in the order of `ghosts` and the dtype of x. Collective."""
        halo = self._halo
        x = self._input(x, self.column_layout, (1, 2), convert=False)
        width = _row_bytes(x)
        if not width:
            return (np.empty if self.device is None else x.new_empty)(
                (halo.nghost,) + tuple(x.shape[1:]), dtype=x.dtype)
        halo.reserve(width)
        pending, failure = halo.send(x, width)
        _mpi().Request.Waitall(pending)

        def received():
            if failure is not None:
                raise failure
            ghost = halo.view(x, ghost=True)
            return ghost.copy() if self.device is None else ghost.to(self.device, copy=True)

        return self.layout.checked("exchange", received)


def _row_bytes(x):
    return row_items(x) * (x.itemsize if isinstance(x, np.ndarray) else x.element_size())


def matrix(A_local: Any, comm: Any = None, *, layout: Optional[RowLayout] = None,
           column_layout: Optional[RowLayout] = None, gpu_aware: bool = False) -> DistributedMatrix:
    """Distribute a sparse matrix whose rows are already spread over the ranks.

    Each rank passes its own rows with global column numbers, as a SciPy
    matrix or as a `schurilu.parallel.SpMV` of them for products on CPU
    threads. The ranks own consecutive rows, in the order of their numbers.
    `layout` describes them if you have it, and `column_layout` the columns
    of a rectangular matrix. The communicator defaults to that of the layouts
    or MPI.COMM_WORLD.

    A product sends each neighbour only the entries it reads and works on
    the local columns meanwhile. Messages use a private duplicate of comm.
    GPU vectors pass through host memory unless `gpu_aware=True` hands them
    to MPI directly, which the MPI library has to support. For a CPU matrix
    the option changes nothing.
    """
    given = [v.comm for v in (layout, column_layout) if isinstance(v, RowLayout)]
    group = given[0] if comm is None and given else _comm(comm)

    def check():
        for value, name in ((layout, "layout"), (column_layout, "column_layout")):
            if value is not None and not isinstance(value, RowLayout):
                raise TypeError(f"{name} must be a RowLayout")
            if value is not None and value.comm != group:
                raise ValueError(f"{name} must use the communicator of the matrix")
        if not isinstance(gpu_aware, (bool, np.bool_)):
            raise TypeError("gpu_aware must be True or False")
        shape = getattr(A_local, "shape", None)
        if shape is None:
            shape = np.shape(A_local)
        if len(shape) != 2:
            raise ValueError("A_local must have two dimensions")
        return int(shape[0]), (layout is None, column_layout is None, bool(gpu_aware))

    count = _checked_same(group, "matrix input", check)
    if layout is None:
        layout = RowLayout.from_local_size(count, group)
    return DistributedMatrix(A_local, layout, column_layout, gpu_aware=gpu_aware)
