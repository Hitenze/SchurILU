"""Local-row callbacks for matrices whose global shape differs from the local one."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from schurilu._operators import belongs, own_method, takes_blocks

from ._layout import RowLayout, _checked_same, _comm, _gathered


def _numeric(x, n, ndim):
    a = np.asarray(x)
    if a.ndim not in ndim or a.shape[0] != n:
        raise ValueError(f"expected {n} local rows and dimension in {ndim}, got {a.shape}")
    if a.dtype.kind not in "biufc":
        raise TypeError("expected a numeric vector or block")
    if not np.isfinite(a).all():
        raise ValueError("local rows must be finite")
    return a


def _invoke(fn, x, n, dtype):
    # A callback may return a view, a read-only array or a reused buffer.
    shape = (n,) + x.shape[1:]
    out = np.asarray(fn(x))
    if out.shape != shape:
        raise ValueError(f"expected local result shape {shape}, got {out.shape}")
    if not np.can_cast(out.dtype, dtype, casting="same_kind"):
        raise TypeError(f"callback result {out.dtype} cannot be used as {dtype}")
    y = np.array(out, dtype=dtype, copy=True)
    if not np.isfinite(y).all():
        raise ValueError("callback result must be finite")
    return y


def _tensor_rows(x, n, ndim, device):
    import torch

    if not isinstance(x, torch.Tensor) or x.device != device:
        where = f"a tensor on {x.device}" if isinstance(x, torch.Tensor) else type(x).__name__
        raise TypeError(f"expected a torch tensor on {device}, got {where}")
    if x.requires_grad:
        raise ValueError("autograd is unsupported, pass a detached tensor")
    if x.ndim not in ndim or x.shape[0] != n:
        raise ValueError(f"expected {n} local rows and dimension in {ndim}, got {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise ValueError("local rows must be finite")
    return x.resolve_conj()


def _invoke_tensor(fn, x, n, dtype):
    import torch

    shape = (n,) + tuple(x.shape[1:])
    out = fn(x)
    if not isinstance(out, torch.Tensor) or out.device != x.device:
        raise TypeError(f"the callback must return a torch tensor on {x.device}")
    if tuple(out.shape) != shape:
        raise ValueError(f"expected local result shape {shape}, got {tuple(out.shape)}")
    if not torch.can_cast(out.dtype, dtype):
        raise TypeError(f"callback result {out.dtype} cannot be used as {dtype}")
    y = out.resolve_conj().to(dtype, copy=True)
    if not torch.isfinite(y).all():
        raise ValueError("callback result must be finite")
    return y


def _torch_device(device):
    """The device with its index, so that "cuda" compares equal to a tensor's device."""
    if device is None:
        return None
    import torch
    return torch.empty(0, device=device).device


class RowOperator:
    """Collective linear map between two row layouts.

    Callbacks map local rows to local rows and perform their own exchanges.
    `shape` is global. For a rectangular matrix supply the input layout as
    `column_layout`. The `rmatvec` and `rmatmat` callbacks apply the adjoint.
    With a `device` all vectors are torch tensors on it instead of arrays.
    """

    # Subclasses with exchanges that depend on their parameters set this, so
    # that a product of different operators on different ranks raises.
    _key: bytes = b""

    def __init__(self, layout: RowLayout, matvec: Callable, *,
                 matmat: Optional[Callable] = None, rmatvec: Optional[Callable] = None,
                 rmatmat: Optional[Callable] = None, column_layout: Optional[RowLayout] = None,
                 dtype: Any = float, device: Any = None):
        if not isinstance(layout, RowLayout):
            raise TypeError("layout must be a RowLayout")
        source = layout if column_layout is None else column_layout

        def validate():
            if not isinstance(source, RowLayout) or source.comm != layout.comm:
                raise ValueError("row and column layouts must use the same communicator")
            if not callable(matvec) or any(f is not None and not callable(f)
                                           for f in (matmat, rmatvec, rmatmat)):
                raise TypeError("supply callable products")
            if rmatmat is not None and rmatvec is None:
                raise ValueError("rmatmat needs rmatvec")
            dt = np.dtype(dtype)
            if not dt.isnative or dt.char not in "fdFD":
                raise TypeError("dtype must be float32, float64, complex64 or complex128")
            return dt, _torch_device(device)

        self.dtype, self.device = layout.checked("operator setup", validate)
        layout.require_same(self.dtype.str, "operator dtype")
        layout.require_same((layout.counts, source.counts, matmat is not None,
                             rmatvec is not None, rmatmat is not None,
                             None if self.device is None else self.device.type),
                            "operator metadata")
        self.layout, self.column_layout = layout, source
        self.shape = (layout.n, source.n)
        self._mv, self._mm = matvec, matmat
        self._rmv, self._rmm = rmatvec, rmatmat
        # Sparse or dense local rows, when they are the whole product.
        self._local_rows: Any = None
        # Whether the products use stored numbers on all ranks, in the precision of the vector.
        self._stored = False

    def _input(self, x, src, ndim, reverse=False, convert=True):
        """Validate local rows of x and convert them to the dtype of the product."""
        def prepare():
            if self.device is None:
                a = _numeric(x, src.nloc, ndim)
                dtype = np.result_type(a.dtype, self.dtype) if convert else a.dtype
                return np.asarray(a, dtype), (reverse, a.shape[1:], dtype.str, self._key)
            import torch
            a = _tensor_rows(x, src.nloc, ndim, self.device)
            if convert:
                own = torch.from_numpy(np.empty(0, self.dtype)).dtype
                a = a.to(torch.promote_types(a.dtype, own))
            return a, (reverse, tuple(a.shape[1:]), str(a.dtype), self._key)

        return _checked_same(src.comm, "operator input", prepare)

    def _apply(self, x, ndim, reverse=False):
        src, dst = self.column_layout, self.layout
        mv: Optional[Callable] = self._mv
        mm = self._mm
        if reverse:
            src, dst = dst, src
            mv, mm = self._rmv, self._rmm
        a = self._input(x, src, ndim, reverse)
        dtype = a.dtype
        if mv is None:
            raise NotImplementedError("this operator has no adjoint callback")
        invoke = _invoke if self.device is None else _invoke_tensor
        if a.ndim == 1:
            return dst.checked("matvec", invoke, mv, a, dst.nloc, dtype)
        if mm is not None and a.shape[1]:
            return dst.checked("matmat", invoke, mm, a, dst.nloc, dtype)
        empty = np.empty if self.device is None else a.new_empty
        out = dst.checked("block allocation", empty, (dst.nloc, a.shape[1]), dtype=dtype)
        for j in range(a.shape[1]):
            out[:, j] = dst.checked("matvec", invoke, mv, a[:, j], dst.nloc, dtype)
        return out

    def matvec(self, x: Any) -> Any:
        return self._apply(x, (1,))

    @property
    def has_matmat(self) -> bool:
        """Whether all ranks supplied a block product callback."""
        return self._mm is not None

    def matmat(self, x: Any) -> Any:
        return self._apply(x, (2,))

    def rmatvec(self, x: Any) -> Any:
        return self._apply(x, (1,), True)

    def rmatmat(self, x: Any) -> Any:
        return self._apply(x, (2,), True)

    def __matmul__(self, x: Any) -> Any:
        return self._apply(x, (1, 2))

    @property
    def H(self) -> RowOperator:
        """Adjoint, collectively constructed with swapped layouts."""
        if self._rmv is None:
            raise NotImplementedError("this operator has no adjoint callback")
        H: Any = RowOperator(self.column_layout, self._rmv, matmat=self._rmm, rmatvec=self._mv,
                             rmatmat=self._mm, column_layout=self.layout, dtype=self.dtype,
                             device=self.device)
        H._stored = self._stored_everywhere()
        H._key = self._key
        if hasattr(self, "is_symmetric"):
            H.is_symmetric = self.is_symmetric
        return H

    @property
    def T(self) -> RowOperator:
        """Transpose, collectively constructed with swapped layouts."""
        if self._rmv is None or self.dtype.kind != "c":
            return self.H

        def conjugate(fn):
            if fn is None:
                return None

            # fn can communicate, so agree on a failed copy before the call.
            def product(x):
                if self.device is None:
                    return np.conj(fn(self.layout.checked("conjugate", np.conj, x)))
                return fn(self.layout.checked("conjugate", lambda: x.conj().resolve_conj())).conj()
            return product

        T = RowOperator(self.column_layout, conjugate(self._rmv), matmat=conjugate(self._rmm),
                        rmatvec=conjugate(self._mv), rmatmat=conjugate(self._mm),
                        column_layout=self.layout, dtype=self.dtype, device=self.device)
        T._stored = self._stored_everywhere()
        return T

    def _stored_everywhere(self):
        own = self._stored or self._local_rows is not None
        return bool(self.layout.sum(int(own)) == self.layout.size)

    def _with_rows(self, matrix: Any) -> RowOperator:
        """An operator of the same kind for other explicit local rows."""
        return type(self).from_local_matrix(self.layout, matrix, column_layout=self.column_layout)

    @classmethod
    def from_local_matrix(cls, layout: RowLayout, matrix: Any, *,
                          column_layout: Optional[RowLayout] = None) -> RowOperator:
        """Wrap local rows of a dense or sparse matrix, with global column indices.

        This reference path collects full RHS vectors on every process. Use
        `distributed.matrix` for sparse rows. For operators that can exploit
        geometry directly, supply a callback with a selective exchange.
        """
        import scipy.sparse as sp

        src = layout if column_layout is None else column_layout

        def prepare():
            a = sp.csr_matrix(matrix, copy=True) if sp.issparse(matrix) else np.array(matrix, copy=True)
            if a.shape != (layout.nloc, src.n):
                raise ValueError(f"expected local matrix shape {(layout.nloc, src.n)}")
            if a.dtype.kind not in "biufc":
                raise TypeError("matrix must be numeric")
            if not np.isfinite(a.data if sp.issparse(a) else a).all():
                raise ValueError("matrix must be finite")
            return a if a.dtype.kind in "fc" else a.astype(np.float64)

        a = layout.checked("local matrix", prepare)

        def forward(x):
            return a @ src.allgather(x)

        def adjoint(x):
            y = layout.checked("local adjoint", lambda: a.conj().T @ x)
            return src.local(layout.sum(y))

        dtype = a.dtype if a.dtype.kind in "fc" else np.float64
        op = cls(layout, forward, matmat=forward, rmatvec=adjoint, rmatmat=adjoint,
                 column_layout=src, dtype=dtype)
        if cls is RowOperator:    # a subclass may override the products
            op._local_rows = a
        return op


class _ByAdjoint:
    """y -> A.H @ y for an operator of the user, which builds A.H at the first product."""

    def __init__(self, A):
        self.A, self.H = A, None

    def __call__(self, y):
        if self.H is None:
            self.H = self.A.H
        return self.H @ y


def as_row_operator(A: Any, *, comm: Any = None) -> RowOperator:
    """Check a square row operator and adapt its local product callbacks.

    Use the operator's communicator even when checking an explicit `comm`.
    This lets all members report an accidental communicator mismatch.
    """
    layout = getattr(A, "layout", None)
    def validate():
        if not isinstance(layout, RowLayout):
            raise TypeError("A must have a RowLayout as its layout")
        if comm is not None and comm != layout.comm:
            raise ValueError("comm must match the operator layout")
        if not layout.compatible(getattr(A, "column_layout", layout)):
            raise ValueError("A must use identical row and column layouts")
        if tuple(A.shape) != (layout.n, layout.n):
            raise ValueError("operator shape must match the global square layout")
        mv = getattr(A, "matvec", None)
        mm = getattr(A, "matmat", None)
        if mv is None:
            mv = getattr(A, "__matmul__", None)
            if mm is None and takes_blocks(A, inverse=False):
                mm = mv
        elif mm is not None and not belongs(A, "matmat", "matvec"):
            mm = None
        rmm = None
        try:
            rmv = getattr(A, "rmatvec", None)
        except Exception:    # a property for an adjoint that only some solvers need
            rmv = None
        if isinstance(A, RowOperator) and A._rmv is None and own_method(rmv):
            rmv = None
        if rmv is not None:
            rmm = getattr(A, "rmatmat", None) if belongs(A, "rmatmat", "rmatvec") else None
        elif getattr(type(A), "H", RowOperator.H) is not RowOperator.H or "H" in vars(A):
            rmv = _ByAdjoint(A)
        # The solvers do not use the adjoint, so a replaced one can stay where it is.
        own = all(f is None or own_method(f) and getattr(f, "__self__", None) is A for f in (mv, mm))
        flags = {name: getattr(A, name) for name in ("is_symmetric", "is_hermitian")
                 if getattr(A, name, None) is not None}
        dt = np.dtype(A.dtype)
        return (np.dtype(float) if dt.kind in "biu" else dt, mv, mm, rmv, rmm, flags), own

    group = layout.comm if isinstance(layout, RowLayout) else _comm(comm)
    (dt, mv, mm, rmv, rmm, flags), own = _gathered(group, "square operator", validate)
    assert isinstance(layout, RowLayout)
    layout.require_same((layout.counts, dt.str, isinstance(A, RowOperator),
                         getattr(A, "_local_rows", None) is not None), "square operator")
    given = isinstance(A, RowOperator)
    if given and all(own):
        return A
    # A product of the user can raise on one rank only.
    op: Any = RowOperator(layout, mv, matmat=mm, rmatvec=rmv, rmatmat=rmm, dtype=dt,
                          device=A.device if given else None)
    vars(op).update(flags)
    return op
