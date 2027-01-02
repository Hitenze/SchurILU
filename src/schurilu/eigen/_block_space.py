"""Dense subspace algebra on either complete or row-distributed vectors."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import SuperLU

from schurilu._operators import action, block_product, scale_power2, takes_blocks
from schurilu._params import check_int
from schurilu.krylov._vectors import layout_of
from ._params import component_maximum


def _explicit(A):
    return isinstance(A, (np.ndarray, list, tuple)) or sp.issparse(A)


def _dtype(A):
    if isinstance(A, (list, tuple)):
        return np.asarray(A).dtype
    return np.dtype(getattr(A, "dtype", None))


def _shape(A):
    return np.shape(A) if isinstance(A, (list, tuple)) else tuple(getattr(A, "shape", ()))


def _values(A):
    return A.data if sp.issparse(A) else A


def _maxabs(A):
    return np.max(np.abs(_values(A)), initial=0.)


def _matrix(A, name, dtype, hermitian):
    a = sp.csr_matrix(A, dtype=dtype, copy=True) if sp.issparse(A) else np.asarray(A, dtype=dtype)
    if not np.isfinite(_values(a)).all():
        raise ValueError(f"{name} must contain finite values")
    if hermitian and _maxabs(a - a.conj().T) > 1e-8 * _maxabs(a):
        raise ValueError(f"{name} must be Hermitian")
    return a


def _product(fn, x, name, dtype):
    a = np.asarray(fn(x.copy()))
    if a.shape != x.shape:
        raise ValueError(f"{name} returned shape {a.shape}, expected {x.shape}")
    if a.dtype.kind not in "biufc" or (a.dtype.kind == "c" and dtype.kind != "c"):
        raise TypeError(f"{name} returned an incompatible dtype {a.dtype}")
    y = np.array(a, dtype=dtype, copy=True)
    if not np.isfinite(y).all():
        raise ValueError(f"{name} product must be finite")
    return y


class BlockMap:
    """Verified block products, with a vector fallback for simple callbacks."""

    def __init__(self, space, A, name, *, hermitian=True, inverse=False, fallback=float):
        self.space, self.name = space, name
        self.products = 0
        self.size = 0.    # lower bound of the norm

        def prepare():
            layout = layout_of(A)
            dim = space.n
            if layout is not None:
                if (space.rows is None or not space.rows.compatible(layout)
                        or not layout.compatible(getattr(A, "column_layout", layout))):
                    raise ValueError(f"{name} layout must match A")
            elif space.rows is not None:
                if not inverse:
                    raise ValueError(f"{name} must be a distributed matrix with the rows of A, "
                                         "such as distributed.matrix(rows, layout=A.layout)")
                dim = space.nloc
            if (not inverse or hasattr(A, "shape")) and _shape(A) != (dim, dim):
                raise ValueError(f"{name} must have square shape {(dim, dim)}")
            if inverse and isinstance(A, SuperLU):
                dt = A.L.dtype
            elif inverse and not _explicit(A) and not hasattr(A, "dtype"):
                dt = np.dtype(fallback)
            else:
                dt = _dtype(A)
            if dt.kind not in "biufc":
                raise TypeError(f"{name} must be numeric")
            real = dt.kind != "c"
            dtype = np.dtype(np.float64 if real else np.complex128)
            if _explicit(A):
                op = _matrix(A, name, dtype, hermitian)
                return op, op.__matmul__, op.__matmul__, dtype
            if hermitian:
                flag = getattr(A, "is_symmetric" if real else "is_hermitian", None)
                if real and flag is None:
                    flag = getattr(A, "is_hermitian", None)
                if flag is not None and not flag:
                    raise ValueError(f"{name} must be Hermitian")
            if not inverse and dt.kind in "fc" and dt.itemsize < dtype.itemsize:
                raise TypeError(f"rebuild {name} in float64 or complex128")
            if inverse and hasattr(A, "solve"):
                # A real SuperLU factor cannot solve for a complex vector itself.
                fn = action(A)
                mm = fn if isinstance(A, SuperLU) or getattr(A, "accepts_blocks", False) else None
            else:
                fn = getattr(A, "matvec", None)
                mm = block_product(A)
                if fn is None:
                    fn = action(A) if callable(A) else getattr(A, "__matmul__", None)
                    # An implicit @ may implement only the vector action.
                    # Preserve an explicit matmat or an advertised block action.
                    if mm is None and takes_blocks(A, inverse=False):
                        mm = fn
            if not callable(fn) or (mm is not None and not callable(mm)):
                raise TypeError(f"{name} needs a callable matrix action")
            return None, fn, mm, dtype

        self.explicit, self.mv, self.mm, self.dtype = space.checked(name, prepare)
        space.same((self.dtype.str, self.mm is not None), f"{name} operator")

    def __call__(self, X):
        if not X.shape[1]:
            return X.copy()
        if self.dtype.kind != "c" and np.iscomplexobj(X):
            # A real black box may reject or truncate a complex argument.
            return self(X.real) + 1j*self(X.imag)
        self.products += X.shape[1]
        if self.mm is not None:
            return self.space.checked(self.name, _product, self.mm, X, self.name, self.dtype)
        columns = [self.space.checked(self.name, _product, self.mv, x, self.name, self.dtype)
                   for x in X.T]
        return np.column_stack(columns)


class BlockSpace:
    """The same orthogonalization and Rayleigh-Ritz formulas on both layouts."""

    def __init__(self, A: Any, rows: Optional[Any] = None):
        self.rows = rows
        if rows is None:
            shape = _shape(A)
            if len(shape) != 2 or shape[0] != shape[1]:
                raise ValueError("A must be square")
            self.n = self.nloc = check_int(shape[0], "n", 1)
        else:
            self.n = check_int(rows.n, "n", 1)
            self.nloc = rows.nloc

    def checked(self, label, fn, *args):
        return fn(*args) if self.rows is None else self.rows.checked(label, fn, *args)

    def same(self, value, name):
        if self.rows is not None:
            self.rows.require_same(value, name)

    def root(self, label, fn, *args):
        """Solve small projected problems once to make consistent rank decisions."""
        if self.rows is None:
            return fn(*args)
        result = self.checked(label, lambda: fn(*args) if self.rows.rank == 0 else None)
        return self.rows.comm.bcast(result, root=0)

    def _reduce(self, x, maximum=False):
        if self.rows is None or self.rows.size == 1:
            return x
        from mpi4py import MPI
        # Shapes, layout and precision are agreed once at the driver boundary.
        # The projected eigensolver on rank 0 controls subsequent column counts.
        out = np.empty_like(x, order="C")
        self.rows.comm.Allreduce(np.ascontiguousarray(x), out,
                                 op=MPI.MAX if maximum else MPI.SUM)
        return out

    def largest(self, x):
        return float(self._reduce(np.max(x, initial=0., keepdims=True), maximum=True).item())

    def dot(self, X, Y):
        return self._reduce(X.conj().T @ Y)

    def column_dots(self, X, Y):
        return self._reduce((X.conj() * Y).sum(axis=0))

    def norms(self, X):
        a = np.abs(X)
        top = self._reduce(np.max(a, axis=0, initial=0.), maximum=True)
        squares = np.square(a / np.where(top > 0., top, 1.)).sum(axis=0)
        return top * np.sqrt(self._reduce(squares))

    def unit_columns(self, X):
        """Drop zeros and normalize without forming extreme lengths or reciprocals."""
        peaks = self._reduce(component_maximum(X, axis=0), maximum=True)
        keep = peaks > 0.
        Y = scale_power2(X[:, keep], -np.frexp(peaks[keep])[1])
        lengths = np.sqrt(self._reduce(np.square(np.abs(Y)).sum(axis=0)))
        return Y / lengths

    def initial(self, X, name):
        """Validate one optional starting or constraint block."""
        def prepare():
            if X is None:
                return np.empty((self.nloc, 0))
            a = np.asarray(X)
            if a.ndim not in (1, 2) or a.shape[0] != self.nloc:
                raise ValueError(f"{name} needs {self.nloc} rows")
            if a.dtype.kind not in "biufc":
                raise TypeError(f"{name} must be numeric")
            b = np.array(a, dtype=np.complex128 if np.iscomplexobj(a) else float, copy=True)
            if not np.isfinite(b).all():
                raise ValueError(f"{name} must be finite")
            return b[:, None] if b.ndim == 1 else b

        B = self.checked(name, prepare)
        self.same((X is None, B.shape[1], B.dtype.str), name)
        return B

    def random(self, k, seed, dtype):
        """Partition-independent random directions."""
        width = 2*k if dtype.kind == "c" else k
        if self.rows is None:
            Z = np.random.default_rng(seed).random((self.n, width))
        else:
            Z = self.rows.random(seed, width)
        Z -= .5
        return Z if dtype.kind != "c" else Z[:, :k] + 1j*Z[:, k:]
