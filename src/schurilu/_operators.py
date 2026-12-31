from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import LinearOperator, SuperLU

from schurilu import backend
from schurilu import backend as _backend
from schurilu._operator_checks import product_array
from schurilu.utils._helpers import _canonical_csr

if TYPE_CHECKING:
    from schurilu._core import _Executor


# Whether native() describes factors with backend="python" too, instead of calling them.
describe_python: ContextVar[bool] = ContextVar("describe_python", default=False)


class _ParallelPlan:
    _executor: _Executor
    _matrix: csr_matrix | None = None


def permutation(p, n, name="p"):
    p = np.asarray(p)
    if p.shape != (n,):
        raise ValueError(f"{name} must be a 1-D array of length n={n}, got shape {p.shape}")
    if n and p.dtype.kind not in "iu":
        raise ValueError(f"{name} must hold integers")
    if n and (p.min() < 0 or p.max() >= n or not np.bincount(p.astype(np.intp), minlength=n).all()):
        raise ValueError(f"{name} must be a permutation of range(n)")
    return p.astype(np.int64)


def vector(v, n, name="b") -> np.ndarray:
    a = np.asarray(v)
    if a.shape not in ((n,), (n, 1)):
        raise ValueError(f"{name} must be a vector of length {n}, got shape {a.shape}")
    return product_array(a, (n,), name, allow_column=True)


def vectors(v, n, name="b") -> np.ndarray:
    """Like vector, but let (n, k) blocks through."""
    a = np.asarray(v)
    if a.ndim != 2 or a.shape[0] != n or a.shape[1] == 1:
        return vector(a, n, name)
    if a.dtype.kind not in "biufc":
        raise TypeError(f"{name} must be numeric")
    return a


def apply_native(op, b):
    """Apply a compiled operator to a vector or to the columns of a C-contiguous block."""
    if b.ndim == 1:
        return backend._core.apply(op, b)
    return backend._core.apply_block(op, b).reshape(b.shape)


def solve_columns(solve, B, dtype):
    # Snapshot each result before the next call can reuse its storage.
    out = np.empty(B.shape, dtype=dtype)
    for j, b in enumerate(B.T):
        out[:, j] = vector(solve(b), B.shape[0], "column solve")
    return out


def superlu_solve(solve, dtype, b):
    if np.iscomplexobj(b) and dtype.kind != "c":
        return superlu_solve(solve, dtype, b.real) + 1j * superlu_solve(solve, dtype, b.imag)
    limits = np.finfo(dtype)
    if b.dtype.kind in "fc" and np.finfo(b.dtype).maxexp > limits.maxexp:
        peak = np.max(np.abs(b.real), axis=0, initial=0)
        if np.iscomplexobj(b):
            peak = np.maximum(peak, np.max(np.abs(b.imag), axis=0, initial=0))
        shift = np.where((peak > limits.max) | (peak < limits.tiny), np.frexp(peak)[1], 0)
        if np.any(shift):
            rhs = scale_power2(b, -shift)
            return scale_power2(solve(np.ascontiguousarray(rhs, dtype=dtype)), shift)
    return solve(np.ascontiguousarray(b, dtype=dtype))


def scale_power2(v, exponent):
    if np.iscomplexobj(v):
        return np.ldexp(v.real, exponent) + 1j * np.ldexp(v.imag, exponent)
    return np.ldexp(v, exponent)


def action(op, inverse=True):
    if inverse and hasattr(op, "solve"):
        op = op.solve
    owner = getattr(op, "__self__", None)
    if isinstance(owner, SuperLU) and op.__name__ == "solve":
        dtype = owner.L.dtype

        def solve(x):
            return superlu_solve(op, dtype, x)

        return solve
    if hasattr(op, "matvec"):
        return op.matvec
    if callable(op):
        return op
    if hasattr(op, "__matmul__"):
        return op.__matmul__
    raise TypeError("expected a matrix, callable, or object with solve or matvec")


def takes_blocks(op, inverse=True) -> bool:
    """Whether a user operator can be applied to an (n, k) array in one call."""
    if _uses_matvec(op, inverse):
        # LinearOperator(..., matmat=None) and the default _matmat loop over matvec.
        own = type(op)._matmat is not LinearOperator._matmat
        return own and getattr(op, "_CustomLinearOperator__matmat_impl", op) is not None
    return bool(getattr(op, "accepts_blocks", False))


def _uses_matvec(op, inverse):
    """Whether op is a LinearOperator applied by matvec. As a preconditioner its solve comes first."""
    return isinstance(op, LinearOperator) and not (inverse and hasattr(op, "solve"))


def checked(op, n, dtype, inverse=True, *, owned=False):
    """The action of op on a vector or, if takes_blocks(op, inverse), also on an (n, k) array.

    A user operator may overwrite its input. It gets a copy unless the caller passes arrays
    that it does not use again (owned).
    """
    apply = action(op, inverse)
    apply_block = apply
    if _uses_matvec(op, inverse):
        apply_block = op.matmat
    elif (getattr(op, "accepts_blocks", False) and apply == getattr(op, "matvec", None) and
          callable(getattr(op, "matmat", None))):
        def apply_block(X):
            try:
                return op.matmat(X)
            except NotImplementedError:
                return apply(X)
    what = "preconditioner" if inverse else "operator"
    copy = not (owned or issparse(op) or isinstance(op, np.ndarray))

    def call(x):
        if copy:
            x = np.array(x, order="C")
        if x.ndim == 1:
            y = vector(apply(x), n, f"{what} output")
        else:
            # A callback can change the shape of its scratch argument.
            shape = x.shape
            y = product_array(apply_block(x), shape, f"{what} output")
        if not np.isfinite(y).all():
            raise ValueError(f"{what} returned NaN or Inf")
        if np.iscomplexobj(y) and np.dtype(dtype).kind != "c":
            raise TypeError(f"{what} returned complex values in a real solve; use fgmrez")
        if copy:
            # The caller can hold onto a search direction across callbacks.
            return np.array(y, dtype=dtype, order="C", copy=True)
        return np.ascontiguousarray(y, dtype=dtype)

    return call


def on_columns(op, n, dtype, inverse=True):
    """The action of a user operator on the columns of an array, in one call if it can."""
    apply = checked(op, n, dtype, inverse)
    blocks = takes_blocks(op, inverse)

    def call(X):
        if blocks and X.shape[1] > 1:
            return np.array(apply(X))
        Y = np.empty_like(X, dtype=dtype)
        for j in range(X.shape[1]):
            Y[:, j] = apply(np.ascontiguousarray(X[:, j]))
        return Y

    return call


def csr(A, dtype, *, compact=False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if A.format != "csr":
        A = _canonical_csr(A, dtype)
    if compact:
        ptr, col, values = _backend._csr_args(A)
        return ptr, col, values.astype(dtype, copy=False)
    return (np.ascontiguousarray(A.indptr, dtype=np.int64),
            np.ascontiguousarray(A.indices, dtype=np.int64),
            np.ascontiguousarray(A.data, dtype=dtype))


def check_shape(op, n):
    if getattr(op, "shape", (n, n)) != (n, n) or getattr(op, "n", n) != n:
        raise ValueError(f"operator must have shape ({n}, {n})")


def has_own_solve(op) -> bool:
    """Whether the solve of a factor is the one of this package, not that of a derived class."""
    return str(getattr(op.solve, "__module__", None)).startswith("schurilu.")


def native(op, n, dtype, inverse=True, *, compact=False):
    if op is None and inverse:
        return ("identity",)
    check_shape(op, n)
    if np.iscomplexobj(op) and np.dtype(dtype).kind != "c":
        raise TypeError("complex operator in a real solve; use fgmrez")
    if inverse and hasattr(op, "_native"):
        kind = getattr(op, "backend", None)
        if describe_python.get():    # a solve that the user has replaced must not get lost
            described = kind in ("cpp", "parallel", "python") and has_own_solve(op)
        else:
            described = kind in ("cpp", "parallel")
        if described:
            return op._native(dtype)
    if issparse(op):
        return ("csr", csr(op, dtype, compact=compact))
    if isinstance(op, np.ndarray) and op.ndim == 2:
        return ("dense", np.ascontiguousarray(op, dtype=dtype).ravel())
    # Compiled code passes a new array to every call.
    return python_action(checked(op, n, dtype, inverse, owned=True), takes_blocks(op, inverse))


def python_action(apply, blocks=False):
    """Descriptor of a Python action. Compiled code passes blocks as flat arrays by rows."""
    return ("callback", apply,
            (lambda x, width: apply(x.reshape(-1, width)).ravel()) if blocks else None)
