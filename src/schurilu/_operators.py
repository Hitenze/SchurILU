from __future__ import annotations

from contextvars import ContextVar
from functools import partial
from operator import matmul
from types import MethodType
from typing import TYPE_CHECKING, Any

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
        y = scaled_solve(solve, dtype, b, shift)
        finite = np.isfinite(y)
        if not finite.all():
            # The substitution can leave the range of dtype. Leave room for it above these columns,
            # which can lose small entries, and keep what was finite.
            left = ~finite.all(axis=0) & np.isfinite(peak)
            if left.any():
                room = np.where(left, np.frexp(peak)[1] + limits.maxexp // 2, shift)
                y = np.where(finite, y, scaled_solve(solve, dtype, b, room))
        return y
    return solve(np.ascontiguousarray(b, dtype=dtype))


def scaled_solve(solve, dtype, b, shift):
    """Solve for b with columns divided by powers of two."""
    if not np.any(shift):
        return solve(np.ascontiguousarray(b, dtype=dtype))
    with np.errstate(over="ignore"):
        return scale_power2(solve(np.ascontiguousarray(scale_power2(b, -shift), dtype=dtype)), shift)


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
    if getattr(op, "matvec", None) is not None:
        return op.matvec
    if _only_matmul(op):
        return partial(matmul, op)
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
        # Neither counts for a product that was replaced in a derived class or in the object.
        own = own and belongs(op, "_matmat", "_matvec") and belongs(op, "matmat", "matvec")
        return own and getattr(op, "_CustomLinearOperator__matmat_impl", op) is not None
    if not getattr(op, "accepts_blocks", False):
        return False
    name = _acting(op, inverse)
    if name == "matvec" and callable(getattr(op, "matmat", None)) and not belongs(op, "matmat", name):
        return False
    # A user's class also speaks for the classes derived from it, and so does this package.
    declared = next((c for c in type(op).__mro__ if "accepts_blocks" in vars(c)), type(op))
    return (belongs(op, "accepts_blocks", name) or not _own(declared.__module__)
            or own_action(op, inverse, blocks=True))


def block_product(op) -> Any:
    """The matmat of op, or None if it has none or only one for a product that was replaced."""
    block = getattr(op, "matmat", None)
    if isinstance(op, LinearOperator):
        return block if takes_blocks(op, inverse=False) else None
    return block if block is None or belongs(op, "matmat", _acting(op, False)) else None


def _only_matmul(op):
    """Whether op @ x of a product for several threads was replaced, and op(x) was not."""
    return (isinstance(op, _ParallelPlan) and not has_own_solve(op) and has_own_solve(op, ("__matmul__",))
            and callable(getattr(type(op), "__matmul__", None)))


def _acting(op, inverse):
    """Name of the method that action(op, inverse) uses."""
    names = ["solve"]*inverse + ["matvec", "__call__"]*(not _only_matmul(op)) + ["__matmul__"]
    return next((name for name in names if getattr(op, name, None) is not None), "__call__")


def _place(op, name):
    """Where Python finds an attribute: 0 in the object, then its classes in their order."""
    if not name.startswith("__") and name in getattr(op, "__dict__", {}):
        return 0
    classes = type(op).__mro__
    return next((i for i, c in enumerate(classes, 1) if name in vars(c)), len(classes) + 1)


def belongs(op, name, method) -> bool:
    """Whether an attribute, such as matmat or accepts_blocks, goes with a method of op.

    It does not if the method was replaced, in the object or a derived class, and it was not.
    """
    return _place(op, name) <= _place(op, method)


def _own(module):
    return str(module).startswith("schurilu.")


def own_method(method) -> bool:
    """Whether this package defines a bound method. A subclass or an instance can replace it."""
    # functools.wraps copies the module of a method to the function that replaces it.
    return type(method) is MethodType and _own(getattr(method.__func__, "__globals__", {}).get("__name__"))


def own_action(op, inverse=True, blocks=False) -> bool:
    """Whether op, or a bound method passed as op, acts by a method of this package.

    With blocks, by one that takes several columns too. As in SciPy, matvec does not.
    """
    method: Any = op if isinstance(op, MethodType) else getattr(op, _acting(op, inverse), None)
    return own_method(method) and not (blocks and method.__name__ in ("matvec", "rmatvec"))


def _uses_matvec(op, inverse):
    """Whether op is a LinearOperator applied by matvec. As a preconditioner its solve comes first."""
    return isinstance(op, LinearOperator) and not (inverse and hasattr(op, "solve"))


def checked(op, n, dtype, inverse=True, *, owned=False, finite=True):
    """The action of op on a vector or, if takes_blocks(op, inverse), also on an (n, k) array.

    A user operator may overwrite its input. It gets a copy unless the caller passes arrays
    that it does not use again (owned). With finite, a result with NaN or Inf raises ValueError.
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
        if finite and not np.isfinite(y).all():
            raise ValueError(f"{what} returned NaN or Inf")
        if np.iscomplexobj(y) and np.dtype(dtype).kind != "c":
            raise TypeError(f"{what} returned complex values in a real solve; use fgmrez")
        if copy:
            # The caller can hold onto a search direction across callbacks.
            return np.array(y, dtype=dtype, order="C", copy=True)
        return np.ascontiguousarray(y, dtype=dtype)

    return call


def on_columns(op, n, dtype, inverse=True, finite=True):
    """The action of a user operator on the columns of an array, in one call if it can."""
    apply = checked(op, n, dtype, inverse, finite=finite)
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


# The methods that a solve can go through, and those of each class of this package.
_SOLVE = ("solve", "__call__", "_native", "_native_level", "_apply", "_solve", "_solve_level",
          "_correct", "_forward", "_backward", "_diagonal", "_solve_compiled", "_compiled_factors",
          "_check_b", "lsolve", "usolve", "_descriptor", "__matmul__")


def native_solve(cls):
    """Decorate a class with _native, so that has_own_solve can tell when a method was replaced."""
    setattr(cls, "_own_solve", {name: vars(cls)[name] for name in _SOLVE if name in vars(cls)})
    return cls


def has_own_solve(op, ignore=()) -> bool:
    """Whether op solves with the methods of this package.

    They can be replaced in a derived class, on the object or in the class itself, also by the
    method of another object. The descriptor of op would leave all of these out.
    """
    own: dict[str, Any] = {}
    for cls in reversed(type(op).__mro__):
        own.update(vars(cls).get("_own_solve", {}))
    for name, function in own.items():
        if name in ignore:
            continue
        if name.startswith("__"):    # op(x) and op @ x look at the class only
            if getattr(type(op), name, None) is not function:
                return False
            continue
        method = getattr(op, name, None)
        # A wrapper can pass on the attributes of the method in it.
        if type(method) is not MethodType or method.__self__ is not op or method.__func__ is not function:
            return False
    return bool(own)


def described(op, dtype, ignore=()):
    """The descriptor of a part of a factor."""
    if not has_own_solve(op, ignore):
        raise TypeError(f"a method of {type(op).__name__} was replaced, which the compiled solve cannot call")
    return op._native(dtype)


def native(op, n, dtype, inverse=True, *, compact=False):
    if op is None and inverse:
        return ("identity",)
    check_shape(op, n)
    if np.iscomplexobj(op) and np.dtype(dtype).kind != "c":
        raise TypeError("complex operator in a real solve; use fgmrez")
    if inverse and hasattr(op, "_native"):
        kind = getattr(op, "backend", None)
        kinds = ("cpp", "parallel", "python") if describe_python.get() else ("cpp", "parallel")
        if kind in kinds and has_own_solve(op):
            return op._native(dtype)
    matrix = not (inverse and hasattr(op, "solve"))    # action(op) prefers solve
    if matrix and issparse(op):
        return ("csr", csr(op, dtype, compact=compact))
    if matrix and isinstance(op, np.ndarray) and op.ndim == 2:
        return ("dense", np.ascontiguousarray(op, dtype=dtype).ravel())
    # Compiled code passes a new array to every call.
    return python_action(checked(op, n, dtype, inverse, owned=True), takes_blocks(op, inverse))


def unwrap_product(A):
    """The matrix and the executor of a schurilu.parallel product, or (A, None) for another A.

    A product that the user has replaced stays a Python operator.
    """
    if (isinstance(A, _ParallelPlan) and A._matrix is not None and has_own_solve(A)
            and not hasattr(A, "matvec")):
        return A._matrix, A._executor
    return A, None


def python_action(apply, blocks=False):
    """Descriptor of a Python action. Compiled code passes blocks as flat arrays by rows."""
    return ("callback", apply,
            (lambda x, width: apply(x.reshape(-1, width)).ravel()) if blocks else None)
