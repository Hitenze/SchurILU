"""Sparse operators on PyTorch's CPU threads, and matrices on a GPU."""

from __future__ import annotations

import bisect
import copy
import functools
import sys
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, Any, Sequence, Union, overload

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, issparse, spmatrix
from scipy.sparse.linalg import LinearOperator

import schurilu as si
from schurilu import backend as _backend
from schurilu._operators import (
    _SOLVE, _ParallelPlan, action, checked, csr, has_own_solve, native_solve, own_action, own_method,
    permutation, takes_blocks,
)
from schurilu._params import check_int, check_nB
from schurilu.preconditioners._base import _on_gpu, _warn_replaced_pivots, _warn_unstable_solve
from schurilu.utils._helpers import _canonical_csr, ensure_csr, get_dtype

if not _backend.compiled_available():
    raise ImportError("schurilu.parallel requires a native SchurILU wheel") from _backend._import_error

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install schurilu[parallel] to use the parallel backend") from exc

if TYPE_CHECKING:
    from schurilu.gpu import GpuMatrix

__all__ = ["GeMSLR", "Prepared", "SpMV", "arms", "fsai0", "ilu0", "iluk", "ilut", "prepare"]

_Matrix = Union[spmatrix, npt.ArrayLike, torch.Tensor, "GpuMatrix"]
_DType = Union[npt.DTypeLike, torch.dtype, None]

_library = {"darwin": "libtorch_cpu.dylib", "win32": "torch_cpu.dll"}.get(sys.platform, "libtorch_cpu.so")
_runtime = _backend._core._torch_executor(str(Path(torch.__file__).parent / "lib" / _library))


def _dtype(dtype):
    if isinstance(dtype, torch.dtype):
        if dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            raise TypeError(f"unsupported factor dtype {dtype}")
        return torch.empty(0, dtype=dtype, device="cpu").numpy().dtype
    return dtype


def _array(x, *, matrix=False):
    if not isinstance(x, torch.Tensor):
        return x
    if x.device.type != "cpu":
        raise ValueError("schurilu.parallel requires CPU tensors")
    if x.requires_grad:
        raise ValueError("autograd is unsupported; pass a detached tensor")
    if x.layout == torch.strided:
        return x.resolve_conj().resolve_neg().numpy()
    if matrix and x.layout == torch.sparse_csr and x.ndim == 2:
        A = csr_matrix((_array(x.values()), _array(x.col_indices()), _array(x.crow_indices())),
                       shape=tuple(x.shape))
        A.check_format(full_check=True)
        return A
    raise TypeError("expected a dense CPU tensor or a 2-D CSR coefficient matrix")


def _no_backend(function):
    """Reject ``backend=``: the parallel functions always run the C++ kernels."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if "backend" in kwargs:
            raise TypeError("schurilu.parallel always uses the C++ backend; remove backend=")
        return function(*args, **kwargs)

    return wrapper


class _Setup:
    runtime = _runtime

    def __init__(self) -> None:
        self.widths: list[npt.NDArray[np.int64]] = []

    def factorize(self, name, A, nB, *options):
        kernel = getattr(_runtime, name)
        arrays, ptr = kernel(*csr(A, A.dtype), A.shape[0], nB, *options)
        self.widths.append(np.diff(ptr))
        return arrays

    def build(self, method, A, *args, **kwargs):
        token = _backend._executor.set(self)
        try:
            return method(A, *args, backend="cpp", **kwargs)
        finally:
            _backend._executor.reset(token)


def _is_parallel(value):
    return bool(value) and isinstance(value[0], str) and value[0] == "parallel"


def _rebuild(value, leaf, keep):
    # Rebuild nested descriptor tuples with an explicit stack, so that deep
    # hierarchies (thousands of ARMS levels) need no deep recursion. keep(t)
    # is how many leading items of t to copy as they are; a "parallel"
    # wrapper is replaced by its inner descriptor.
    out = []
    todo = [(value, None)]
    while todo:
        v, k = todo.pop()
        if k is not None:
            n = len(v) - k
            items = tuple(out[len(out) - n:]) if n else ()
            del out[len(out) - n:]
            out.append(v[:k] + items)
            continue
        while isinstance(v, tuple) and _is_parallel(v):
            v = v[2]
        if isinstance(v, tuple):
            k = keep(v)
            todo.append((v, k))
            todo.extend((item, None) for item in reversed(v[k:]))
        else:
            out.append(leaf(v))
    return out[0]


def _snapshot(value, dtype=None):
    def leaf(v):
        if isinstance(v, np.ndarray):
            if dtype is None:
                return v.copy()
            return v if v.dtype.kind not in "fc" else v.astype(dtype, copy=False)
        return v

    def keep(t):
        if dtype is not None and t and isinstance(t[0], str) and t[0] == "scaled_order":
            return len(t) - 1
        return 0

    return _rebuild(value, leaf, keep)


def _unwrap(value):
    # Same structure as _snapshot(value), without copying any array.
    return _rebuild(value, lambda v: v, lambda t: 0)


def _descriptor_arrays(value):
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, np.ndarray):
            yield v
        elif isinstance(v, tuple):
            stack.extend(reversed(v))


def _factor_arrays(value, seen):
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        yield value
    elif issparse(value):
        yield from (a for a in vars(value).values() if isinstance(a, np.ndarray))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _factor_arrays(item, seen)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _factor_arrays(item, seen)
    elif type(value).__module__.startswith("schurilu.") and hasattr(value, "__dict__"):
        for item in vars(value).values():
            yield from _factor_arrays(item, seen)


_byte_bounds = getattr(np, "byte_bounds", None) or np.lib.array_utils.byte_bounds


def _memory_spans(arrays):
    """Return a test for whether an array's memory bounds overlap any of `arrays`.

    Same answer as any(np.may_share_memory(x, a) for a in arrays), in
    O(log n) per query instead of O(n).
    """
    spans = sorted(_byte_bounds(a) for a in arrays if a.size)
    starts: list[int] = []
    ends: list[int] = []
    for lo, hi in spans:
        if ends and lo < ends[-1]:
            ends[-1] = max(ends[-1], hi)
        else:
            starts.append(lo)
            ends.append(hi)

    def shares(x):
        if not x.size:
            return False
        lo, hi = _byte_bounds(x)
        i = bisect.bisect_left(starts, hi) - 1
        return i >= 0 and ends[i] > lo

    return shares


def _freeze(desc, factor):
    """Mark the arrays a plan reads, and the factor arrays that hold them, read-only."""
    arrays = list(_descriptor_arrays(desc))
    shares = _memory_spans(arrays)
    for array in _factor_arrays(factor, set()):
        if array.flags.writeable and shares(array):
            array.flags.writeable = False
    for array in arrays:
        array.flags.writeable = False


class _Plan(_ParallelPlan):
    _executor = _runtime

    def __init__(self, shape, dtype) -> None:
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self._plans: dict[Any, Any] = {}
        self._plan(self.dtype)

    def _build(self, dtype):
        raise NotImplementedError

    def _plan(self, dtype):
        if dtype not in self._plans:
            _backend._resolve("cpp", dtype)
            self._plans[dtype] = self._build(dtype)
        return self._plans[dtype]

    def _apply(self, b):
        rhs = np.asarray(_array(b))
        rows, cols = self.shape
        if rhs.ndim not in (1, 2) or rhs.shape[0] != cols:
            raise ValueError(f"b must have shape ({cols},) or ({cols}, k)")
        if rhs.dtype.kind not in "biufc":
            raise TypeError("b must be numeric")
        dtype = np.result_type(self.dtype, rhs.dtype)
        apply = self._plan(dtype)
        x = apply(np.asfortranarray(rhs, dtype=dtype)).reshape((rows, *rhs.shape[1:]), order="F")
        return torch.from_numpy(x) if isinstance(b, torch.Tensor) else x

    def to_linear_operator(self) -> LinearOperator:
        # If op(x) was replaced in a derived class, it comes before the solve or matvec of this package.
        apply: Any = action(self) if own_method(MethodType(type(self).__call__, self)) else self
        if has_own_solve(self) and own_action(self):
            return LinearOperator(self.shape, matvec=apply, matmat=apply, dtype=self.dtype)

        def column(x):    # a method of the user can return the same storage again
            return np.array(apply(np.array(x).reshape(-1)))

        def block(X):
            return np.array(apply(np.array(X, order="C")))

        return LinearOperator(self.shape, matvec=column, matmat=block if takes_blocks(self) else None,
                              dtype=self.dtype)


@_no_backend
def _matrix_device(A, *, device=None) -> torch.device:
    """Where SpMV(A, device=device) puts the matrix."""
    return torch.device(device if device is not None else A.device if _on_gpu(A) else "cpu")


@native_solve
class SpMV(_Plan):
    """Reusable CSR matrix product, including rectangular matrices.

    With device="cuda" or "mps" the matrix goes to the GPU, and the result is a GpuMatrix. Its
    products and the preconditioners built from it take and return tensors on that device.
    An Apple GPU ("mps") takes only float32.
    """

    def __new__(cls, A: Any = None, /, *args: Any, device: Any = None, **options: Any) -> Any:
        # A derived class can take other arguments, which only its own __init__ knows.
        A = options.pop("A", A)
        if cls is SpMV and _matrix_device(A, *args, device=device, **options).type != "cpu":
            from schurilu.gpu import GpuMatrix

            return GpuMatrix(A, device=A.device if device is None else device)
        return super().__new__(cls)

    @_no_backend
    def __init__(self, A: _Matrix, *, device: Any = None) -> None:
        if _matrix_device(A, device=device).type != "cpu":
            raise TypeError(f"{type(self).__name__} runs on the CPU; use SpMV itself for a matrix on a GPU")
        if _on_gpu(A):
            A = getattr(A, "_matrix")
        matrix = ensure_csr(_array(A, matrix=True), finite=True)
        if matrix.ndim != 2:
            raise ValueError("expected a 2-D matrix")
        self._matrix = matrix.astype(get_dtype(matrix), copy=True)
        super().__init__(self._matrix.shape, self._matrix.dtype)

    def _build(self, dtype):
        op = ("csr", csr(self._matrix, dtype, compact=True))
        return _runtime.prepare(op, np.empty(self.shape[0], dtype), self.shape[1])

    @overload
    def __call__(self, b: npt.NDArray[Any] | Sequence[Any]) -> npt.NDArray[Any]: ...

    @overload
    def __call__(self, b: torch.Tensor) -> torch.Tensor: ...

    def __call__(self, b):
        return self._apply(b)

    __matmul__ = __call__


@native_solve
class Prepared(_Plan):
    """Reusable solve plan for the factors.

    With ``readonly=True`` (the default) the plan reads the factor arrays in
    place and marks them read-only. With ``readonly=False`` it copies them and
    leaves ``factor`` writable; later changes to ``factor`` do not reach the plan.
    """

    backend = "parallel"

    def __init__(self, factor, *, ordering="wavefront", p=None, widths=(), readonly=True):
        if not hasattr(factor, "_native"):
            raise TypeError("expected SchurILU factors with a native solve")
        if not has_own_solve(factor):
            raise TypeError(f"a method of {type(factor).__name__} was replaced, and a plan would not call it")
        self.factor = factor
        self.n = factor.n
        self.dtype = np.dtype(factor.dtype)
        if isinstance(factor, si.ARMSResult):
            self.dtype = np.result_type(self.dtype, np.float64)
        _backend._resolve("cpp", self.dtype)
        self.ordering = ordering
        self.p = np.arange(self.n, dtype=np.int64) if p is None else permutation(p, self.n)
        self.p.flags.writeable = False
        self.setup_widths = tuple(widths)
        desc = factor._native(self.dtype)
        if p is not None:
            desc = ("permute", self.p, self.p, desc)
        if not isinstance(readonly, (bool, np.bool_)):
            raise TypeError("readonly must be True or False")
        self.readonly = bool(readonly)
        self._op = _unwrap(desc) if self.readonly else _snapshot(desc)
        super().__init__((self.n, self.n), self.dtype)
        if self.readonly:  # not before the plan exists, which can fail
            _freeze(self._op, factor)

    def _descriptor(self, dtype):
        return self._op if dtype == self.dtype else _snapshot(self._op, dtype)

    def _native(self, dtype):
        if np.result_type(self.dtype, dtype) != dtype:
            return ("callback", checked(self, self.n, dtype))
        return ("parallel", _runtime, self._descriptor(dtype))

    def _build(self, dtype):
        return _runtime.prepare(self._descriptor(dtype), np.empty(self.n, dtype))

    @overload
    def solve(self, b: npt.NDArray[Any] | Sequence[Any]) -> npt.NDArray[Any]: ...

    @overload
    def solve(self, b: torch.Tensor) -> torch.Tensor: ...

    def solve(self, b):
        return self._apply(b)

    __call__ = solve


@native_solve
class _PreparedILU(Prepared):
    def __init__(self, factor, *, readonly=True, **options):
        if isinstance(readonly, (bool, np.bool_)) and not readonly:
            # Plan from a private copy, which with_schur_solver reuses, so later
            # changes to factor reach neither.
            own = copy.copy(factor)
            if has_own_solve(factor):    # also if factor.solve was replaced and put back
                for name in _SOLVE:
                    vars(own).pop(name, None)
            for name in ("L", "D", "U", "E", "F", "perm"):  # perm: ILUTP
                value = getattr(own, name, None)
                if value is not None:
                    setattr(own, name, value.copy())
            super().__init__(own, readonly=True, **options)
            self.factor, self.readonly, self._own = factor, False, own
        else:
            super().__init__(factor, readonly=readonly, **options)
            self._own = factor

    def with_schur_solver(self, solver, *, p=None, q=None) -> Prepared:
        rows = self.p if p is None else permutation(p, self.n)[self.p]
        cols = rows if q is None else permutation(q, self.n, "q")[self.p]
        return prepare(self._own.with_schur_solver(solver, p=rows, q=cols), readonly=self.readonly)


@_no_backend
def prepare(factor, *, readonly: bool = True, device: Any = None) -> Prepared:
    """A solve plan for the CPU threads, or a copy of the factors on a GPU: "cuda" or "mps"."""
    if device is not None and torch.device(device).type != "cpu":
        return _to_gpu(factor, device)
    if isinstance(factor, si.ILUResult):
        return _PreparedILU(factor, readonly=readonly)
    return Prepared(factor, readonly=readonly)


def _to_gpu(factor, device) -> Any:
    from schurilu.gpu import _prepare

    return _prepare.prepare(factor, device)


_NATIVE_DTYPES = tuple(np.dtype(t) for t in (np.float32, np.float64, np.complex64, np.complex128))


def _permute(A, p):
    """A[p][:, p] with sorted indices, built row-parallel by the native module."""
    if A.dtype not in _NATIVE_DTYPES:
        B = A[p][:, p].tocsr()
        B.sort_indices()
        return B
    ptr, cols, values = csr(A, A.dtype)
    ptr, cols, values = _runtime.permute(ptr, cols, values, A.shape[0], p)
    B = type(A)((values, cols, ptr), shape=A.shape)
    B.has_sorted_indices = True
    return B


def _ilu0_on_gpu(A, nB, ordering, leaf_size, check_finite, check_stability, modified, dtype) -> Any:
    from schurilu.gpu import _ilu0

    M = _ilu0.ilu0(A, nB, modified, _dtype(dtype), ordering=ordering, leaf_size=leaf_size,
                   check_finite=check_finite)
    _warn_replaced_pivots(M.n_pivot_replaced, M.first_pivot_replaced, "ilu0")
    if check_stability:
        _warn_unstable_solve(M, "ilu0")
    return M


def _ilu(method, A, nB, ordering, leaf_size, readonly, check_finite, **options) -> Any:
    if _on_gpu(A):
        M = _ilu(method, A._matrix, nB, ordering, leaf_size, True, check_finite, **options)
        return _to_gpu(M, A.device)
    A = _array(A, matrix=True)
    dtype = options["dtype"] = get_dtype(A, _dtype(options.get("dtype")))
    # Sum duplicates in double precision, as the serial functions do. The factorization
    # checks the values and converts them to dtype; the orderings read only the pattern.
    if issparse(A):
        A = _canonical_csr(A, np.result_type(A.dtype, dtype, np.float64))
    else:
        A = _canonical_csr(A)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError("Matrix A must be square")
    nB = check_nB(nB, n)
    leaf_size = check_int(leaf_size, "leaf_size", minimum=1)
    p = None
    if ordering in ("multicolor", "nd"):
        block = A[:nB, :nB].tocsr()
        if ordering == "multicolor":
            ptr, cols, _ = csr(block, block.dtype)
            leading, _ = _runtime.multicolor(ptr, cols, nB)
        else:
            ptr, cols, _ = csr(block, block.dtype)
            leading = _runtime.nested_dissection(ptr, cols, nB, leaf_size)
        p = np.concatenate((leading, np.arange(nB, n, dtype=np.int64)))
        A = _permute(A, p)
    elif ordering != "wavefront":
        raise ValueError("ordering must be 'wavefront', 'multicolor' or 'nd'")
    setup = _Setup()
    factor = setup.build(method, A, nB=nB, check_finite=check_finite, **options)
    return _PreparedILU(factor, ordering=ordering, p=p, widths=setup.widths, readonly=readonly)


@_no_backend
def ilu0(A: _Matrix, nB: int | None = None, modified: bool = False, dtype: _DType = None,
         *, ordering: str = "wavefront", leaf_size: int = 64, readonly: bool = True,
         check_finite: bool = True, check_stability: bool = True) -> _PreparedILU:
    if _on_gpu(A):
        return _ilu0_on_gpu(A, nB, ordering, leaf_size, check_finite, check_stability,
                            modified, dtype)
    return _ilu(si.ilu0, A, nB, ordering, leaf_size, readonly, check_finite,
                modified=modified, dtype=dtype, check_stability=check_stability)


@_no_backend
def iluk(A: _Matrix, lfil: int | Sequence[int] = 1, nB: int | None = None,
         modified: bool = False, dtype: _DType = None, *, ordering: str = "wavefront",
         leaf_size: int = 64, readonly: bool = True,
         check_finite: bool = True, check_stability: bool = True) -> _PreparedILU:
    return _ilu(si.iluk, A, nB, ordering, leaf_size, readonly, check_finite, lfil=lfil,
                modified=modified, dtype=dtype, check_stability=check_stability)


@_no_backend
def ilut(A: _Matrix, droptol: float | Sequence[float] = 1e-2, lfil: int | Sequence[int] = 100,
         nB: int | None = None, modified: bool = False, dtype: _DType = None,
         drop_fill: bool = True, *, drop_row: bool = True, row_scale: str = "mean",
         drop_lower: str = "coefficient", ordering: str = "wavefront",
         leaf_size: int = 64, readonly: bool = True,
         check_finite: bool = True, check_stability: bool = True) -> _PreparedILU:
    return _ilu(si.ilut, A, nB, ordering, leaf_size, readonly, check_finite, droptol=droptol,
                lfil=lfil, modified=modified, dtype=dtype, drop_fill=drop_fill,
                drop_row=drop_row, row_scale=row_scale, drop_lower=drop_lower,
                check_stability=check_stability)


@_no_backend
def fsai0(A: _Matrix, *, repair: bool = False, readonly: bool = True,
          check_finite: bool = True) -> Prepared:
    if _on_gpu(A):
        M: Any = si.fsai0(A, repair=repair, check_finite=check_finite)
        return M
    factor = _Setup().build(si.fsai0, _array(A, matrix=True), repair=repair,
                            check_finite=check_finite)
    return Prepared(factor, readonly=readonly)


@_no_backend
def arms(A: _Matrix, nlev: int | None = None, *, readonly: bool = True,
         **options: Any) -> Prepared:
    if _on_gpu(A):
        return _to_gpu(arms(getattr(A, "_matrix"), nlev, **options), getattr(A, "device"))
    if "dtype" in options:
        options["dtype"] = _dtype(options["dtype"])
    setup = _Setup()
    factor = setup.build(si.arms, _array(A, matrix=True), nlev=nlev, **options)
    return Prepared(factor, widths=setup.widths, readonly=readonly)


class GeMSLR(Prepared):
    @_no_backend
    def __init__(self, A: _Matrix, *args: Any, readonly: bool = True, **options: Any) -> None:
        device = options.pop("device", None)
        if device is None and getattr(A, "tensors", False):
            device = getattr(A, "device", None)
        if device is not None and str(device).partition(":")[0] != "cpu":
            raise ValueError(f"schurilu.parallel runs on the CPU; use schurilu.GeMSLR for {device}")
        setup = _Setup()
        factor = setup.build(si.GeMSLR, _array(A, matrix=True), *args, **options)
        super().__init__(factor, widths=setup.widths, readonly=readonly)
