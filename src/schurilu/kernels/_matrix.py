"""Blockwise kernel matrices with a SciPy LinearOperator interface."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union, overload

import numpy as np
from scipy.sparse.linalg import LinearOperator

from schurilu._params import check_int, check_real

from ._custom import CustomKernel
from ._radial import KINDS, signal, signal_with_length

if TYPE_CHECKING:
    from schurilu.distributed import RowLayout
    from ._distributed import DistributedKernel


def _points(value, name):
    if getattr(value, "requires_grad", False):
        raise ValueError(f"{name} must be detached from autograd")
    a = np.asarray(value)
    if a.ndim != 2 or not a.shape[1]:
        raise ValueError(f"{name} must have shape (n, d) with d positive")
    if a.dtype.kind not in "fiu":
        raise TypeError(f"{name} must consist of real numbers")
    return a


def _snapshot(a, dtype):
    with np.errstate(over="ignore"):
        a = np.asarray(a, dtype=dtype)
    if not np.isfinite(a).all():
        raise ValueError(f"points must be finite in {dtype}")
    # A bytes owner keeps the snapshot read-only even after setflags().
    return np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape)


def _length(value, d, dtype):
    if getattr(value, "requires_grad", False):
        raise ValueError("length_scale must be detached from autograd")
    a = np.asarray(value)
    if a.ndim == 0:
        length = check_real(a.item(), "length_scale")
        if 0. < length <= float(np.finfo(dtype).max) and dtype.type(length) > 0.:
            return length
    elif a.shape == (d,) and a.dtype.kind in "fiu":
        scales = _snapshot(a, dtype)
        if (scales > 0.).all():
            return scales
    raise ValueError(f"length_scale must be positive and representable in {dtype}, "
                     f"as a scalar or a vector of shape ({d},)")


def _axis(axis, d):
    j = check_int(axis, "axis")
    if j >= d:
        raise ValueError(f"axis must be less than {d}")
    return j


def _indices(idx, n):
    if isinstance(idx, slice):
        return np.arange(*idx.indices(n), dtype=np.intp)
    a = np.asarray(idx)
    if a.dtype.kind == "b":
        if a.shape != (n,):
            raise IndexError(f"boolean mask must have length {n}")
        return np.flatnonzero(a)
    a = np.atleast_1d(a)
    if a.ndim != 1:
        raise IndexError("indices must be one-dimensional")
    if not a.size:
        return np.empty(0, dtype=np.intp)
    if a.dtype.kind not in "iu" or (a >= n).any() or (a.dtype.kind == "i" and (a < -n).any()):
        raise IndexError(f"expected integer indices in [-{n}, {n})")
    return a.astype(np.intp, copy=False) % n


class _ParameterSnapshot:
    """A cache, evaluator or factor may keep a reference to the original operator."""

    def _check_assignment(self, name):
        if not name.startswith("_") and name in self.__dict__:
            raise AttributeError(f"{name} is read-only, use with_params()")

    def __setattr__(self, name, value):
        self._check_assignment(name)
        super().__setattr__(name, value)

    def __delattr__(self, name):
        self._check_assignment(name)
        super().__delattr__(name)


def on_vectors(product, n, x):
    """Apply a product with columns to vectors (..., n), as SciPy 1.18 passes them.

    Older versions of SciPy pass one vector or one column.
    """
    x = np.asarray(x)
    if x.ndim < 2 or x.shape == (n, 1):
        return product(x)
    out = product(x.reshape(-1, n).T)
    return out.T.reshape(x.shape[:-1] + (len(out),))


def on_matrices(product, x):
    """Apply a product with columns to matrices (..., n, k)."""
    x = np.asarray(x)
    if x.ndim < 3:
        return product(x)
    x = np.moveaxis(x, -2, 0)
    out = product(x.reshape(len(x), -1))
    return np.moveaxis(out.reshape((len(out),) + x.shape[1:]), 0, -2)


class KernelOperator(_ParameterSnapshot, LinearOperator):
    """A real CPU covariance or cross-covariance matrix, evaluated by tiles.

    X and Y have shape (number of points, number of coordinates). If Y is
    omitted, K = amplitude**2 * k(X, X) + noise * I. Passing Y explicitly
    computes a cross-covariance, even if Y is X. Noise is a variance.

    The default precision is float32 for float32 point sets and float64
    otherwise. The block size bounds both dimensions of each evaluated tile.
    cached() stores the matrix, up to an explicit limit in bytes.
    """

    def __init__(self, X, Y=None, *, kind: Union[str, CustomKernel] = "gaussian",
                 length_scale: Any = 1.,
                 amplitude: float = 1., noise: float = 0., dtype=None,
                 block_size: int = 512, engine: str = "scipy", compile: bool = False,
                 direct: Optional[bool] = None, nu: Optional[float] = None):
        x = _points(X, "X")
        y = x if Y is None else _points(Y, "Y")
        if x.shape[1] != y.shape[1]:
            raise ValueError("X and Y must have the same number of coordinates")
        if dtype is None:
            dtype = np.float32 if x.dtype == y.dtype == np.float32 else np.float64
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("kernel dtype must be float32 or float64")
        if isinstance(kind, CustomKernel):
            if engine != kind.engine:
                raise ValueError(f"{kind.name} requires engine={kind.engine!r}")
            if dtype not in kind.dtypes:
                raise TypeError(f"{kind.name} does not support {dtype}")
            if compile or direct is not None:
                raise ValueError("compile and direct apply only to built-in kernels")
        elif not isinstance(kind, str) or kind not in KINDS:
            raise ValueError(f"kind must be a CustomKernel or one of {KINDS}")
        if kind == "matern":
            if nu is None or check_real(nu, "nu") <= 0.:
                raise ValueError("kind='matern' requires positive nu")
            if engine != "scipy":
                raise ValueError("general Matérn requires engine='scipy'")
            nu = float(nu)
        elif nu is not None:
            raise ValueError("nu applies only to kind='matern'")
        self.nu = nu
        if engine not in ("scipy", "torch"):
            raise ValueError("engine must be 'scipy' or 'torch'")
        if not isinstance(compile, bool) or (direct is not None and not isinstance(direct, bool)):
            raise TypeError("compile and direct must be booleans")
        if engine == "scipy" and (compile or direct is not None):
            raise ValueError("compile and direct apply only to the torch engine")
        self.kind = kind
        self.block_size = check_int(block_size, "block_size", 1)
        self.length_scale = _length(length_scale, x.shape[1], dtype)
        self.amplitude = check_real(amplitude, "amplitude")
        self.noise = check_real(noise, "noise")
        limit = float(np.finfo(dtype).max)
        if self.amplitude * self.amplitude + self.noise > limit:
            raise ValueError(f"amplitude squared plus noise exceeds {dtype} range")
        if Y is not None and self.noise != 0.:
            raise ValueError("cross-covariances do not include observation noise")
        self.engine = engine
        self.compile = compile
        self.X = _snapshot(x, dtype)
        self.Y = self.X if Y is None else _snapshot(y, dtype)
        self._direct = direct
        self._torch: Any = None
        self._derivative: Optional[str] = None
        self._axis: Any = None
        self._cache: Optional[np.ndarray] = None
        super().__init__(dtype=dtype, shape=(len(x), len(y)))
        if self.engine == "torch":
            try:
                from ._torch import TorchEvaluator
            except ModuleNotFoundError as exc:
                if exc.name != "torch":
                    raise
                raise ImportError("Install schurilu[parallel] to use the torch engine") from exc
            if not isinstance(kind, CustomKernel):
                self._torch = TorchEvaluator(self, direct)

    def __setstate__(self, state):
        # Newer SciPy versions define it too.
        getattr(super(), "__setstate__", self.__dict__.update)(state)
        # Unpickled arrays are writable.
        if isinstance(self.length_scale, np.ndarray):
            self.length_scale.setflags(write=False)
        if self.X.flags.writeable:
            same = self.X is self.Y
            X = _snapshot(self.X, self.dtype)
            self.__dict__.update(X=X, Y=X if same else _snapshot(self.Y, self.dtype))
            if self._cache is not None and self.engine != "torch":
                self._cache.setflags(write=False)

    @property
    def direct(self) -> bool:
        return self._torch is None or self._torch.direct

    @property
    def is_self(self) -> bool:
        return self.X is self.Y

    @property
    def is_symmetric(self) -> bool:
        if isinstance(self.kind, CustomKernel):
            if self._derivative == "noise":
                return self.is_self
            if not self.kind.symmetric:
                return False
            if self._derivative == "xy":
                return self.is_self and self._axis[0] == self._axis[1]
            # Nothing is known about a derivative with a name of the user's own.
            if self._derivative not in (None, "amplitude", "length_scale"):
                return False
        return self.is_self and self._derivative not in ("x", "y")

    @property
    def storage(self) -> str:
        return "cached" if self._cache is not None else "blocked"

    @property
    def cache_bytes(self) -> int:
        """Bytes in the persistent matrix cache, excluding snapshots and workspace."""
        return 0 if self._cache is None else self._cache.nbytes

    @property
    def derivative_name(self) -> Optional[str]:
        return self._derivative

    @property
    def derivative_axis(self):
        return self._axis

    @property
    def derivative_names(self):
        if self._derivative is not None:
            return ()
        if isinstance(self.kind, CustomKernel):
            return ("amplitude", "noise", *self.kind.derivatives)
        names = ["length_scale", "amplitude", "noise"]
        if self.nu is None or self.nu > .5:
            names.extend(("x", "y"))
        if self.nu is None or self.nu > 1.:
            names.append("xy")
        return tuple(names)

    def _validate_derivative(self, name, axis):
        if name not in self.derivative_names:
            raise ValueError(f"unsupported derivative {name!r}, available {self.derivative_names}")
        d = self.X.shape[1]
        if name == "xy":
            if not isinstance(axis, (tuple, list)) or len(axis) != 2:
                raise ValueError("the xy derivative requires axis=(i, j)")
            axis = (_axis(axis[0], d), _axis(axis[1], d))
        elif name in ("x", "y") or (name == "length_scale" and np.ndim(self.length_scale)):
            axis = _axis(axis, d)
        elif axis is not None:
            raise ValueError(f"{name} is a scalar parameter and takes no axis")
        return axis

    def derivative(self, name: str, *, axis=None) -> KernelOperator:
        """Return a blocked operator for a physical parameter or coordinate partial.

        Use axis=i for per-coordinate length scales or the first argument
        ('x') or second argument ('y'). Use axis=(i, j) for 'xy'.
        """
        axis = self._validate_derivative(name, axis)
        other = copy(self)
        other._cache = None
        other._derivative = name
        other._axis = axis
        if self._torch is not None and name in ("length_scale", "x", "y", "xy"):
            other._torch = self._torch.for_partials(self)
        return other

    def _options(self):
        return dict(kind=self.kind, length_scale=self.length_scale,
                    amplitude=self.amplitude, noise=self.noise, dtype=self.dtype,
                    block_size=self.block_size, engine=self.engine, compile=self.compile,
                    direct=self._direct, nu=self.nu)

    def with_params(self, **changes) -> KernelOperator:
        """Return an updated operator without a cache."""
        options = self._options()
        if changes.get("engine") == "scipy":
            options.update(compile=False, direct=None)
        if changes.get("kind", self.kind) != "matern":
            options.update(nu=None)
        options.update(changes)
        updated = KernelOperator(self.X, None if self.is_self else self.Y, **options)
        if self._derivative is not None:
            updated = updated.derivative(self._derivative, axis=self._axis)
        return updated

    @property
    def _diagonal_shift(self):
        if not self.is_self:
            return 0.
        return self.noise if self._derivative is None else float(self._derivative == "noise")

    def _signal(self, rows, cols):
        if isinstance(self.kind, CustomKernel):
            return self.kind._block(self, rows, cols)
        if self._torch is not None:
            return self._torch.signal(rows, cols, self._derivative, self._axis)
        return signal(self.X[rows], self.Y[cols], self.kind, self.length_scale,
                      self.amplitude, self._derivative, self.dtype, axis=self._axis, nu=self.nu)

    def _block_tile(self, rows, cols, include_noise):
        tile = self._signal(rows, cols)
        if include_noise and self._diagonal_shift:
            tile[rows[:, None] == cols[None, :]] += self._diagonal_shift
        return tile

    def block(self, rows, cols, *, include_noise: bool = True) -> np.ndarray:
        """Return a copy of the Cartesian submatrix, including repeated indices."""
        i, j = _indices(rows, self.shape[0]), _indices(cols, self.shape[1])
        if self._cache is not None and (include_noise or self._diagonal_shift == 0.):
            return self._cache[np.ix_(i, j)]
        # Each evaluator returns independent writable storage, including
        # custom callbacks that reuse their own buffers. Keep that storage
        # for a single tile instead of copying a second full output.
        step = self.block_size
        if 0 < len(i) <= step and 0 < len(j) <= step:
            return self._block_tile(i, j, include_noise)
        # Bound temporaries even for a large explicitly requested submatrix.
        out = np.empty((len(i), len(j)), dtype=self.dtype)
        for p in range(0, len(i), step):
            for q in range(0, len(j), step):
                rid, cid = i[p:p+step], j[q:q+step]
                out[p:p+step, q:q+step] = self._block_tile(rid, cid, include_noise)
        return out

    def _length_tile(self, i, j, include_noise):
        if self._torch is not None:
            value, partial = self._torch.signal_with_length(i, j)
        else:
            value, partial = signal_with_length(self.X[i], self.Y[j], self.kind,
                                                self.length_scale, self.amplitude, self.dtype)
        if include_noise and self._diagonal_shift:
            value[i[:, None] == j[None, :]] += self._diagonal_shift
        return value, partial

    def block_with_derivative(self, rows, cols, name: str = "length_scale", *, axis=None,
                              include_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Return independent Cartesian blocks of the covariance and one partial.

        Select the partial as in derivative(). The noise flag applies to both
        outputs. Direct scalar length partials can share distances and exponentials.
        """
        if (self._cache is not None or not self.direct or self._derivative is not None
                or self.kind not in ("gaussian", "matern32", "matern52")
                or name != "length_scale" or axis is not None or np.ndim(self.length_scale)):
            derivative = self.derivative(name, axis=axis)
            return (self.block(rows, cols, include_noise=include_noise),
                    derivative.block(rows, cols, include_noise=include_noise))

        i, j = _indices(rows, self.shape[0]), _indices(cols, self.shape[1])
        step = self.block_size
        if len(i) and len(j) and max(len(i), len(j)) <= step:
            return self._length_tile(i, j, include_noise)
        value = np.empty((len(i), len(j)), dtype=self.dtype)
        partial = np.empty_like(value)
        for p in range(0, len(i), step):
            for q in range(0, len(j), step):
                v, d = self._length_tile(i[p:p+step], j[q:q+step], include_noise)
                value[p:p+step, q:q+step] = v
                partial[p:p+step, q:q+step] = d
        return value, partial

    def local_blocks(self, indices, *, include_noise: bool = False) -> np.ndarray:
        """Signal blocks for (batch, k) neighborhoods, as a (batch, k, k) array."""
        if not self.is_self:
            raise ValueError("local_blocks requires a self-covariance")
        ids = np.asarray(indices)
        if ids.ndim != 2 or ids.dtype.kind not in "iu":
            raise IndexError("indices must be a two-dimensional integer array")
        ids = _indices(ids.ravel(), self.shape[0]).reshape(ids.shape)
        shape = (*ids.shape, ids.shape[1])
        if not ids.size:
            return np.empty(shape, dtype=self.dtype)
        if self._cache is not None and (include_noise or self._diagonal_shift == 0.):
            return self._cache[ids[:, :, None], ids[:, None, :]]
        if self._torch is not None:
            # Large batches go in parts of 16 tiles to bound the workspace.
            width = ids.shape[1]
            step = max(1, 16 * self.block_size**2 // (width * max(width, self.X.shape[1])))
            out = self._torch.local_blocks(ids[:step], self._derivative, self._axis)
            if step < len(ids):
                first, out = out, np.empty(shape, dtype=self.dtype)
                out[:step] = first
                for i in range(step, len(ids), step):
                    out[i:i + step] = self._torch.local_blocks(ids[i:i + step], self._derivative,
                                                               self._axis)
            if include_noise and self._diagonal_shift:
                out[ids[:, :, None] == ids[:, None, :]] += self._diagonal_shift
            return out
        out = np.empty(shape, dtype=self.dtype)
        if not isinstance(self.kind, CustomKernel) and ids.shape[1] <= self.block_size:
            # Bound each temporary by a tile or a single gathered neighborhood.
            width = ids.shape[1]
            step = max(1, self.block_size**2 // (width * max(width, self.X.shape[1])))
            for start in range(0, len(ids), step):
                rows = ids[start:start + step]
                x = self.X[rows]
                values = signal(x, x, self.kind, self.length_scale, self.amplitude,
                                self._derivative, self.dtype, axis=self._axis, nu=self.nu)
                if include_noise and self._diagonal_shift:
                    values[rows[:, :, None] == rows[:, None, :]] += self._diagonal_shift
                out[start:start + step] = values
            return out
        for i, row in enumerate(ids):
            out[i] = self.block(row, row, include_noise=include_noise)
        return out

    def diag(self) -> np.ndarray:
        """Return the main diagonal, of length min(n, m) for cross-covariances."""
        if self._cache is not None:
            return self._cache.diagonal().copy()
        n = min(self.shape)
        if isinstance(self.kind, CustomKernel):
            # Nonstationary kernels need not be constant on the diagonal.
            out = np.empty(n, dtype=self.dtype)
            for i in range(0, n, self.block_size):
                rows = slice(i, min(i + self.block_size, n))
                out[rows] = self._signal(rows, rows).diagonal()
            out += self._diagonal_shift
            return out
        if self.is_self:
            if self._derivative == "xy" and n:
                return np.full(n, self._signal(slice(1), slice(1))[0, 0], dtype=self.dtype)
            v = {"amplitude": 2. * self.amplitude, None: self.amplitude * self.amplitude}
            # Round the signal before the noise is added, as in the tiles.
            out = np.full(n, v.get(self._derivative, 0.), dtype=self.dtype)
            out += self._diagonal_shift
            return out
        return signal(self.X[:n], self.Y[:n], self.kind, self.length_scale,
                      self.amplitude, self._derivative, self.dtype, axis=self._axis,
                      nu=self.nu, paired=True)

    def _tiles(self):
        n, m = self.shape
        step = self.block_size
        for i in range(0, n, step):
            rows = slice(i, i + step)
            for j in range(0, i + 1 if self.is_symmetric else m, step):
                cols = slice(j, j + step)
                if self._cache is None:
                    v = self._signal(rows, cols)
                    if i == j and self._diagonal_shift:
                        v.reshape(-1)[::len(v) + 1] += self._diagonal_shift
                else:
                    v = self._cache[rows, cols]
                yield rows, cols, v

    def _build_cache(self, limit):
        needed = self.shape[0] * self.shape[1] * self.dtype.itemsize
        if needed > check_int(limit, "max_bytes"):
            raise MemoryError(f"kernel matrix requires {needed} bytes, limit is {limit}")
        out = np.empty(self.shape, dtype=self.dtype)
        for i, j, tile in self._tiles():
            out[i, j] = tile
            if self.is_symmetric and i != j:
                out[j, i] = tile.T
        if self.engine != "torch":
            out.setflags(write=False)
        return out

    def cached(self, *, max_bytes: int) -> KernelOperator:
        """Build a bounded dense cache without changing the original operator."""
        if self._cache is not None and check_int(max_bytes, "max_bytes") >= self.cache_bytes:
            return self
        other = copy(self)
        other._cache = self._build_cache(max_bytes)
        return other

    def _product(self, rhs, transpose):
        x = np.asarray(rhs)
        if x.dtype.kind not in "iufc" or not np.isfinite(x).all():
            raise ValueError("right hand side must be finite and numeric")
        b = x[:, None] if x.ndim == 1 else x
        n = self.shape[int(transpose)]
        dtype = np.result_type(self.dtype, x.dtype)
        if self._derivative == "noise":
            if self.is_self:
                return x.astype(dtype, copy=True)
            return np.zeros((n,) + x.shape[1:], dtype=dtype)
        if self.engine == "torch" and dtype.char in "fdFD":
            from ._torch import TorchEvaluator

            result = TorchEvaluator.product(self, b, dtype, transpose)
            return result[:, 0] if x.ndim == 1 else result
        if self._cache is not None:
            return (self._cache.T if transpose else self._cache) @ x
        out = np.zeros((n, b.shape[1]), dtype=dtype)
        if b.size:
            for i, j, tile in self._tiles():
                if transpose:
                    i, j, tile = j, i, tile.T
                out[i] += tile @ b[j]
                if self.is_symmetric and i != j:
                    out[j] += tile.T @ b[i]
        return out[:, 0] if x.ndim == 1 else out

    def _matvec(self, x):
        return on_vectors(lambda b: self._product(b, False), self.shape[1], x)

    def _matmat(self, X):
        return on_matrices(lambda b: self._product(b, False), X)

    def _rmatvec(self, x):
        return on_vectors(lambda b: self._product(b, True), self.shape[0], x)

    def _rmatmat(self, X):
        return on_matrices(lambda b: self._product(b, True), X)


@overload
def matrix(X, Y=None, *, kind: Union[str, CustomKernel] = ..., length_scale: Any = ...,
           amplitude: float = ..., noise: float = ..., nu: Optional[float] = ..., dtype=...,
           block_size: int = ..., engine: str = ..., compile: bool = ...,
           direct: Optional[bool] = ..., layout: None = ..., column_layout: None = ...,
           exchange: str = ...) -> KernelOperator: ...


@overload
def matrix(X, Y=None, *, kind: Union[str, CustomKernel] = ..., length_scale: Any = ...,
           amplitude: float = ..., noise: float = ..., nu: Optional[float] = ..., dtype=...,
           block_size: int = ..., engine: str = ..., compile: bool = ...,
           direct: Optional[bool] = ..., layout: RowLayout,
           column_layout: Optional[RowLayout] = ..., exchange: str = ...) -> DistributedKernel: ...


def matrix(X, Y=None, *, kind: Union[str, CustomKernel] = "gaussian", length_scale: Any = 1.,
           amplitude: float = 1., noise: float = 0., nu: Optional[float] = None, dtype=None,
           block_size: int = 512, engine: str = "scipy", compile: bool = False,
           direct: Optional[bool] = None, layout=None, column_layout=None,
           exchange: str = "ring") -> Any:
    """Kernel matrix of the points X, or cross-covariance of X and Y.

    X and Y have shape (points, coordinates). The options are those of
    KernelOperator. With a RowLayout, X holds the points of the calling
    process and the result is a RowOperator. `column_layout` then describes
    the points Y if their layout differs from that of X.
    """
    options: Any = dict(kind=kind, length_scale=length_scale, amplitude=amplitude,
                        noise=noise, nu=nu, dtype=dtype, block_size=block_size,
                        engine=engine, compile=compile, direct=direct)
    if layout is None:
        if exchange != "ring" or column_layout is not None:
            raise ValueError("exchange and column_layout apply only with a layout")
        return KernelOperator(X, Y, **options)
    from ._distributed import DistributedKernel
    return DistributedKernel(X, Y, layout=layout, column_layout=column_layout,
                             exchange=exchange, **options)
