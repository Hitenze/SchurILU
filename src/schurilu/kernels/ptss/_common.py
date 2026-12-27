"""Validation and layout conversion at the optional PTSS boundary."""

from __future__ import annotations

from importlib import import_module
from math import frexp
from time import perf_counter

import numpy as np

from schurilu._params import check_int, check_real

from .._matrix import _points, _snapshot


PARAMETERS = ("length_scale", "amplitude", "noise")
_KERNELS = {"gaussian": 1, "matern32": 2, "matern52": 3, "matern": 4}
_INT_MAX = int(np.iinfo(np.int32).max)


def native(symbol):
    try:
        package = import_module("ptss")
        return getattr(package, symbol)
    except (ImportError, AttributeError, OSError) as exc:
        raise ImportError(
            f"this operation requires ptss.{symbol}. Install PTSS with its "
            "ptss_cext extension and PyTorch in the same Python environment"
        ) from exc


def integer(value, name, minimum=0):
    value = check_int(value, name, minimum)
    if value > _INT_MAX:
        raise OverflowError(f"{name} exceeds the native 32-bit index limit")
    return value


def threads(nthreads):
    return -1 if nthreads is None else integer(nthreads, "nthreads", 1)


def check_size(x, name):
    if not len(x):
        raise ValueError(f"PTSS requires nonempty {name}")
    integer(x.size, f"{name}.size")


def check_range(x, name):
    # Native kernels store the dimension in the parameter vector and form
    # unscaled squared differences in the working dtype.
    if int(x.dtype.type(x.shape[1])) != x.shape[1]:
        raise OverflowError(f"{name} dimension cannot be represented exactly in {x.dtype}")
    limit = np.sqrt(float(np.finfo(x.dtype).max) / x.shape[1]) / 2
    if np.max(np.abs(x)) >= limit:
        raise ValueError(f"rescale {name} to avoid overflowing squared distances")


def points(X, dtype, name="X"):
    x = _points(X, name)
    check_size(x, name)
    if dtype is None:
        dtype = np.float32 if x.dtype == np.float32 else np.float64
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("PTSS dtype must be float32 or float64")
    x = _snapshot(x, dtype)
    check_range(x, name)
    return x


def kernel(kind, nu, dtype):
    if not isinstance(kind, str) or kind not in _KERNELS:
        raise ValueError(f"PTSS kind must be one of {tuple(_KERNELS)}")
    options = {"kernel_type": _KERNELS[kind]}
    if kind == "matern":
        # std::cyl_bessel_k is implementation-defined at orders >= 128.
        # A non-finite Bessel value can silently turn into a zero covariance.
        if nu is not None:
            nu = check_real(nu, "nu")
        if nu is None or not 1. < nu < 128. or not 1. < dtype.type(nu) < 128.:
            raise ValueError("PTSS general Matérn requires 1 < nu < 128 in the working precision")
        options["kernel_df"] = nu
    elif nu is not None:
        raise ValueError("nu is only valid for kind='matern'")
    return options


def parameters(dtype, length_scale, amplitude, noise):
    ell = check_real(length_scale, "length_scale")
    f = check_real(amplitude, "amplitude")
    s = check_real(noise, "noise")
    limit = float(np.finfo(dtype).max)
    if not 1. / limit <= ell * ell <= limit:
        raise ValueError(f"PTSS requires a positive, well-scaled length_scale in {dtype}")
    if f * f + s > limit:
        raise ValueError(f"amplitude squared plus noise exceeds {dtype} range")
    if (s > 0. and dtype.type(s) == 0.) or (f > 0. and dtype.type(f * f) == 0.):
        raise ValueError(f"amplitude squared or noise underflows in {dtype}")
    return ell, f, s


def checked(value, shape, dtype, name="output"):
    x = np.asarray(value)
    if x.shape != shape or x.dtype != dtype:
        raise RuntimeError(f"unexpected PTSS {name} shape or dtype: {x.shape}, {x.dtype}")
    if not np.isfinite(x).all():
        raise FloatingPointError(f"non-finite PTSS {name}")
    return x


def _origin(X, Y, *, dot_products, exact_shift):
    """Pick one origin for the two sides of a native product."""
    if not (dot_products or exact_shift):
        return None
    lo, hi = X.min(axis=0), X.max(axis=0)
    if Y is not None:
        lo = np.minimum(lo, Y.min(axis=0))
        hi = np.maximum(hi, Y.max(axis=0))
    if dot_products:
        return .5 * lo.astype(float) + .5 * hi.astype(float)
    # AFN searches for neighbors by dot products even when the kernel uses
    # differences. Large offsets may also overflow after a unit change. In
    # both cases subtract only where a factor-of-two bound makes this exact.
    center = np.where(lo > .5 * hi, lo, np.where(hi < .5 * lo, hi, 0.))
    return center if center.any() else None


def _length_unit(dtype, ell):
    # Native partials use inverse third and fourth powers, with up to
    # (2*nu)**2 in the numerator. Matérn 3/2 also floors distances at 1e-30.
    limit = min(1.e24, float(np.finfo(dtype).max) ** .25 / 32.)
    if ell is None or 1. / limit <= ell <= limit:
        return 1.
    return 2. ** (frexp(ell)[1] - 1)


class Layout:
    """Keep native input arrays alive and account for adapter-side copies."""

    def __init__(self, X, kind, *, length_scale=None, afn=False, other=None, centered_like=None):
        self.X = X
        self.unit = _length_unit(X.dtype, length_scale)
        self._dot_products = X.shape[1] > 3 and kind != "matern"
        if centered_like is None:
            origin = _origin(X, other, dot_products=self._dot_products,
                             exact_shift=afn or self.unit != 1.)
        else:
            origin = centered_like.origin
        self.origin = origin
        self.native_length = None if length_scale is None else length_scale / self.unit
        self._resolution2 = None
        self._min_separation = None
        if origin is None and self.unit == 1.:
            self.data = np.require(X.T, requirements=["C", "A"])
        else:
            self.data = np.empty(X.T.shape, dtype=X.dtype)
            with np.errstate(over="ignore"):
                if origin is None:
                    np.divide(X.T, self.unit, out=self.data)
                else:
                    np.subtract(X.T, origin[:, None], out=self.data)
                    if self.unit != 1.:
                        self.data /= self.unit
            check_range(self.data.T, "scaled points")
        if self.native_length is not None:
            self.check_length(self.native_length)
        self.rhs_copy_bytes = self.result_copy_bytes = 0
        self.native_calls = 0
        self.setup_seconds = 0.

    def check_length(self, ell):
        # A squared length unit can round away in the subtraction of the
        # squared norms and inner products. GP reuses this bound at each fit.
        if not self._dot_products:
            return
        if self._resolution2 is None:
            norms = np.einsum("ij,ij->j", self.data, self.data, dtype=float)
            self._resolution2 = float(norms.max()) * float(np.finfo(self.data.dtype).eps)
        if self._resolution2 >= float(ell) ** 2:
            raise ValueError("length_scale too small for PTSS dot products, use engine='scipy'")

    def check_matern_partial(self, nu, ell, other=None):
        # Below z=1e-6 PTSS substitutes radial factors at zero. For nu<1.5
        # the omitted term decays more slowly than z, as z**(2*nu-2), and
        # the substituted factor diverges as nu approaches one.
        if nu is None or self.X.dtype.type(nu) >= 1.5:
            return
        if self._min_separation is None:
            from scipy.spatial import cKDTree

            # A matching point has the correct analytic limit. Removing
            # duplicates leaves at most one such match in a two-neighbor query.
            source = self if other is None else other
            tree = cKDTree(np.unique(source.data.T, axis=0))
            distances, _ = tree.query(self.data.T, k=2)
            distances[distances == 0.] = np.inf
            self._min_separation = float(distances.min())
        if self._min_separation * np.sqrt(2. * nu) < 1.e-6 * (float(ell) / self.unit):
            raise ValueError("distinct points too close for PTSS Matérn derivatives at nu < 1.5, "
                             "use the SciPy kernel evaluator")

    def length_partial(self, result):
        """Convert an owned native length derivative back to physical units."""
        if self.unit != 1.:
            with np.errstate(over="raise", invalid="raise"):
                np.divide(result, self.unit, out=result)

    def build(self, factory, **options):
        start = perf_counter()
        result = factory(**options)
        self.setup_seconds = perf_counter() - start
        return result

    def stats(self):
        return dict(native_setup_seconds=self.setup_seconds,
                    snapshot_bytes=self.X.nbytes,
                    point_layout_copy_bytes=0 if np.shares_memory(self.X, self.data)
                    else self.data.nbytes,
                    rhs_copy_bytes=self.rhs_copy_bytes, result_copy_bytes=self.result_copy_bytes,
                    native_apply_calls=self.native_calls)

    def rows(self, b):
        """Cast and transpose to the native format for one or more vectors."""
        x = np.asarray(b)
        n = len(self.X)
        dtype = self.X.dtype
        if x.ndim not in (1, 2) or x.shape[0] != n or x.dtype.kind not in "iuf":
            raise ValueError(f"expected a real length-{n} vector or ({n}, k) array")
        integer(x.size, "right hand side size")
        with np.errstate(over="ignore"):
            rows = np.require(x.T, dtype=dtype, requirements=["C", "A"])
        if not np.isfinite(rows).all():
            raise ValueError(f"right hand side must be finite in {dtype}")
        if rows.size and not np.shares_memory(rows, x):
            self.rhs_copy_bytes += rows.nbytes
        return rows

    def apply(self, action, b, *, count=1, vector_only=False, result_rows=None, **options):
        """Issue one block call when possible, and restore the original shape."""
        rows = self.rows(b)
        n, dtype = len(self.X), self.X.dtype
        m = n if result_rows is None else result_rows
        shape = rows.shape[:-1] + (m,)
        integer(m * (len(rows) if rows.ndim == 2 else 1), "result size")
        if not rows.size:
            empty = tuple(np.empty(shape, dtype=dtype).T for _ in range(count))
            return empty[0] if count == 1 else empty

        def invoke(a):
            result = action(a, **options)
            self.native_calls += 1
            if count == 1:
                result = (result,)
            if len(result) != count:
                raise RuntimeError("unexpected number of PTSS outputs")
            return tuple(checked(z, a.shape[:-1] + (m,), dtype) for z in result)

        # PTSS interprets (k, 1) as a single column vector, even for n == 1.
        if rows.ndim == 2 and (vector_only or n == 1):
            outputs = tuple(np.empty(shape, dtype=dtype) for _ in range(count))
            for i, row in enumerate(rows):
                for output, z in zip(outputs, invoke(row)):
                    output[i] = z
            self.result_copy_bytes += count * outputs[0].nbytes
        else:
            outputs = invoke(rows)
        return outputs[0].T if count == 1 else tuple(z.T for z in outputs)
