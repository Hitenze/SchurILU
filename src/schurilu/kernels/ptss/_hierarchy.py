"""Single-process PTSS H², HSS and kernel Schur complement operators."""

from __future__ import annotations

from math import frexp
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from schurilu._params import check_real

from .._matrix import _indices
from ._common import (
    PARAMETERS, Layout, integer, kernel, native, parameters, points, threads,
)


def _axis(axis, d):
    if axis is None:
        raise ValueError("a coordinate axis is required")
    axis = integer(axis, "axis")
    if axis >= d:
        raise ValueError(f"axis must be less than {d}")
    return axis


class _Hierarchy(LinearOperator):
    """Share the native tree between views that require only a scalar change."""

    engine = "ptss"
    is_self = True
    storage: str
    derivative_names: tuple

    def __init__(self, layout, backend, options, *, role="kernel", derivative=None, axis=None):
        self._layout = layout
        self._options = MappingProxyType(options)
        self._backend = backend
        self.X = self.Y = layout.X
        self.kind = options["kind"]
        self.length_scale = options["length_scale"]
        self.amplitude = options["amplitude"]
        self.noise = options["noise"]
        self.nu = options["nu"]
        self.leaf_size = options["leaf_size"]
        self.compression_tol = options["compression_tol"]
        self.role = role
        self.derivative_name = derivative
        self.axis = axis
        if derivative is not None or role == "schur":
            self.derivative_names = ()
        super().__init__(dtype=self.X.dtype, shape=(len(self.X), len(self.X)))
        self._ready = True

    def __setattr__(self, name, value):
        if not name.startswith("_") and getattr(self, "_ready", False):
            raise AttributeError(f"{name} is read-only, use with_params()")
        super().__setattr__(name, value)

    @property
    def _shift(self):
        return self.noise if self.derivative_name is None else float(self.derivative_name == "noise")

    @property
    def capabilities(self):
        ops = {"matvec", "matmat", "rmatvec", "rmatmat", "block", "diag"}
        if self.derivative_names:
            ops.add("derivative")
        if self.is_symmetric:
            ops.add("symmetric")
        return frozenset(ops)

    def storage_stats(self):
        """Adapter copies and native setup time, plus HSS payload when available."""
        stats = self._layout.stats()
        if self.storage == "hss":
            stats.update(self._backend.storage_stats())
        else:
            stats["total_representation_bytes"] = None
        return stats

    def with_params(self, **changes):
        """Build a new hierarchy with updated parameters."""
        options = dict(self._options, **changes)
        if self.role == "schur":
            return schur_hss(self.X, axis=self.axis, **options)[1]
        updated = hierarchical_matrix(self.X, storage=self.storage, **options)
        if self.derivative_name is not None:
            return updated.derivative(self.derivative_name, axis=self.axis)
        return updated

    def block(self, rows, cols, *, include_noise=True):
        """Extract entries of the represented matrix using bounded batches of columns."""
        i, j = _indices(rows, self.shape[0]), _indices(cols, self.shape[1])
        out = np.empty((len(i), len(j)), dtype=self.dtype)
        if not i.size:
            return out
        for start in range(0, len(j), 32):
            indices = j[start:start + 32]
            z = np.zeros((self.shape[0], len(indices)), dtype=self.dtype, order="F")
            z[indices, np.arange(len(indices))] = 1.
            data = (self @ z)[i]
            if not include_noise and self._shift:
                # Subtracting a large shift loses the whole signal diagonal.
                # The diagonal leaves are exact for both kernel hierarchies.
                diagonal = self.amplitude ** 2 if self.derivative_name is None else 0.
                data[i[:, None] == indices] = diagonal
            out[:, start:start + len(indices)] = data
        return out

    def diag(self):
        """Return the diagonal, including the shift. Schur uses selector products."""
        if self.role != "schur" and self.derivative_name != "xy":
            value = {None: self.amplitude ** 2, "amplitude": 2 * self.amplitude}
            return np.full(len(self.X), value.get(self.derivative_name, 0.) + self._shift,
                           dtype=self.dtype)
        d = np.empty(len(self.X), dtype=self.dtype)
        for i in range(0, len(d), 32):
            s = slice(i, i + 32)
            d[s] = self.block(s, s).diagonal()
        return d

    def _view(self, name, axis=None):
        return type(self)(self._layout, self._backend, self._options,
                          derivative=name, axis=axis)


class H2Operator(_Hierarchy):
    """Symmetric H² matrix with native block parameter derivatives."""

    storage = "h2"
    is_symmetric = True
    derivative_names = PARAMETERS

    def _matvec(self, b):
        if self.derivative_name is None:
            return self._layout.apply(self._backend.matmul, b)
        values = self._gradients(b)
        return values[1 + PARAMETERS.index(self.derivative_name)]

    _matmat = _rmatvec = _rmatmat = _matvec

    def with_grad(self, b):
        """Apply K and its length_scale, amplitude and noise partials, in that order."""
        if self.derivative_name is not None:
            raise ValueError("second parameter derivatives are unavailable")
        return self._gradients(b)

    def _gradients(self, b):
        need_length = self.derivative_name in (None, "length_scale")
        if need_length and self.amplitude:
            self._layout.check_matern_partial(self.nu, self.length_scale)
        values = self._layout.apply(self._backend.matmul_grad, b, count=4)
        if need_length:
            self._layout.length_partial(values[1])
        return values

    def derivative(self, name, *, axis=None):
        """Return one of the three physical parameter derivative operators."""
        if name not in self.derivative_names or axis is not None:
            raise ValueError(f"H² supports scalar derivatives {self.derivative_names}")
        return self._view(name)


class HSSOperator(_Hierarchy):
    """HSS product and lazy ULV solve on the *compressed* representation."""

    storage = "hss"
    accepts_blocks = True
    derivative_names = ("amplitude", "noise", "x", "y", "xy")
    # PTSS separately compresses the two halves. Always use the actual transpose.
    is_symmetric = False

    @property
    def _scale(self):
        if self.derivative_name == "amplitude":
            return 2 * self.amplitude
        return 0. if self.derivative_name == "noise" else self.amplitude ** 2

    @property
    def capabilities(self):
        ops = super().capabilities
        if (self._scale != 0.) != (self._shift != 0.):
            ops = ops.union({"solve"})
        return ops

    def _scale_result(self, y, *, inverse=False):
        # Under x = unit * u each coordinate derivative contributes 1/unit.
        # Both C and E B^-1 E.T have degree two. Combine powers before
        # applying them so amplitude²/unit² need not fit the working dtype.
        degree = 2 if self.role == "schur" or self.derivative_name == "xy" else int(
            self.derivative_name in ("x", "y"))
        if self._layout.unit == 1. or not degree:
            if inverse:
                y /= self._scale
            else:
                y *= self._scale
        else:
            factor, power = frexp(self._scale)
            power -= degree * (frexp(self._layout.unit)[1] - 1)
            if inverse:
                factor, power = .5 / factor, 1 - power
            y *= factor
            np.ldexp(y, power, out=y)
        return y

    def _apply(self, b, trans):
        rhs = self._layout.rows(b).T
        with np.errstate(over="raise", invalid="raise"):
            if not self._scale:
                return self._shift * rhs
            y = self._layout.apply(self._backend.matvec, rhs, vector_only=True, trans=trans)
            self._scale_result(y)
            if self._shift:
                y += self._shift * rhs
            return y

    def _matvec(self, b):
        return self._apply(b, 0)

    _matmat = _matvec

    def _rmatvec(self, b):
        return self._apply(b, 1)

    _rmatmat = _rmatvec

    def solve(self, b):
        """Solve each RHS, reusing the native ULV plan after the first call."""
        if not self._scale:
            if not self._shift:
                raise np.linalg.LinAlgError("zero HSS operator")
            with np.errstate(over="raise", invalid="raise"):
                return self._layout.rows(b).T / self._shift
        if self._shift:
            raise NotImplementedError("PTSS ULV cannot factor a shifted HSS matrix")
        with np.errstate(over="raise", invalid="raise"):
            y = self._layout.apply(self._backend.solve, b, vector_only=True)
            return self._scale_result(y, inverse=True)

    def derivative(self, name, *, axis=None):
        """Scale a tree or build a new HSS tree for a coordinate partial."""
        if name not in self.derivative_names:
            raise ValueError(f"available HSS derivatives {self.derivative_names}")
        if name in ("amplitude", "noise"):
            if axis is not None:
                raise ValueError(f"{name} takes no axis")
            return self._view(name)
        d = self.X.shape[1]
        if name == "xy":
            if not isinstance(axis, (tuple, list)) or len(axis) != 2:
                raise ValueError("the xy derivative requires axis=(i, j)")
            axis = (_axis(axis[0], d), _axis(axis[1], d))
        else:
            axis = _axis(axis, d)
        return _build(self.X, derivative=name, axis=axis, **self._options)


def _build(X, *, kind="gaussian", length_scale=1., amplitude=1., noise=0., dtype=None,
           nu=None, compression_tol=1e-6, leaf_size=64, nthreads=None, impl="serial",
           storage="hss", derivative=None, axis=None, schur=False) -> Any:
    x = points(X, dtype)
    if storage == "h2" and x.shape[1] > 3:
        raise ValueError("PTSS H² supports 1 to 3 coordinates")
    if impl not in ("serial", "omp_v1") or (storage == "h2" and impl != "serial"):
        raise ValueError("impl='omp_v1' is only available for HSS, otherwise use 'serial'")
    if schur:
        axis = _axis(axis, x.shape[1])
    kt = kernel(kind, nu, x.dtype)
    ell, f, s = parameters(x.dtype, length_scale, amplitude, noise)
    if schur and (s != 0. or f == 0.):
        raise ValueError("Schur HSS requires noise=0 and positive amplitude")
    tol = check_real(compression_tol, "compression_tol")
    if tol >= 1. or x.dtype.type(tol) == 0.:
        raise ValueError("compression_tol must lie in (0, 1) in the working precision")
    leaf = integer(leaf_size, "leaf_size", 1)
    nt = threads(nthreads)
    options = dict(kind=kind, length_scale=ell, amplitude=f, noise=s, dtype=x.dtype, nu=nu,
                   compression_tol=tol, leaf_size=leaf, nthreads=nthreads, impl=impl)
    layout = Layout(x, kind, length_scale=ell)
    if f and (schur or derivative):
        layout.check_matern_partial(nu, ell)
    if storage == "h2":
        h2mat = layout.build(native("krnlmat").setup, data=layout.data, use_h2=1,
                             l=layout.native_length, f=f, s=s, h2_tol=tol, h2_leaf_nmax=leaf,
                             nthreads=nt, **kt)
        return H2Operator(layout, h2mat, options)
    args = dict(coord=layout.data, l=layout.native_length, blk_size=leaf, tol=tol,
                impl=impl, nthreads=nt, **kt)
    if schur:
        b, complement = layout.build(native("build_schur_B_and_S"), **args,
                                     deriv_dim_i=axis, deriv_dim_j=axis)
        return (HSSOperator(layout, b, options),
                HSSOperator(layout, complement, options, role="schur", axis=axis))
    if derivative:
        i, j = axis if derivative == "xy" else (axis, 0)
        args.update(deriv_type=("x", "y", "xy").index(derivative),
                    deriv_dim_i=i, deriv_dim_j=j)
    hssmat = layout.build(native("HSSMatrix"), **args)
    return HSSOperator(layout, hssmat, options, derivative=derivative, axis=axis)


def hierarchical_matrix(X, Y=None, *, storage, kind="gaussian", length_scale=1.,
                        amplitude=1., noise=0., dtype=None, nu=None, compression_tol=1e-6,
                        leaf_size=64, nthreads=None, impl="serial", engine="ptss"):
    """Build an explicitly selected PTSS H² or HSS covariance matrix."""
    if storage not in ("h2", "hss") or engine != "ptss":
        raise ValueError("use storage='h2' or 'hss' with the ptss engine")
    if Y is not None:
        raise ValueError("PTSS hierarchies require a self-covariance, omit Y")
    return _build(X, storage=storage, kind=kind, length_scale=length_scale,
                  amplitude=amplitude, noise=noise, dtype=dtype, nu=nu,
                  compression_tol=compression_tol, leaf_size=leaf_size,
                  nthreads=nthreads, impl=impl)


def h2(X, **options) -> H2Operator:
    """Build an H² covariance matrix for one to three coordinates."""
    return hierarchical_matrix(X, storage="h2", **options)


def hss(X, **options) -> HSSOperator:
    """Build an HSS covariance matrix. ULV is available without a shift."""
    return hierarchical_matrix(X, storage="hss", **options)


def schur_hss(X, *, axis=0, kind="matern52", length_scale=1., amplitude=1., noise=0.,
              dtype=None, nu=None, compression_tol=1e-6, leaf_size=64, nthreads=None,
              impl="serial"):
    """Build B and S = C - E B^-1 E.T for one coordinate axis.

    B is the covariance, E its X partial and C its mixed XY partial. The
    serial build avoids a dense S. PTSS omp_v1 uses about 2*n*n work values.
    """
    return _build(X, kind=kind, length_scale=length_scale, amplitude=amplitude, noise=noise,
                  dtype=dtype, nu=nu, compression_tol=compression_tol, leaf_size=leaf_size,
                  nthreads=nthreads, impl=impl, axis=axis, schur=True)
