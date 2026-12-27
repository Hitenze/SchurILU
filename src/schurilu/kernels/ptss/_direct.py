"""Uncompressed, on-demand PTSS products for self and cross covariances."""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .._matrix import KernelOperator, _ParameterSnapshot, _points, matrix
from ._common import (
    PARAMETERS, Layout, check_range, check_size, kernel, native, parameters, threads,
)


class DirectOperator(_ParameterSnapshot, LinearOperator):
    """A local PTSS kernel product with indexed access through the SciPy evaluator.

    Use `direct(X, Y, ...)` or `matrix(X, Y, engine="ptss")`. The optional
    second set describes distinct samples, even if coordinates are identical.
    """

    def __init__(self, X, Y=None, *, kind="gaussian", length_scale=1., amplitude=1.,
                 noise=0., dtype=None, nu=None, block_size=512, nthreads=None):
        x = _points(X, "X")
        y = None if Y is None else _points(Y, "Y")
        check_size(x, "X")
        if y is not None:
            check_size(y, "Y")
        if np.ndim(length_scale) != 0:
            raise ValueError("PTSS direct requires a scalar length_scale")
        # Share one immutable snapshot with the indexed reference operations.
        ref = self._reference = KernelOperator(x, y, kind=kind, length_scale=length_scale,
                                               amplitude=amplitude, noise=noise, dtype=dtype,
                                               nu=nu, block_size=block_size)
        self.X, self.Y = ref.X, ref.Y
        self.is_self, self.is_symmetric = ref.is_self, ref.is_symmetric
        self.kind, self.nu = ref.kind, ref.nu
        self.length_scale, self.amplitude, self.noise = ref.length_scale, ref.amplitude, ref.noise
        self.block_size, self.nthreads = ref.block_size, nthreads
        self.engine, self.storage = "ptss", "blocked"
        self.cache_bytes = 0
        super().__init__(dtype=ref.dtype, shape=ref.shape)
        check_range(self.X, "X")
        if not self.is_self:
            check_range(self.Y, "Y")
        ell, f, s = parameters(self.dtype, self.length_scale, self.amplitude, self.noise)
        kt = kernel(kind, nu, self.dtype)
        self._left = Layout(self.X, kind, length_scale=ell, other=None if self.is_self else self.Y)
        self._right = self._left if self.is_self else Layout(
            self.Y, kind, length_scale=ell, centered_like=self._left)
        self._setup = dict(use_h2=0, l=self._left.native_length, f=f, s=s,
                           nthreads=threads(nthreads), **kt)
        self._plans: dict[bool, Any] = {}
        self._plan(False)

    def _plan(self, reverse):
        # krnlmat has no transpose entry point. Build the swapped cross plan
        # only on its first use, and share both plans with derivative views.
        reverse = reverse and not self.is_self
        target, source = self._left, self._right
        if reverse:
            target, source = source, target
        if reverse not in self._plans:
            self._plans[reverse] = target.build(
                native("krnlmat").setup, data=target.data,
                data2=None if self.is_self else source.data, **self._setup)
        return self._plans[reverse], source, len(target.X)

    def _apply(self, b, reverse, *, gradients=False):
        plan, source, size = self._plan(reverse)
        if not gradients:
            return source.apply(plan.matmul, b, result_rows=size)
        need_length = self.derivative_name != "amplitude"
        if need_length and self.amplitude:
            self._left.check_matern_partial(self.nu, self.length_scale, self._right)
        out = source.apply(plan.matmul_grad, b, count=4, result_rows=size)
        if need_length:
            source.length_partial(out[1])
        if not self.is_self:
            # PTSS infers self-covariance from equal coordinates and can
            # return I here. Cross noise is always zero, independently of X, Y.
            out[3].fill(0.)
        return out

    def _product(self, b, reverse):
        if self.derivative_name is None:
            return self._apply(b, reverse)
        if self.derivative_name == "noise":
            rhs = (self._left if reverse else self._right).rows(b).T
            if self.is_self:
                return rhs.copy()
            return np.zeros((self.shape[int(reverse)],) + rhs.shape[1:], dtype=self.dtype)
        values = self._apply(b, reverse, gradients=True)
        return values[1 + PARAMETERS.index(self.derivative_name)]

    def _matvec(self, b):
        return self._product(b, False)

    _matmat = _matvec

    def _rmatvec(self, b):
        return self._product(b, True)

    _rmatmat = _rmatvec

    @property
    def capabilities(self):
        return self._reference.capabilities - {"cached"}

    @property
    def derivative_name(self):
        return self._reference.derivative_name

    @property
    def derivative_names(self):
        return PARAMETERS if self.derivative_name is None else ()

    def _validate_derivative(self, name, axis):
        if self.derivative_name is not None:
            raise ValueError("second parameter derivatives are unavailable")
        if not isinstance(name, str) or name not in PARAMETERS or axis is not None:
            raise ValueError(f"PTSS direct supports scalar derivatives {PARAMETERS}")

    def derivative(self, name, *, axis=None):
        """View a scalar length scale, amplitude or observation variance partial."""
        self._validate_derivative(name, axis)
        other = copy(self)
        other._reference = self._reference.derivative(name)
        return other

    def with_grad(self, b):
        """Return K @ b and its length scale, amplitude and noise partials."""
        if self.derivative_name is not None:
            raise ValueError("second parameter derivatives are unavailable")
        return self._apply(b, False, gradients=True)

    def diag(self):
        """Evaluate the diagonal directly, including the self-covariance shift."""
        return self._reference.diag()

    def block(self, rows, cols, *, include_noise=True):
        """Compute the requested entries with the indexed SciPy evaluator."""
        return self._reference.block(rows, cols, include_noise=include_noise)

    def block_with_derivative(self, rows, cols, name="length_scale", *, axis=None,
                              include_noise=True):
        """Evaluate a block and one scalar partial on the shared SciPy reference."""
        self._validate_derivative(name, axis)
        return self._reference.block_with_derivative(rows, cols, name, include_noise=include_noise)

    def local_blocks(self, indices, *, include_noise=False):
        """Compute self-covariance neighborhoods with the SciPy evaluator."""
        return self._reference.local_blocks(indices, include_noise=include_noise)

    def with_params(self, **changes):
        """Build an independent operator, optionally switching evaluation engine."""
        opts = dict(kind=self.kind, length_scale=self.length_scale, amplitude=self.amplitude,
                    noise=self.noise, dtype=self.dtype, engine=self.engine)
        if changes.get("kind", self.kind) == "matern":
            opts["nu"] = self.nu
        if changes.get("engine", self.engine) == "ptss":
            opts["nthreads"] = self.nthreads
        if changes.get("storage", self.storage) == "blocked":
            opts["block_size"] = self.block_size
        opts.update(changes)
        updated = matrix(self.X, None if self.is_self else self.Y, **opts)
        return updated if self.derivative_name is None else updated.derivative(self.derivative_name)

    def storage_stats(self):
        """Adapter-side snapshots, copies and cumulative native setup and call counts."""
        stats = self._left.stats()
        if not self.is_self:
            for name, value in self._right.stats().items():
                stats[name] += value
        stats.update(native_plans=len(self._plans), total_representation_bytes=None)
        return stats


def direct(X, Y=None, *, engine="ptss", storage="blocked", layout=None, **options) -> DirectOperator:
    """Evaluate exact local PTSS products on demand, with scalar hyperparameters."""
    if layout is not None:
        raise ValueError("PTSS direct uses a single process, omit layout")
    if engine != "ptss" or storage != "blocked":
        raise ValueError("PTSS direct requires engine='ptss' and storage='blocked'")
    return DirectOperator(X, Y, **options)
