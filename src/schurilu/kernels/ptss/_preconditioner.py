"""Optional PTSS Nyström and AFN inverse actions."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor

from schurilu._params import check_int

from ._common import (
    PARAMETERS, Layout, checked, integer, kernel, native, parameters, points, threads,
)


def _sizes(n, rank, lfil):
    rank = integer(rank, "rank", 1)
    lfil = integer(lfil, "lfil")
    if rank > n:
        raise ValueError("rank must not exceed the number of points")
    if lfil > n - rank:
        raise ValueError("lfil must not exceed the number of remaining points n - rank")
    integer(n * rank, "landmark matrix size")
    integer((n - rank) * lfil, "neighbour index count")
    return rank, lfil


class Preconditioner:
    """Nyström with `lfil=0` or AFN with `lfil>0`, for positive noise variance.

    If P = F F.T, solve applies the inverse of P. The parameter derivatives
    in this API are those of P itself, in length_scale, amplitude, noise order.
    """

    accepts_blocks = True
    derivative_names = PARAMETERS

    def __init__(self, X, *, rank, noise, lfil=0, kind="gaussian", length_scale=1.,
                 amplitude=1., dtype=None, nu=None, nthreads=None):
        self.X = points(X, dtype)
        n = len(self.X)
        self.shape = (n, n)
        self.dtype = self.X.dtype
        self.rank, self.lfil = _sizes(n, rank, lfil)
        self.method = "afn" if self.lfil else "nystrom"
        self.kind, self.nu = kind, nu
        kt = kernel(kind, nu, self.dtype)
        self.length_scale, self.amplitude, self.noise = parameters(
            self.dtype, length_scale, amplitude, noise)
        if self.noise <= 0.:
            raise ValueError("PTSS preconditioning requires positive noise")
        if self.amplitude == 0.:
            # At zero signal the native Nyström normalization divides by zero.
            raise ValueError("PTSS preconditioning requires positive amplitude")
        self._nt = threads(nthreads)
        self._layout = Layout(self.X, kind, length_scale=self.length_scale, afn=bool(self.lfil))
        self._backend = self._layout.build(
            native("precond").setup_afn, data=self._layout.data, l=self._layout.native_length,
            f=self.amplitude, s=self.noise, rank=self.rank, lfil=self.lfil,
            nthreads=self._nt, **kt)

    def __setattr__(self, name, value):
        if hasattr(self, "_backend"):
            raise AttributeError("preconditioner parameters are read-only, use with_params()")
        super().__setattr__(name, value)

    def with_params(self, **changes):
        """Rebuild the approximation for a new set of parameters."""
        options = dict(rank=self.rank, noise=self.noise, lfil=self.lfil, kind=self.kind,
                       length_scale=self.length_scale, amplitude=self.amplitude,
                       dtype=self.dtype, nu=self.nu, nthreads=None if self._nt < 0 else self._nt)
        options.update(changes)
        return Preconditioner(self.X, **options)

    def storage_stats(self):
        """Report setup time and layout copies. Native factor size is unavailable."""
        return dict(self._layout.stats(), total_representation_bytes=None)

    def solve(self, b):
        """Apply P^-1 to a vector or block in one native call when possible."""
        return self._layout.apply(self._backend.matmul, b)

    def factor(self, z, *, inverse_transpose=False):
        """Apply F, or apply F^-T with `inverse_transpose=True`."""
        if not isinstance(inverse_transpose, (bool, np.bool_)):
            raise TypeError("inverse_transpose must be a boolean")
        return self._layout.apply(self._backend.factor_matmul, z, mode=int(inverse_transpose))

    def derivatives(self, b):
        """Apply dP/dlength_scale, dP/damplitude and dP/dnoise, in that order."""
        self._layout.check_matern_partial(self.nu, self.length_scale)
        values = self._layout.apply(self._backend.grad_matmul, b, count=3)
        self._layout.length_partial(values[0])
        return values

    def gradient_traces(self):
        """Return tr(P^-1 dP) in length_scale, amplitude and noise order."""
        self._layout.check_matern_partial(self.nu, self.length_scale)
        values = checked(self._backend.grad_trace(), (3,), np.dtype(np.float64), "traces")
        self._layout.length_partial(values[:1])
        return values

    def dense_logdet(self, *, max_bytes):
        """Compute log det(P) through dense F for small validation cases.

        max_bytes bounds the dense factor, selector block and its image. It
        excludes backend workspaces and the small LU pivot and diagonal arrays.
        """
        n = self.shape[0]
        row_bytes = n * self.dtype.itemsize
        budget = check_int(max_bytes, "max_bytes")
        width = min(n, 32, (budget - n * row_bytes) // (2 * row_bytes))
        if width < 1:
            raise MemoryError(f"dense_logdet needs at least {(n + 2) * row_bytes} bytes")
        f = np.empty((n, n), dtype=self.dtype, order="F")
        selectors = np.zeros((n, width), dtype=self.dtype, order="F")
        for start in range(0, n, width):
            count = min(width, n - start)
            selectors.fill(0.)
            idx = np.arange(count)
            selectors[start + idx, idx] = 1.
            f[:, start:start + count] = self.factor(selectors[:, :count])
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            try:
                lu, _ = lu_factor(f, overwrite_a=True, check_finite=False)
            except LinAlgWarning as exc:
                raise np.linalg.LinAlgError("singular PTSS factor") from exc
        return float(2. * np.log(np.abs(lu.diagonal().astype(float))).sum())


def preconditioner(X, **options) -> Preconditioner:
    """Set up the PTSS Nyström (lfil=0) or AFN (lfil>0) approximation."""
    return Preconditioner(X, **options)
