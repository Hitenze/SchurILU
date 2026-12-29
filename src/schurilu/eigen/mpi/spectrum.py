# SPDX-License-Identifier: LGPL-2.1-only
"""Distributed estimates of spectral bounds, density of states and counts."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from schurilu.eigen._evsl._dos import lanczos_bounds
from schurilu.eigen._params import check_int, check_positive
from schurilu.eigen.mpi._evsl_dos import kpm_samples, lanczos_quadrature
from schurilu.eigen.mpi._row_pencil import make_pencil
from schurilu.eigen.spectrum import SpectralDensity, _density, _density_options, slice_spectrum

__all__ = ["spectrum_bounds", "spectral_density", "eigenvalue_count", "slice_spectrum"]


def spectrum_bounds(A: Any, M: Any = None, *, lanm: int = 50, maxit: int = 200,
                    tol: float = 1e-8, seed: int = 0, bsolve: Any = None,
                    bsolve_tol: float = 1e-12, bsolve_deg: int = 200,
                    n: Optional[int] = None, backend: Optional[str] = None,
                    comm: Any = None, hermitian: bool = False) -> Tuple[float, float]:
    """Estimate the two extreme values by distributed thick-restart Lanczos.

    Supply float64 row operators with matching layouts or explicit symmetric
    matrices on rank zero. For row operators, the default mass inverse uses
    Chebyshev polynomials. For explicit M it uses a factorization on rank zero.
    A user bsolve(x) maps local vectors to local vectors in the first case and
    full vectors to full vectors on rank zero in the second.
    """
    dp, _ = make_pencil(A, M, comm, n, seed, backend, bsolve, None, bsolve_tol, bsolve_deg,
                        hermitian=hermitian)
    options = dp.layout.checked("bounds options", lambda: (
        check_int(lanm, "lanm", 2), check_int(maxit, "maxit", 1), check_positive(tol, "tol")))
    dp.layout.require_same(options, "bounds options")
    return lanczos_bounds(dp, lanm=options[0], maxit=options[1], tol=options[2],
                          rng=np.random.default_rng(dp.seed))


def _quadrature(dp, msteps, nvec, rng):
    return lanczos_quadrature(dp, msteps, range(nvec), dp.seed, dp.inv_sqrt)


def _moments(dp, lmin, lmax, deg, nvec, rng):
    moments = np.empty((nvec, deg + 1))
    for ids, block in kpm_samples(dp, lmin, lmax, deg, range(nvec), dp.seed, weighted=True):
        moments[ids[0]:ids[-1] + 1] = block
    return moments


def spectral_density(A: Any, M: Any = None, *, method: str = "lanczos",
                     interval: Optional[Tuple[float, float]] = None, npts: int = 200,
                     msteps: int = 40, nvec: Optional[int] = None, deg: int = 300,
                     damping: int = 1, sigma: Optional[float] = None,
                     bounds: Optional[Tuple[float, float]] = None, seed: int = 0,
                     bsolve: Any = None, bsqrt: Any = None, bsolve_tol: float = 1e-12,
                     bsolve_deg: int = 200, n: Optional[int] = None,
                     backend: Optional[str] = None, comm: Any = None,
                     hermitian: bool = False) -> SpectralDensity:
    """Estimate a replicated DOS curve from distributed Lanczos or KPM probes.

    Inputs and bsolve follow spectrum_bounds. For generalized Lanczos, pass
    bsqrt(x) applying W with W W^T = M^{-1}, or leave bsqrt=None to use a
    Chebyshev polynomial. Every rank can query count, count_stderr and
    slice_spectrum on the result without further communication.
    """
    dp, _ = make_pencil(A, M, comm, n, seed, backend, bsolve, bsqrt, bsolve_tol, bsolve_deg,
                        hermitian=hermitian)
    options = dp.layout.checked("density options", _density_options, method, interval, npts,
                                msteps, nvec, deg, damping, sigma, bounds, seed)
    dp.layout.require_same(options, "density options")
    density = _density(dp, np.random.default_rng(dp.seed), _quadrature, _moments, **options)
    density.info.update(dp.stats, nprocs=dp.layout.size, row_distributed=dp.row_input,
                        bsolve=dp.bsolve_mode, solves=dp.solves, hermitian=hermitian,
                        dtype=dp.dtype.name, backend=dp.backend)
    return density


def eigenvalue_count(A: Any, M: Any = None, a: float = 0.0, b: float = 1.0, *,
                     method: str = "kpm", **kwargs: Any) -> float:
    """Estimated number of eigenvalues in ``[a, b]`` (keywords of :func:`spectral_density`).

    KPM is the default because the Gaussians of the Lanczos density move many
    eigenvalues across ``a`` and ``b`` unless ``sigma`` is small.
    """
    return spectral_density(A, M, method=method, **kwargs).count(a, b)
