# SPDX-License-Identifier: LGPL-2.1-only
"""Spectrum bounds, spectral density (density of states) and eigenvalue counts.

These are the "look before you solve" tools of EVSL, usable on their own:

=======================  ===============================================  ==================
SchurILU              what it gives                                     EVSL
=======================  ===============================================  ==================
``spectrum_bounds``      ``(lmin, lmax)`` enclosing the spectrum            LanTrbounds
``spectral_density``     DOS curve and counts by Lanczos or KPM             LanDos, LanDosG, kpmdos
``exact_density``        the same smoothed curve from known eigenvalues     exDOS
``eigenvalue_count``     estimated number of eigenvalues in ``[a, b]``      (DOS count)
``slice_spectrum``       slice break points with equal estimated counts     spslicer, spslicer2
=======================  ===============================================  ==================

Methods (L. Lin, Y. Saad, C. Yang, "Approximating spectral densities of large
matrices", SIAM Review 58 (2016)):

* Lanczos (Gauss quadrature): each of ``nvec`` random start vectors gives a
  ``msteps``-step Lanczos tridiagonal matrix; its eigenvalues ``theta`` and the
  squared first components of its eigenvectors ``w`` are a quadrature rule for
  the spectral measure; each node is replaced by a Gaussian of width
  ``sigma``.  For a pencil the start vectors are ``W g`` with ``W W^T = M^{-1}``.
* KPM: Chebyshev moments ``trace(T_k)/n`` estimated with the same random vectors
  and damped (0 none, 1 Jackson, 2 Lanczos sigma).

Normalization: the density ``y`` integrates to 1 over ``[lmin, lmax]``, so the
estimated count in ``[a, b]`` is ``n`` times its integral over ``[a, b]``.
Unlike EVSL, Gaussians are cut at ``lmin`` and ``lmax`` and rescaled, and the
KPM moments of a probe are divided by its squared norm.  The default Gaussian width is EVSL's
``sigma = H / sqrt(8 ln 1.25)`` with ``H = (lmax - lmin) / (min(msteps, 30) - 1)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from schurilu.eigen._evsl._dos import (BoundsError, bounds_or_point, check_callback,
                                      check_sqrt, count_stderr, gauss_curves, kpm_batches,
                                      kpm_curve, kpm_interval, kpm_weights, lanczos_bounds,
                                      slice_interval)
from schurilu.eigen._evsl._filter import damping_factors
from schurilu.eigen._evsl._hermitian import HermitianPencil
from schurilu.eigen._hermitian import check_products, hermitian_mode, hermitian_pencil
from schurilu.eigen._evsl._operators import OperatorPencil
from schurilu.eigen._evsl._ops import EPS, Pencil, borth, random_bunit
from schurilu.eigen._params import (check_int, check_interval, check_positive, check_real,
                                   component_maximum)

__all__ = ["SpectralDensity", "spectrum_bounds", "spectral_density", "exact_density",
           "eigenvalue_count", "slice_spectrum", "default_sigma"]


def default_sigma(lmin: float, lmax: float, msteps: int = 30) -> float:
    """EVSL's Gaussian width for Lanczos DOS and exact DOS."""
    m = max(min(int(msteps), 30), 2)
    return (lmax - lmin) / (m - 1) / np.sqrt(8.0 * np.log(1.25))


@dataclass
class SpectralDensity:
    """A density of states estimate on ``[lmin, lmax]``.

    By default these ends are the extreme Ritz values, and ``info["bounds"]``
    encloses the spectrum.  ``x``, ``y``: the curve on the requested grid.
    ``density(t)`` and ``cumulative(t)`` (estimated number of eigenvalues
    ``<= t``) can be evaluated anywhere; ``count(a, b)`` is the estimated
    number in ``[a, b]``.  ``density`` integrates to 1 over the spectrum.  Its
    peaks can be narrower than the spacing of the grid.
    Works with :func:`schurilu.eigen.evsl_tools.slice_interval`.
    """

    x: np.ndarray
    y: np.ndarray
    n: int
    lmin: float
    lmax: float
    method: str
    density: Callable[[np.ndarray], np.ndarray] = field(repr=False)
    cumulative: Callable[[np.ndarray], np.ndarray] = field(repr=False)
    info: Dict[str, Any] = field(default_factory=dict)
    _probes: Optional[Callable] = field(default=None, repr=False)

    def _check_point(self, a: float, b: float, whole: bool) -> None:
        """Only the count of the ``whole`` spectrum is known if errors hide its width."""
        lo, hi = self.info["point"]
        if a <= hi and lo <= b and not whole and hi - lo > 1e3 * EPS * max(abs(lo), abs(hi)):
            raise ValueError(f"errors of the products or of bsolve hide where the eigenvalues lie "
                             f"in [{lo:.10g}, {hi:.10g}]")

    def count(self, a: float, b: float) -> float:
        if "point" in self.info:
            lo, hi = self.info["point"]
            self._check_point(a, b, a <= lo and hi <= b)
            return float(self.info["mass"] if a <= hi and lo <= b else 0)
        if b <= a:
            return 0.0
        c = self.cumulative(np.array([a, b], dtype=np.float64))
        return float(c[1] - c[0])

    def count_stderr(self, a: float, b: float) -> float:
        """Standard error of the mean probe count in [a, b].

        This measures sampling variation alone. Smoothing, truncation and
        errors in the estimated spectral bounds can still bias the count.
        A single random probe gives NaN. Exact and point spectra give zero.
        """
        if self._probes is None or b <= a:
            return 0.0
        return count_stderr(self._probes(a, b))

    def __iter__(self):
        yield self.x
        yield self.y


def _pencil(A: Any, M: Any, n: Optional[int], bsolve: Any, bsqrt: Any,
            rng: np.random.Generator, backend: Optional[str], hermitian: bool, seed: int,
            bsolve_tol: Optional[float], bsolve_deg: int) -> Any:
    cap = check_int(bsolve_deg, "bsolve_deg", 1)
    if bsolve_tol is not None:
        bsolve_tol = check_positive(bsolve_tol, "bsolve_tol")
    P: Pencil
    if hermitian_mode(hermitian):
        A, M = hermitian_pencil(A, M, n)
        P = HermitianPencil(A, M, bsolve=bsolve, bsqrt=bsqrt, tol=bsolve_tol or 1e-12,
                            cap=cap, seed=seed)
    else:
        tol = bsolve_tol or 1e-6
        P = real = OperatorPencil(A, M, n=n, bsolve=bsolve, bsqrt=bsqrt, rng=rng,
                                  backend=backend, poly_tol=tol, poly_deg=cap)
        check_products(P.A, P.B)
        if real.bsolve_kind == "poly" and real.bpoly.err > tol:
            raise ValueError(f"mass polynomial error {real.bpoly.err:.3g} exceeds bsolve_tol="
                             f"{tol:g} at bsolve_deg={cap}, increase the degree or supply a "
                             "callback")
    if M is not None:
        # Unit vectors in the norm of M have entries near M^(-1/2).
        x = random_bunit(P, np.random.default_rng(seed))[0]
        with np.errstate(over="ignore", invalid="ignore"):
            peak = component_maximum(P.op(x))
        if not np.isfinite(peak) or (peak < 1e-305 and np.any(P.A @ x)):
            raise ValueError("M^-1 A x leaves the range of float64, multiply A and M by "
                             "the same factor")
        if callable(bsolve):
            kind: Any = type(P)
            check_callback(P, kind(P.B), np.random.default_rng(seed))
        if callable(bsqrt):
            check_sqrt(P, np.random.default_rng(seed))
        P.matvecs = P.solves = 0
    return P


def spectrum_bounds(A: Any, M: Any = None, *, lanm: int = 50, maxit: int = 200,
                    tol: float = 1e-8, seed: int = 0, bsolve: Any = "lu",
                    n: Optional[int] = None, backend: Optional[str] = None,
                    hermitian: bool = False, bsolve_tol: Optional[float] = None,
                    bsolve_deg: int = 200) -> Tuple[float, float]:
    """``(lmin, lmax)`` enclosing the eigenvalues of ``A`` or of the pencil ``(A, M)``.

    Thick-restart Lanczos for each end, widened by the residual norm (EVSL
    ``LanTrbounds``).  ``A``, ``M`` may be matrices, ``LinearOperator`` objects or
    functions (then ``n``); ``bsolve`` as in :func:`schurilu.eigen.evsl`.

    ``tol`` limits each residual relative to the eigenvalue, or to 1e-4 times
    the spectral radius for an end closer to zero, and to the width of the
    spectrum if that is smaller.  Rounding and the error of ``bsolve`` widen
    the bounds, and a relative error of 0.5 or more raises ``ValueError``.  A
    warning reports a residual above 1e-4 of the width or of the largest eigenvalue
    after ``maxit`` restarts.
    """
    lanm, maxit = check_int(lanm, "lanm", 2), check_int(maxit, "maxit", 1)
    tol = check_positive(tol, "tol")
    rng = np.random.default_rng(check_int(seed, "seed"))
    P = _pencil(A, M, n, bsolve, None, rng, backend, hermitian, seed, bsolve_tol, bsolve_deg)
    return lanczos_bounds(P, lanm=lanm, maxit=maxit, tol=tol, rng=rng)


def _quadrature(P: Any, msteps: int, nvec: int,
                rng: np.random.Generator) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Lanczos Gauss quadrature nodes and weights for each probe."""
    n = P.n
    m = min(int(msteps), n)
    W = P.inv_sqrt
    out = []
    for i in range(nvec):
        V = np.zeros((n, m), dtype=P.dtype)
        BV = np.zeros((n, m), dtype=P.dtype)
        g = P.random(rng)
        v = g if W is None else W(g)
        Bv = P.bmul(v)
        nv = P.sqrt_bnorm(P.dot(v, Bv), v, Bv)
        if not np.isfinite(nv) or nv == 0:
            raise ValueError("Lanczos DOS needs a finite nonzero start, check bsqrt and M")
        V[:, 0], BV[:, 0] = v / nv, Bv / nv
        alpha, beta = [], []
        for j in range(m):
            w = P.op(V[:, j])
            w, Bw, h, nrm0, bt = borth(V[:, :j + 1], BV[:, :j + 1], w, P)
            alpha.append(h[j].real)
            if j + 1 == m or bt <= 2 * EPS * nrm0:
                break
            beta.append(bt)
            V[:, j + 1], BV[:, j + 1] = w / bt, Bw / bt
        k = len(alpha)
        T = np.diag(alpha) + np.diag(beta[:k - 1], 1) + np.diag(beta[:k - 1], -1)
        th, S = np.linalg.eigh(T)
        out.append((i, th, S[0, :] ** 2))
    return out


def _point_density(lmin: float, lmax: float, n: int, mass: int, method: str,
                   interval: Optional[Tuple[float, float]], npts: int,
                   sigma: Optional[float]) -> SpectralDensity:
    """Display a single spectral atom, known up to ``[lmin, lmax]``, and count it exactly."""
    point = 0.5 * lmin + 0.5 * lmax
    sig = max(1e-8 * max(abs(point), 1.0), lmax - lmin) if sigma is None else float(sigma)
    sig = max(sig, np.spacing(abs(point)))
    lo, hi = point - 8 * sig, point + 8 * sig
    density, cumulative, _ = gauss_curves(np.array([point]), np.array([mass / n]), sig, n, lo, hi)
    a, b = (lo, hi) if interval is None else interval
    if b < lmin or a > lmax or a >= b:
        raise ValueError(f"interval [{a:g}, {b:g}] does not meet the spectrum [{lmin:g}, {lmax:g}]")
    x = np.linspace(max(a, lo), min(b, hi), int(npts))
    return SpectralDensity(x, density(x), n, lo, hi, method, density, cumulative,
                           dict(point=(lmin, lmax), mass=mass, sigma=sig, matvecs=0))


def spectral_density(A: Any, M: Any = None, *, method: str = "lanczos",
                     interval: Optional[Tuple[float, float]] = None, npts: int = 200,
                     msteps: int = 40, nvec: Optional[int] = None, deg: int = 300,
                     damping: int = 1, sigma: Optional[float] = None,
                     bounds: Optional[Tuple[float, float]] = None, seed: int = 0,
                     bsolve: Any = "lu", bsqrt: Any = None, n: Optional[int] = None,
                     backend: Optional[str] = None, hermitian: bool = False,
                     bsolve_tol: Optional[float] = None, bsolve_deg: int = 200) -> SpectralDensity:
    """Estimated density of states of ``A`` or of the pencil ``(A, M)``.

    ``method="lanczos"`` (EVSL ``LanDos``/``LanDosG``: ``msteps`` Lanczos steps,
    ``nvec`` vectors, default 100 as EVSL's driver) or ``"kpm"`` (EVSL
    ``kpmdos``: degree ``deg``, ``nvec`` vectors, default 60, ``damping``).
    The curve is sampled at ``npts`` equally spaced points of ``interval``
    (default: the whole spectrum), clipped to the spectrum as EVSL
    does.  ``bounds`` default to :func:`spectrum_bounds`. ``bsqrt`` is
    checked on three random vectors. For a stochastic
    density, the result retains O(nvec * msteps) nodes or O(nvec * deg)
    moments so that ``count_stderr(a, b)`` needs no further products. Its
    ``info`` includes the seed and number of probes.
    """
    options = _density_options(method, interval, npts, msteps, nvec, deg, damping, sigma,
                               bounds, seed)
    rng = np.random.default_rng(seed)
    P = _pencil(A, M, n, bsolve, bsqrt, rng, backend, hermitian, seed, bsolve_tol, bsolve_deg)
    result = _density(P, rng, _quadrature, _moments, **options)
    result.info.update(getattr(P, "stats", {}), hermitian=hermitian, dtype=P.dtype.name,
                       backend=P.backend)
    return result


def _density_options(method, interval, npts, msteps, nvec, deg, damping, sigma, bounds, seed):
    method = str(method).lower()
    if method not in ("lanczos", "kpm"):
        raise ValueError("method must be 'lanczos' or 'kpm'")
    if nvec is None:
        nvec = 100 if method == "lanczos" else 60
    if check_int(damping, "damping") > 2:
        raise ValueError("damping must be 0, 1 or 2")
    return dict(method=method, npts=check_int(npts, "npts", 2),
                interval=None if interval is None else check_interval(interval),
                bounds=None if bounds is None else _check_bounds(bounds),
                sigma=None if sigma is None else check_positive(sigma, "sigma"),
                nvec=check_int(nvec, "nvec", 1), msteps=check_int(msteps, "msteps", 1),
                deg=check_int(deg, "deg"), damping=int(damping), seed=check_int(seed, "seed"))


def _check_bounds(bounds):
    """An interval that can be a single point, as for a multiple of the identity."""
    try:
        lmin, lmax = (check_real(t, "bounds") for t in bounds)
    except TypeError:
        raise TypeError(f"bounds must be a pair of real numbers, got {bounds!r}") from None
    if lmin > lmax:
        raise ValueError(f"bounds must satisfy lmin <= lmax, got ({lmin}, {lmax})")
    return lmin, lmax


def _moments(P, lmin, lmax, deg, nvec, rng):
    moments = np.empty((nvec, deg + 1))
    for ids, block in kpm_batches(P, lmin, lmax, deg, range(nvec), lambda i: P.random(rng),
                                  weighted=True):
        moments[ids[0]:ids[-1] + 1] = block
    return moments


def _density(P, rng, quadrature, moments, *, method, interval, npts, msteps, nvec, deg,
             damping, sigma, bounds, seed) -> SpectralDensity:
    """Shared DOS normalization and per-probe statistics for serial and MPI."""
    # The residual widens the bounds, so a small part of the width is accurate enough.
    # The curves end at the Ritz values, since a gap to the bounds would cut the
    # smoothed weight of many eigenvalues at one end in half.
    find = partial(bounds_or_point, P, tol=1e-4, coarse=True)
    lmin, lmax, first, last, point = (find(rng=rng) if bounds is None
                                      else (*bounds, *bounds, False))
    # Rounding errors or those of bsolve can be larger than a narrow interval.
    narrow = max(1e-4, 20 * P.solve_error) * max(abs(lmin), abs(lmax))
    if bounds is not None and lmax - lmin <= narrow:
        lo, hi, _, _, point = find(rng=np.random.default_rng(seed))
        if (lo > lmax or hi < lmin) if point else lmin == lmax:
            raise ValueError(f"bounds [{lmin:g}, {lmax:g}] do not enclose the spectrum")
        if point:
            lmin, lmax = lo, hi
    if point:
        result = _point_density(lmin, lmax, P.n, P.n, method, interval, npts, sigma)
        result.info.update(matvecs=P.matvecs, seed=seed, nvec=0)
        return result
    shift = P.solve_error * max(abs(lmin), abs(lmax))
    if shift > 0.02 * (lmax - lmin):
        warnings.warn(f"the error of bsolve moves the eigenvalues by up to {shift:.2g}, the "
                      f"spectrum has width {lmax - lmin:.2g}", RuntimeWarning, stacklevel=3)
    if method == "kpm":
        cc, dd = kpm_interval(lmin, lmax, deg)
        try:
            per_probe = moments(P, cc - dd, cc + dd, deg, nvec, rng)
        except BoundsError:
            if bounds is not None:
                raise
            # The short run missed an end of the spectrum.
            lmin, lmax, first, last, _ = bounds_or_point(P, rng=rng)
            cc, dd = kpm_interval(lmin, lmax, deg)
            per_probe = moments(P, cc - dd, cc + dd, deg, nvec, rng)
    else:
        quad = quadrature(P, msteps, nvec, rng)
        nodes = np.concatenate([q[1] for q in quad])
        if bounds is None:
            first, last = min(first, float(nodes.min())), max(last, float(nodes.max()))
            lmin, lmax = min(lmin, first), max(lmax, last)
    a, b = (first, last) if interval is None else (float(interval[0]), float(interval[1]))
    aa, bb = max(a, first), min(b, last)
    if not bb > aa:
        raise ValueError(f"interval [{a:g}, {b:g}] does not meet the spectrum [{first:g}, {last:g}]")
    x = np.linspace(aa, bb, int(npts))
    nn = P.n
    info: Dict[str, Any] = dict(seed=seed, nvec=nvec, bounds=(float(lmin), float(lmax)))
    if method == "lanczos":
        sig = default_sigma(first, last, msteps) if sigma is None else float(sigma)
        weights = np.concatenate([q[2] for q in quad]) / nvec
        starts = np.cumsum([0] + [len(q[1]) for q in quad[:-1]])
        density, cumulative, share = gauss_curves(nodes, weights, sig, nn, first, last)
        info.update(msteps=msteps, sigma=sig, nodes=nodes, weights=weights)

        def gauss_probes(lo, hi):
            return nn * nvec * np.add.reduceat(weights * (share(hi) - share(lo)), starts)

        probes = gauss_probes
    else:
        # g / |g| is independent of |g|, so this ratio has no bias and less variance.
        per_probe *= damping_factors(deg, damping) / per_probe[:, :1]
        c = per_probe.mean(axis=0)
        s0, s1 = (first - cc) / dd, (last - cc) / dd
        below = kpm_curve(c, s0, s1)

        def cumulative(t: np.ndarray) -> np.ndarray:
            return nn * below(np.clip((np.asarray(t, dtype=np.float64) - cc) / dd, s0, s1))

        # The series carries the weight 1/sqrt(1 - s^2), which blows up at the
        # bounds; the density is taken as the change of the (bounded, smooth)
        # cumulative count over a width below the polynomial's resolution.
        def density(t: np.ndarray, _h: float = 0.5 / max(deg, 1)) -> np.ndarray:
            t = np.asarray(t, dtype=np.float64)
            s = np.clip((t - cc) / dd, s0, s1)
            y = (below(s + _h) - below(s - _h)) / (2.0 * _h * dd)
            return np.where((t < first) | (t > last), 0., y)

        def kpm_probes(lo, hi):
            return nn * (per_probe @ kpm_weights(lo, hi, first, last, cc, dd, deg))

        probes = kpm_probes
        info.update(deg=deg, damping=damping, moments=c)
    info["matvecs"] = P.matvecs
    return SpectralDensity(x, density(x), nn, float(first), float(last), method, density,
                           cumulative, info, probes)


def exact_density(eigenvalues: Any, bounds: Tuple[float, float], *,
                  interval: Optional[Tuple[float, float]] = None, npts: int = 200,
                  sigma: Optional[float] = None, n: Optional[int] = None) -> SpectralDensity:
    """The smoothed density of known eigenvalues (EVSL ``exDOS``).

    Same normalization and default ``sigma`` as :func:`spectral_density`, so
    the two curves can be compared directly.  ``n`` is the matrix size
    (default: the number of eigenvalues given, i.e. the whole spectrum).
    """
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64).ravel())
    if not ev.size or not np.isfinite(ev).all():
        raise ValueError("eigenvalues must be nonempty and finite")
    lmin, lmax = (check_real(t, "bounds") for t in bounds)
    nn = check_int(ev.size if n is None else n, "n", ev.size)
    npts = check_int(npts, "npts", 2)
    interval = None if interval is None else check_interval(interval)
    sigma = None if sigma is None else check_positive(sigma, "sigma")
    if lmin == lmax and np.all(ev == lmin):
        return _point_density(lmin, lmin, nn, int(ev.size), "exact", interval, npts, sigma)
    if not lmax > lmin:
        raise ValueError("bounds must satisfy lmin < lmax")
    sig = default_sigma(lmin, lmax, 30) if sigma is None else sigma
    a, b = (lmin, lmax) if interval is None else interval
    if b <= lmin or a >= lmax:
        raise ValueError(f"interval [{a:g}, {b:g}] does not meet the spectrum [{lmin:g}, {lmax:g}]")
    x = np.linspace(max(a, lmin), min(b, lmax), npts)
    density, cumulative, _ = gauss_curves(ev, np.full(ev.size, 1.0 / nn), sig, nn, lmin, lmax)
    return SpectralDensity(x, density(x), nn, lmin, lmax, "exact", density, cumulative,
                           dict(sigma=sig))


def eigenvalue_count(A: Any, M: Any = None, a: float = 0.0, b: float = 1.0, *,
                     method: str = "kpm", **kwargs: Any) -> float:
    """Estimated number of eigenvalues in ``[a, b]`` (keywords of :func:`spectral_density`).

    KPM is the default because the Gaussians of the Lanczos density move many
    eigenvalues across ``a`` and ``b`` unless ``sigma`` is small.
    """
    return spectral_density(A, M, method=method, **kwargs).count(a, b)


def slice_spectrum(dos: SpectralDensity, a: float, b: float, nslices: int,
                   npts: Optional[int] = None) -> np.ndarray:
    """Break points ``a = s_0 < ... < s_nslices = b`` with equal estimated counts.

    An eigenvalue of high multiplicity stays in one slice.
    """
    a, b = check_interval((a, b))
    nslices = check_int(nslices, "nslices", 1)
    npts = 100 * nslices if npts is None else check_int(npts, "npts", 2)
    if nslices > 1 and "point" in dos.info:
        dos._check_point(a, b, False)
    return slice_interval(dos, a, b, nslices, npts, bisect=True)
