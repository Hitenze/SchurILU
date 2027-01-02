# SPDX-License-Identifier: LGPL-2.1-only
"""Spectrum slicing with filtered eigensolvers.

Follows R. Li, Y. Xi, L. Erlandson, Y. Saad, "The Eigenvalues Slicing Library
(EVSL): Algorithms, Implementation, and Software", SIAM J. Sci. Comput. 41(4)
(2019), and H. Fang, Y. Saad, SIAM J. Sci. Comput. 34(4) (2012).

:func:`evsl` bounds the spectrum, divides ``[a, b]`` by a density estimate into
slices with equal counts, runs a filtered eigensolver on each slice and merges
the results.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

from schurilu import backend as _backend
from schurilu._operators import scale_power2
from schurilu.eigen._evsl._dos import (BoundsError, bounds_or_point, lanczos_bounds, slice_interval)
from schurilu.eigen._evsl._filter import ChebFilter, find_pol
from schurilu.eigen._evsl._operators import as_operator
from schurilu.eigen._evsl._ops import EPS, Pencil, explicit, norm_estimate, random_bunit
from schurilu.eigen._evsl._solvers import (Sides, SliceSolve, block_size, complete_slice,
                                           lanczos_nr, lanczos_tr, project, quotient_errors,
                                           subspace_iteration)
from schurilu.eigen._params import check_int, check_interval, check_positive
from schurilu.eigen._result import EigResult, SliceResult
from schurilu.krylov._vectors import layout_of
from schurilu.eigen.spectrum import SpectralDensity, _check_bounds, _density, _pencil

# Defaults of the EVSL 1.1.1 test drivers for the standard and the generalized
# problem (TESTS/*/MM*.c, TESTS/GEN/MM*.c). "steps" is the degree of KPM or the
# number of Lanczos steps of the density. A Lanczos basis has
# max(basis[0] * nev, basis[1]) vectors.
_POLY = dict(damping=2, thresh_int=0.8, thresh_ext=0.2)
_PSI = dict(tol=1e-10, dos="kpm", steps=300, nvec=60, basis=(0, 0), max_its=1000,
            damping=0, thresh_int=0.5, thresh_ext=0.2)
_STANDARD: Dict[str, Dict[str, Any]] = {
    "PLanN": dict(_POLY, tol=1e-6, dos="lanczos", steps=80, nvec=30, basis=(5, 300)),
    "PLanR": dict(_POLY, tol=1e-8, dos="kpm", steps=300, nvec=60, basis=(4, 300), max_its=3),
    "PSI": _PSI}
_GENERALIZED: Dict[str, Dict[str, Any]] = {
    "PLanN": dict(_POLY, tol=1e-6, dos="lanczos", steps=80, nvec=10, basis=(5, 300)),
    "PLanR": dict(_POLY, tol=1e-6, dos="kpm", steps=50, nvec=40, basis=(4, 100), max_its=3),
    "PSI": _PSI}
METHODS = tuple(_STANDARD)

# A filter cannot tell apart values closer than this, relative to the spectral
# radius. Its rounding errors would exceed its variation.
_RESOLUTION = 1e-10


class _Counted:
    """``A`` with its products added to ``pencil.matvecs``."""

    def __init__(self, A: Any, pencil: Pencil):
        self.A, self.pencil = A, pencil

    def __matmul__(self, X: np.ndarray) -> np.ndarray:
        self.pencil.matvecs += X.shape[1]
        return self.A @ X


def spectral_range(lmin: float, lmax: float, a: float, b: float) -> Tuple[float, float]:
    """Bounds wide enough to be mapped onto [-1, 1].

    A spectrum of one point (``A = lambda M``) has no width of its own, and
    ``A = 0`` has no scale either. The interval then supplies one.
    """
    width = _RESOLUTION * (max(abs(lmin), abs(lmax)) or _RESOLUTION * max(abs(a), abs(b)))
    return (lmin - width, lmax + width) if lmax - lmin < width else (lmin, lmax)


def _mass_size(pencil: Pencil, seed: int) -> float:
    """``||M x||`` for a random ``x`` with ``x^H M x = 1``."""
    Mx = random_bunit(pencil, np.random.default_rng([seed, 5]), light=True)[1]
    return float(pencil.residual_norms(Mx[:, None])[0])


def _scaled_norm(pencil: Pencil, seed: int, inverse: bool = False) -> float:
    """Norm of ``M`` scaled to a unit diagonal, or of its inverse, estimated from below."""
    d = 1. / np.sqrt(pencil.B.diagonal().real)

    def product(v: np.ndarray) -> np.ndarray:
        return pencil.solve(v / d) / d if inverse else d * pencil.bmul(d * v)

    return norm_estimate(product, pencil.random(np.random.default_rng([seed, 7])), pencil.norms)


def residual_limit(pencil: Pencil, default: float, a: float, b: float, lmin: float,
                   lmax: float, seed: int) -> Tuple[float, float]:
    """``default`` relative to ``||M x||`` times ``max(|a|, |b|)`` or the width of the spectrum.

    Also returns ``||M x||`` for a random ``x`` with ``x^H M x = 1``.

    A residual cannot fall below the rounding errors, those of the products are
    measured by their linearity.
    """
    size, width = max(abs(lmin), abs(lmax)), lmax - lmin
    (x, Mx), (u, _) = (random_bunit(pencil, np.random.default_rng([seed, i]), light=True)
                       for i in (5, 6))

    def norm(r: np.ndarray) -> float:
        return float(pencil.residual_norms(r[:, None])[0])

    mass = norm(Mx)
    noise = sum(scale * norm(B(x + u) - B(x) - B(u))
                for scale, B in ((1., lambda v: pencil.A @ v), (size, pencil.bmul)))
    pencil.matvecs += 3
    if width <= _RESOLUTION * size:
        # The matrix can be zero.
        return max(1e3 * EPS * size * mass, 30. * noise, np.finfo(float).tiny), mass
    scale = min(max(abs(a), abs(b)), size, width)
    rounding = max(min(1e3 * EPS * size, 1e-6 * width), 10. * EPS * size)
    return max(max(default * scale, rounding) * mass, min(30. * noise, 1e-2 * width * mass)), mass


def cut_slices(dos: SpectralDensity, a: float, b: float, lmin: float, lmax: float, nslices: int,
               npts: int) -> np.ndarray:
    """Slices of ``[a, b]``, one if its part of the spectrum is too narrow to divide."""
    left, right = max(a, lmin), min(b, lmax)
    if "point" in dos.info or right - left <= 100 * _RESOLUTION * max(abs(lmin), abs(lmax)):
        # The remaining slices are empty.
        return np.r_[a, np.full(nslices, b)]
    # The count is interpolated on the grid. Exact cuts could make a slice inside
    # a cluster so narrow that its filter gets very expensive.
    cuts = slice_interval(dos, left, right, nslices, npts, bisect=False)
    cuts[0], cuts[-1] = a, b
    return cuts


def solve_slice(pencil: Pencil, method: str, sa: float, sb: float, first: bool, lmin: float,
                lmax: float, k: int, opts: Dict[str, Any], tol: float, mass: float,
                error: float, ends: Tuple[float, float], rng: np.random.Generator
                ) -> Tuple[SliceResult, np.ndarray, float]:
    """The eigenpairs in ``[sa, sb]``, about ``k`` of them expected, and the limit used.

    The rounding errors of a filter grow with its degree. ``tol`` is raised to
    that level, with ``mass`` the size of ``||M x||`` (0 keeps ``tol``). ``error`` is the error
    of an eigenvalue that ``tol`` allows, ``ends`` are those of the whole interval.
    """
    n = pencil.n
    # Filter and accept on a slightly wider interval, so an eigenvalue on a slice
    # end is inside, also if its error moves it across. The merge drops copies
    # found by two neighbours.
    pad = max(1e-8 * (lmax - lmin), _RESOLUTION * max(abs(lmin), abs(lmax)),
              min(2. * error, 0.1 * (sb - sa)))
    # The filter sees the eigenvalues that the solves with M give.
    left, right = np.abs(np.clip([sa, sb], lmin, lmax))
    if pencil.rounding:
        left = right = max(left, right)
    moved = pencil.solve_error / (1. - pencil.solve_error)
    fa, fb = sa - pad - moved * float(left), sb + pad + moved * float(right)
    if fb < lmin or fa > lmax or (sa == sb and not first):
        empty = np.zeros(0)
        return (SliceResult((sa, sb), empty, empty, 0, 0, 0, True),
                np.empty((pencil.nloc, 0), pencil.dtype), tol)
    # Tolerances relative to an end must not exceed those of the spectrum.
    size = max(abs(lmin), abs(lmax))
    fa, fb = max(fa, -2. * size), min(fb, 2. * size)
    k = max(1, min(k, n))
    f = find_pol(fa, fb, lmin, lmax, damping=opts["damping"], thresh_int=opts["thresh_int"],
                 thresh_ext=opts["thresh_ext"], max_deg=opts["max_deg"], deg=opts["filter_deg"])
    tol = max(tol, mass * min(EPS * f.deg * size, 1e-2 * (fb - fa)))
    m = opts["mlan"]
    m = min(max(opts["basis"][0] * k, opts["basis"][1]) if m is None else m, n)
    strict = max(1e-9, 10. * pencil.solve_error if pencil.rounding else 0.) * size
    # Rounding errors of the residual, seen through the inverse of the mass matrix.
    sides = Sides((*ends, fa, fb), strict,
                  max(1e-9, 30. * np.sqrt(pencil.solve_error * EPS)) * size, 1e3 * EPS * size)
    limit = None if method == "PLanN" else opts["limit"]
    its = limit or opts.get("max_its", 0)
    out: SliceSolve
    if method == "PLanN":
        out = lanczos_nr(pencil, f, fa, fb, mlan=m, tol=tol, rng=rng, sides=sides)
    elif method == "PLanR":
        out = lanczos_tr(pencil, f, fa, fb, nev=k, mlan=m, tol=tol, rng=rng,
                         max_its=its if limit else its * m, sides=sides)
    else:
        out = subspace_iteration(pencil, f, fa, fb, nev=k, max_its=its, tol=tol, rng=rng,
                                 sides=sides)
    if f.kind != 3:
        block = min(block_size(k), n) if method == "PSI" else 1
        m = min(max(m, 2 * len(out.eigenvalues) + 60, 100), n)
        # About as many filter applications as the main solve took, or what max_its leaves.
        budget = (limit - out.steps) * block if limit else max(out.steps * block, 4 * m)
        out = complete_slice(pencil, f, fa, fb, out, tol=tol, rng=rng, mlan=m, budget=budget,
                             block=block, sides=sides)
    return (SliceResult((sa, sb), out.eigenvalues, out.residuals, k, f.deg, out.steps,
                        out.converged), out.eigenvectors, tol)


def merge_slices(pencil: Pencil, A: Any, lams: List[np.ndarray],
                 vecs: List[np.ndarray], size: float) -> Tuple[np.ndarray, np.ndarray]:
    """Sort the pairs of all slices and drop copies found by two of them.

    Pairs of different slices with the same eigenvalue form a group. Its
    vectors span the part of the eigenspace that was found, and a Rayleigh-Ritz
    step inside the group gives an orthonormal basis of it. In the Gram matrix of
    the normalized vectors a copy gives the eigenvalues 2 and 0. ``size`` is
    the spectral radius.
    """
    def eigh(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        G = pencil.total(X.conj().T @ Y)
        return pencil.small(np.linalg.eigh, 0.5 * (G + G.conj().T))

    lam = np.concatenate(lams)
    X = np.hstack(vecs)
    order = np.argsort(lam, kind="stable")
    lam, X = lam[order], X[:, order]
    if lam.size < 2:
        return lam, X
    # Two estimates of a zero eigenvalue can differ by orders of magnitude.
    gap = max(1e-10 * float(np.max(np.abs(lam))), 100 * EPS * size)
    sources = np.repeat(np.arange(len(lams)), [len(w) for w in lams])[order]
    out_l, out_x = [], []
    for g in np.split(np.arange(lam.size), np.flatnonzero(np.diff(lam) > gap) + 1):
        # The pairs of one slice are orthonormal. Rotating them again could push
        # the residual of one pair above the limit.
        if np.all(sources[g] == sources[g[0]]):
            out_l.append(lam[g])
            out_x.append(X[:, g])
            continue
        w, U = eigh(X[:, g], pencil.bmul(X[:, g]))
        keep = w > 0.5
        Y = (X[:, g] @ U[:, keep]) / np.sqrt(w[keep])
        mu, Z = eigh(Y, A @ Y)
        out_l.append(mu)
        out_x.append(Y @ Z)
    return np.concatenate(out_l), np.hstack(out_x)


def _independent(pencil: Pencil, A: Any, bmul: Callable[[np.ndarray], np.ndarray], Y: np.ndarray,
                 tol: float, a: float, b: float, error: float) -> np.ndarray:
    """Which normalized columns of ``Y`` are eigenvectors to ``tol`` with eigenvalues in [a, b]."""
    AY, BY = A @ Y, bmul(Y)
    mu = pencil.inner(Y, AY).real
    res = pencil.norms(AY - BY * mu)
    slack = np.minimum(res, 1e-3 * (b - a)) + error
    return (res < tol) & (mu >= a - slack) & (mu <= b + slack)


def _not_converged(records: Sequence[SliceResult], lam: np.ndarray, slack: Any) -> None:
    """Mark the slices that eigenvalues ``lam`` belong to, up to ``slack``."""
    for rec in records:
        lo, hi = rec.interval
        if np.any((lam >= lo - slack) & (lam <= hi + slack)):
            rec.converged = False


def _quotient_errors(pencil: Pencil, X: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Rounding errors of the Rayleigh quotients of ``X``, for vectors with ``x^H B x = 1``.

    They are relative to ``|x|^H |B| |x|``, which reaches the condition number of ``B``.
    """
    if not explicit(pencil.B):
        return np.zeros(X.shape[1])
    squares = pencil.norms(X * np.sqrt(np.abs(pencil.B.diagonal()))[:, None]) ** 2
    # From a condition number of about 1e13 on there is a warning.
    return size * np.minimum(2. * EPS * _scaled_norm(pencil, seed) * squares, 1e-3)


def _residual_errors(pencil: Pencil, M: Any, R: np.ndarray, res: np.ndarray,
                     dscale: Optional[np.ndarray]) -> np.ndarray:
    """Estimates of the norms of R in M⁻¹, which bound the eigenvalue errors."""
    if M is None:
        return res
    # A lower bound, sharp up to the condition of the diagonally scaled M.
    Z = R if dscale is None else R * dscale[:, None] ** 2
    Z = scale_power2(Z, -np.frexp(pencil.peak(Z, axis=0))[1])
    down, up = (pencil.inner(Z, Y).real for Y in (M @ Z, R))
    return np.abs(up) / np.sqrt(np.where(down > 0., down, 1.))


def original_pairs(pencil: Pencil, A: Any, M: Any, lam: np.ndarray, X: np.ndarray,
                   dscale: Optional[np.ndarray], tol: float, records: List[SliceResult],
                   size: float, a: float, b: float, fuzz: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize the merged vectors and check their residuals with the caller's matrices.

    Eigenvalues farther outside ``[a, b]`` than rounding errors explain are dropped. ``fuzz``
    holds those of the quotients, and ``size`` is the spectral radius.
    """
    slack = 1e3 * EPS * size
    if not lam.size:
        return lam, X, np.zeros(0)
    if dscale is not None:
        X = X * dscale[:, None]
    MX = X if M is None else M @ X
    norms = np.sqrt(pencil.inner(X, MX).real)
    X = X / norms
    # Not MX / norms: with an ill-conditioned M its rounding errors would show in the quotients.
    MX = X if M is None else M @ X
    AX = A @ X
    # The Rayleigh quotients of the normalized vectors.
    lam = lam + pencil.inner(X, AX - MX * lam).real
    order = np.argsort(lam, kind="stable")
    lam, X, fuzz = lam[order], X[:, order], fuzz[order]
    R = AX[:, order] - MX[:, order] * lam
    res = pencil.norms(R)
    away = np.maximum(a - lam, lam - b)
    if np.any(away > 0.):
        error = _residual_errors(pencil, M, R, res, dscale)
        near = away <= 10. * (error + EPS * np.abs(lam)) + fuzz
        if M is None:
            # With M the errors grow with its condition number.
            near &= away <= .03 * slack
        # These could be inside.
        _not_converged(records, np.clip(lam[~near & (away < error) & (error > 1e-8 * size)], a, b),
                       0.)
        lam, X, res, fuzz = lam[near], X[:, near], res[near], fuzz[near]
    ok = res < tol
    _not_converged(records, lam[~ok], slack + fuzz[~ok])
    return lam[ok], X[:, ok], res[ok]


def orthonormalize(pencil: Pencil, A: Any, M: Any, lam: np.ndarray, X: np.ndarray,
                   res: np.ndarray, tol: float, records: Sequence[SliceResult] = (),
                   a: float = -np.inf, b: float = np.inf, error: float = 0.
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A Rayleigh-Ritz step on the pairs of all slices.

    Vectors of two slices are orthogonal only up to their residuals over the
    distance of the eigenvalues. The step is kept if all pairs pass the test again,
    or if two slices found the same pair and a large ``tol`` hid that. A slice whose
    pair fails the test then has not converged. ``error`` is the rounding error of ``lam``.
    """
    if lam.size < 2:
        return lam, X, res
    MX = X if M is None else M @ X
    G = pencil.total(X.conj().T @ MX)
    if np.max(np.abs(G - np.eye(len(G)))) <= 1e-12:
        return lam, X, res
    w, U = pencil.small(np.linalg.eigh, 0.5 * (G + G.conj().T))
    keep = w > 0.25
    copies = not np.all(keep)
    rest = ~keep & (w > 1e-10)
    if np.any(rest):
        # Two slices can also find two vectors of one eigenspace that are almost parallel.
        keep[rest] = _independent(pencil, A, lambda Y: Y if M is None else M @ Y,
                                  (X @ U[:, rest]) / np.sqrt(w[rest]), tol, a, b, error)
    Y = (X @ U[:, keep]) / np.sqrt(w[keep])
    MY = Y if M is None else M @ Y
    mu, Z, _ = project(pencil, A @ Y, Y, MY, np.eye(Y.shape[1]))
    Y = Y @ Z
    # Of the returned vectors, not A Y times Z.
    new = pencil.norms(A @ Y - (Y if M is None else M @ Y) * mu)
    ok = new < tol
    # Of two vectors that were almost parallel, one can belong to an eigenvalue outside.
    moved = np.minimum(new, 1e-3 * (b - a)) + error
    ok &= (mu >= min(a, np.min(lam)) - moved) & (mu <= max(b, np.max(lam)) + moved)
    if not copies and not np.all(ok):
        return lam, X, res
    _not_converged(records, np.clip(mu[new >= tol], a, b), 0.)
    return mu[ok], Y[:, ok], new[ok]


def _scaled(A: Any, M: Any) -> Tuple[Any, Any, np.ndarray]:
    """``(D A D, D M D)`` with a unit diagonal of the mass matrix."""
    d = 1.0 / np.sqrt(M.diagonal())
    D = sp.diags(d)
    if sp.issparse(A):
        return (D @ A @ D).tocsr(), (D @ M @ D).tocsr(), d
    D_ = aslinearoperator(D)
    return D_ @ A @ D_, (D @ M @ D).tocsr(), d


def _options(method: Any, generalized: bool, tol, dos, dos_deg, dos_nvec, nev, nev_factor, mlan,
             max_its, damping, thresh_int, thresh_ext, max_deg, filter_deg) -> Tuple[str, dict]:
    names = {m.lower(): m for m in METHODS}
    if not isinstance(method, str) or method.lower() not in names:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    method = names[method.lower()]
    opts = dict((_GENERALIZED if generalized else _STANDARD)[method])
    if dos not in (None, "kpm", "lanczos"):
        raise ValueError("dos must be 'kpm' or 'lanczos'")
    if damping is not None and check_int(damping, "damping") > 2:
        raise ValueError("damping must be 0 (none), 1 (Jackson) or 2 (Lanczos sigma)")
    for name, value in (("thresh_int", thresh_int), ("thresh_ext", thresh_ext)):
        if value is not None and not check_positive(value, name) < 1:
            raise ValueError(f"{name} must lie in (0, 1), got {value}")
    given = dict(dos=dos, damping=damping, thresh_int=thresh_int, thresh_ext=thresh_ext,
                 steps=None if dos_deg is None else check_int(dos_deg, "dos_deg", 1),
                 nvec=None if dos_nvec is None else check_int(dos_nvec, "dos_nvec", 1))
    opts.update({key: value for key, value in given.items() if value is not None})
    opts.update(limit=None if max_its is None else check_int(max_its, "max_its", 1),
                mlan=None if mlan is None else check_int(mlan, "mlan", 1),
                nev=None if nev is None else check_int(nev, "nev", 1),
                nev_factor=check_positive(nev_factor, "nev_factor"),
                absolute=None if tol is None else check_positive(tol, "tol"),
                max_deg=check_int(max_deg, "max_deg", 1),
                filter_deg=check_int(filter_deg, "filter_deg", 0))
    return method, opts


def evsl(A: Any, M: Any = None, a: float = 0.0, b: float = 1.0, method: str = "PLanN",
         nslices: int = 1, *, tol: Optional[float] = None,
         bounds: Optional[Tuple[float, float]] = None, dos: Optional[str] = None,
         dos_deg: Optional[int] = None, dos_nvec: Optional[int] = None,
         nev: Optional[int] = None, nev_factor: float = 1.2, mlan: Optional[int] = None,
         max_its: Optional[int] = None, damping: Optional[int] = None,
         thresh_int: Optional[float] = None, thresh_ext: Optional[float] = None,
         max_deg: int = 10000, filter_deg: int = 0, diag_scale: bool = True,
         eigvecs: bool = True, seed: int = 0,
         backend: Optional[str] = None, bsolve: Any = "lu", bsqrt: Any = None,
         bsolve_tol: float = 1e-12, bsolve_deg: int = 500, n: Optional[int] = None,
         hermitian: bool = False, groups: Optional[int] = None) -> EigResult:
    """All eigenpairs of ``A x = lambda M x`` with ``a <= lambda <= b``.

    ``method`` is ``"PLanN"`` (Lanczos without restart), ``"PLanR"`` (thick-restart
    Lanczos) or ``"PSI"`` (subspace iteration), all with a Chebyshev polynomial
    filter.  ``nslices`` divides ``[a, b]`` into slices with about equal numbers of
    eigenvalues.  Options left as ``None`` take the defaults of EVSL's drivers.

    ``A``, ``M``, ``n``, ``bsolve``, ``bsqrt``, ``bsolve_tol``, ``bsolve_deg``
    and ``hermitian`` are those of :func:`spectral_density`, with a smaller default of
    ``bsolve_tol``, since its errors go into the residuals.  Only products with ``A``
    are needed.  ``bounds`` must enclose the spectrum, by default
    :func:`spectrum_bounds` finds them.  ``diag_scale`` scales a real pencil with
    an explicit ``M`` to a unit diagonal of ``M``.

    Each slice is searched again orthogonally to the vectors found, until a random
    start vector shows that no eigenvalue is left.  This adds pairs that the method
    missed, such as further copies of a repeated eigenvalue.

    ``nev`` replaces the estimated count of each slice, and ``mlan`` the size of the Lanczos
    basis.  ``max_its`` bounds the iterations of ``"PSI"`` or the filter applications of
    ``"PLanR"`` for each slice, the search for missed pairs included.
    ``dos``, ``dos_deg`` and ``dos_nvec`` choose the density estimate.
    ``damping`` is 0 (none), 1 (Jackson) or 2 (Lanczos sigma).  The degree of the filter
    grows until its value at the ends of a slice is at most ``thresh_int`` (inside the spectrum) or
    ``thresh_ext`` (at one end of it), or up to ``max_deg``.  ``filter_deg`` fixes it instead.
    At an end of the spectrum the degree stops where that value falls below 1e-3, since a
    stronger filter only makes the vectors less accurate.

    A pair is returned if its residual ``||A x - lambda M x||`` with ``x^H M x = 1``
    is below ``info["tol"]``.  A given ``tol`` is absolute.  The default is relative to
    ``||M x||`` times ``max(|a|, |b|)`` or the width of the spectrum, whichever is
    smaller, with a factor from 1e-6 (``PLanN``) to 1e-10 (``PSI``), and at least ten machine
    precisions times the condition number of ``M``.
    A slice that stops early raises a ``RuntimeWarning`` and has ``converged=False``
    in ``info["slice_results"]``.  So does an interval that is too narrow for the rounding
    errors, which grow with the spectral radius.

    ``A`` and ``M`` can also be distributed by rows, with the same layout. All processes call this
    with the same options and get the local rows of the eigenvectors. The processes form
    ``groups`` groups, by default one for each slice or process. The groups share the slices
    and the processes of a group its rows. A factorization of ``M`` needs one process in each
    group. Otherwise ``bsolve="lu"`` also means the polynomial. Functions for ``M^{-1}`` get
    and return local rows, with ``groups=1``.
    """
    given = dict(locals())
    groups = given.pop("groups")
    if layout_of(A) is None:
        if groups is not None:
            raise ValueError("groups needs a distributed matrix")
        return _evsl(**given)
    from schurilu.eigen._evsl._rows import Groups, RowMatrix
    from schurilu.eigen._extreme import _check_symmetric_rows, numpy_rows

    op, rows = numpy_rows(A)
    options = {key: value for key, value in given.items() if key not in ("A", "M")}
    functions = [callable(options.pop(name)) for name in ("bsolve", "bsqrt")]
    rows.require_same((options, functions, groups, M is None), "options")

    def compatible() -> None:
        if M is not None and not rows.compatible(layout_of(M)):
            raise ValueError("M must be distributed like A, with layout=A.layout")
        if op.dtype.kind == "c" and not hermitian:
            raise TypeError("a complex matrix needs hermitian=True")

    rows.checked("matrices", compatible)
    pair = RowMatrix(op), None if M is None else RowMatrix(numpy_rows(M)[0])
    # Functions of the caller know only the layout of A.
    fixed = any(functions) or not all(X is None or X.explicit for X in pair)
    count = 1 if fixed else min(check_int(nslices, "nslices", 1), rows.comm.size)
    if groups is not None:
        count = check_int(groups, "groups", 1)
        if count > rows.comm.size:
            raise ValueError("more groups than processes")
        if count > 1 and fixed:
            raise ValueError("functions for a matrix or for M^-1 need groups=1")
    for X in pair:
        if X is not None:
            _check_symmetric_rows(X.op, rows)
    if rows.comm.size == 1 and all(X is None or X.explicit for X in pair):
        given.update(A=op._local_rows, M=pair[1] and pair[1].op._local_rows)
        return _evsl(**given)
    team = Groups(*pair, count, diag_scale and not hermitian and not any(functions), hermitian)

    def run() -> EigResult:
        try:
            return _evsl(team=team, **given)
        except ValueError as exc:
            if type(exc) is ValueError:
                raise
            # The other processes know the type of this one, but not of its subclasses.
            raise ValueError(str(exc)) from exc

    try:
        # A filter can make a warning an error on one process, so they come after the last message.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = rows.checked("eigen.evsl", run)
    finally:
        team.close()
    for w in {(w.category, str(w.message)): w for w in caught}.values():
        warnings.warn(w.message, stacklevel=2)
    return result


def _evsl(A: Any, M: Any, a: float, b: float, method: str, nslices: int, *, tol, bounds, dos,
          dos_deg, dos_nvec, nev, nev_factor, mlan, max_its, damping, thresh_int, thresh_ext,
          max_deg, filter_deg, diag_scale, eigvecs, seed, backend, bsolve, bsqrt, bsolve_tol,
          bsolve_deg, n, hermitian, team: Any = None) -> EigResult:
    a, b = check_interval((a, b), "[a, b]")
    nslices = check_int(nslices, "nslices", 1)
    method, opts = _options(method, M is not None, tol, dos, dos_deg, dos_nvec, nev, nev_factor,
                            mlan, max_its, damping, thresh_int, thresh_ext, max_deg, filter_deg)
    bounds = None if bounds is None else _check_bounds(bounds)
    rng = np.random.default_rng(check_int(seed, "seed", 0))
    dscale = None
    if team is not None:
        A, M, dscale = team.A, team.M, team.dscale
    A_, M_ = A, M
    if (team is None and diag_scale and not hermitian and not callable(bsolve)
            and not callable(bsqrt)
            and (sp.issparse(M) or isinstance(M, (np.ndarray, list, tuple)))):
        if n is None and hasattr(M, "shape") and not hasattr(A, "shape"):
            n = M.shape[0]
        A = as_operator(A, n, "A")
        M = as_operator(M, A.shape[0], "M")
        A_, M_ = A, M
        # Other diagonals cannot belong to a definite M, which the factorization reports.
        if np.all(M.diagonal() > 0.):
            A_, M_, dscale = _scaled(A, M)
    pencil = _pencil(A_, M_, n, bsolve, bsqrt, rng, hermitian, seed, bsolve_tol, bsolve_deg)
    n = pencil.n
    solver = pencil
    if team is not None and team.count > 1:
        pencil.groups = team
        pencil.solve_error = pencil.first(lambda: pencil.solve_error)
    if dscale is None:
        A, M = pencil.A, pencil.B
    else:
        pencil.residual_scale = 1.0 / dscale
    pencil.backend = _backend._resolve(backend)
    # A polynomial for the inverse reports a large condition number by itself.
    if (explicit(pencil.B) and getattr(pencil, "bsolve_kind") != "poly"
            and not pencil.peak((pencil.B.diagonal().real <= 0.).astype(float))):
        condition = pencil.first(
            lambda: _scaled_norm(pencil, seed) * _scaled_norm(pencil, seed, inverse=True))
        if not condition * EPS < .002:
            warnings.warn(f"eigen.evsl: M has a condition number of about {condition:.0e} after "
                          "scaling its diagonal to 1, eigenvalues can be missing",
                          RuntimeWarning, stacklevel=3)
        if not pencil.solve_error and not condition * EPS < 1e-9:
            # It moves the eigenvalues that the filter sees, like that of a given bsolve.
            pencil.solve_error = min(condition * EPS, .5)
            pencil.rounding = True
        # The errors of the solves stay in the vectors, and so in the residuals.
        opts["tol"] = max(opts["tol"], min(10. * condition * EPS, 1e-6))

    times: Dict[str, float] = {}
    start = time.perf_counter()
    (lmin, lmax), rng = pencil.first(
        lambda: (lanczos_bounds(pencil, rng=rng) if bounds is None else bounds, rng))
    # The solver sees the eigenvalues that the solves with M give. The computed bounds allow for
    # errors relative to each eigenvalue.
    if pencil.rounding:
        shift = 2. * pencil.solve_error * max(abs(lmin), abs(lmax))
        lmin, lmax = lmin - shift, lmax + shift
    elif bounds is not None and pencil.solve_error:
        shift = pencil.solve_error / (1. - pencil.solve_error)
        lmin, lmax = lmin - shift * abs(lmin), lmax + shift * abs(lmax)
    times["bounds"] = time.perf_counter() - start
    limit, mass = opts["absolute"], 0.
    if limit is None:
        limit, mass = pencil.first(
            lambda: residual_limit(pencil, opts["tol"], a, b, lmin, lmax, seed))
    error = limit / (mass or pencil.first(lambda: _mass_size(pencil, seed)))
    info: Dict[str, Any] = dict(method=method, lmin=lmin, lmax=lmax, tol=limit, seed=seed,
                                backend=pencil.backend, times=times, ecount=0.,
                                ecount_stderr=0., slices=np.array([a, b]), slice_results=[])
    info.update(getattr(pencil, "stats", {}))
    lam, res = np.zeros(0), np.zeros(0)
    X = np.zeros((pencil.nloc if team is None else team.rows.nloc, 0), dtype=pencil.dtype)
    # Rounding error allowed to an eigenvalue on an end of [a, b].
    slack = 1e3 * EPS * max(abs(lmin), abs(lmax))
    if b >= lmin - slack and a <= lmax + slack:
        start = time.perf_counter()
        options = dict(interval=None, npts=2, nvec=opts["nvec"], deg=opts["steps"], damping=1,
                       sigma=None, bounds=(lmin, lmax), seed=seed)
        try:
            density = _density(pencil, rng, method=opts["dos"], msteps=opts["steps"], **options)
        except BoundsError:
            if bounds is not None:
                raise
            # The errors of the solves with an ill-conditioned M are too large for KPM.
            density = _density(pencil, rng, method="lanczos",
                               msteps=_STANDARD["PLanN"]["steps"], **options)
        lmin, lmax = spectral_range(lmin, lmax, a, b)
        whole = "point" in density.info
        count = float(n) if whole else density.count(max(a, lmin), min(b, lmax))
        npts = 100 * nslices if opts["dos"] == "lanczos" else int(10 * max(count, 1.))
        cuts = cut_slices(density, a, b, lmin, lmax, nslices, npts)
        info.update(ecount=count, slices=cuts,
                    ecount_stderr=density.count_stderr(max(a, lmin), min(b, lmax)))
        times["density"] = time.perf_counter() - start
        start = time.perf_counter()
        # An interval too narrow to divide is all in the first slice.
        parts = 1 if whole or cuts[1] == cuts[-1] else nslices
        tasks = []
        for i, (sa, sb) in enumerate(zip(cuts[:-1], cuts[1:])):
            k = opts["nev"]
            if k is None and M is not None and not whole:
                k = int(density.count(sa, sb)) + 2
            elif k is None:
                k = int(opts["nev_factor"] * int(1 + count / parts))
            tasks.append((i, float(sa), float(sb), k))

        def solve(i: int, sa: float, sb: float, k: int) -> Tuple[SliceResult, np.ndarray, float]:
            # Slices that run at the same time need their own random numbers.
            own = rng if team is None or nslices == 1 else np.random.default_rng([seed, 10, i])
            # The merge can add the residuals of two copies.
            return solve_slice(pencil, method, sa, sb, i == 0, lmin, lmax, k, opts, 0.5 * limit,
                               mass, 0.5 * error, (a, b), own)

        if team is None:
            records, vecs, limits = map(list, zip(*(solve(*t) for t in tasks)))
        else:
            records, vecs, limits = team.solve(tasks, solve, pencil.dtype)
            times["slices_here"] = team.busy
            pencil, (A, M), dscale = team.merger(pencil), team.given, team.local_scale
        info["slice_results"] = records
        limits = [limit] + [2. * used for used in limits]
        info["tol"] = limit = max(limits)
        times["slices"] = time.perf_counter() - start
        size = max(abs(lmin), abs(lmax))
        lam, X = merge_slices(pencil, _Counted(pencil.A, pencil),
                              [r.eigenvalues for r in records], vecs, size)
        fuzz = _quotient_errors(pencil, X, size, seed)
        own = quotient_errors(pencil, lam, X)
        # The quotients are computed again from A and M, and decide.
        wide = slack + np.maximum(fuzz, 10. * own)
        fuzz = np.where((fuzz > 0.) & (own > 0.), np.minimum(fuzz, own), np.maximum(fuzz, own))
        inside = (lam >= a - wide) & (lam <= b + wide)
        A = _Counted(A, pencil)
        lam, X, res = original_pairs(pencil, A, M, lam[inside], X[:, inside], dscale, limit,
                                     records, size, a, b, fuzz[inside])
        if nslices > 1:
            lam, X, res = orthonormalize(pencil, A, M, lam, X, res, limit, records, a, b,
                                         10. * float(np.max(own[inside], initial=0.)))
        for rec in records:
            if not rec.converged:
                warnings.warn("eigen.evsl: slice [{!r}, {!r}] stopped before convergence, "
                              "eigenvalues can be missing".format(*rec.interval),
                              RuntimeWarning, stacklevel=3)
        outside = float(np.maximum(a - lam, lam - b).max(initial=0.))
        if b > a and outside > 1e-3 * (b - a):
            for rec in records:
                rec.converged = False
            warnings.warn(f"eigen.evsl: with a spectral radius of {size:.1e} rounding errors do not "
                          f"show which eigenvalues are in [{a!r}, {b!r}], some are up to "
                          f"{outside:.1e} outside", RuntimeWarning, stacklevel=3)
    elif bounds is not None:
        # Nothing else shows that the bounds are too narrow.
        ends = pencil.first(lambda: bounds_or_point(pencil, rng=rng))
        if (ends.last > lmax + slack and a <= ends.hi if a > lmax
                else ends.first < lmin - slack and b >= ends.lo):
            raise BoundsError(f"bounds [{lmin!r}, {lmax!r}] do not enclose the spectrum, "
                              f"which reaches {ends.last if a > lmax else ends.first:g}")
    counts = np.array([pencil.matvecs, pencil.solves])
    if team is not None:
        counts = team.products(solver, pencil)
    info.update(matvecs=int(counts[0]), solves=int(counts[1]))
    return EigResult(lam, X if eigvecs else None, res, info)
