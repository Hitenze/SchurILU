# SPDX-License-Identifier: LGPL-2.1-only
"""EVSL-style spectrum slicing with filtered eigensolvers.

Follows R. Li, Y. Xi, L. Erlandson, Y. Saad, "The Eigenvalues Slicing Library
(EVSL): Algorithms, Implementation, and Software", SIAM J. Sci. Comput. 41(4)
(2019); H. Fang, Y. Saad, SIAM J. Sci. Comput. (2012); L. Lin, Y. Saad, C. Yang,
SIAM Review (2016). Interface and defaults: docs/eigen.md.

Flow of :func:`evsl` (one call = one EVSL test driver run):

1. bounds ``[lmin, lmax]`` of the spectrum (thick-restart Lanczos);
2. a density of states estimate (KPM or Lanczos) gives the eigenvalue count
   in ``[a, b]`` and the slice break points with equal counts;
3. per slice: a filter (Chebyshev polynomial for ``PLanN/PLanR/PSI``, rational
   for ``RLanN/RLanR``) and a filtered eigensolver (Lanczos without restart,
   thick-restart Lanczos, or subspace iteration);
4. results of all slices are merged and sorted.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

from schurilu import backend as _backend
from schurilu.eigen._evsl._dos import (ProbeCounts, kpm_dos, lanczos_bounds, lanczos_dos,
                                      slice_interval)
from schurilu.eigen._evsl._filter import RatFilter, find_pol
from schurilu.eigen._evsl._hermitian import HermitianPencil
from schurilu.eigen._evsl._lsrat import LSRatFilter
from schurilu.eigen._evsl._operators import OperatorPencil, _real_output, as_operator
from schurilu.eigen._evsl._ops import EPS, Pencil, column_norms
from schurilu.eigen._evsl._refine import check_refinement, refine_pairs
from schurilu.eigen._evsl._solvers import (complete_slice, lanczos_nr, lanczos_tr,
                                         subspace_iteration)
from schurilu.eigen._hermitian import complex_output, hermitian_mode, hermitian_pencil
from schurilu.eigen._params import (check_int, check_interval, check_pencil, check_positive,
                                   is_operator, scaled_start)
from schurilu.eigen._result import EigResult, SliceResult
from schurilu.eigen._shift import ShiftSolver, shift_options

METHODS = ("PLanN", "PLanR", "PSI", "RLanN", "RLanR")
_ALIASES = {m.lower(): m for m in METHODS}
_ALIASES.update({"nr": "PLanN", "tr": "PLanR", "si": "PSI"})

# Defaults of the EVSL 1.1.1 test drivers (TESTS/*/MM*.c for the standard
# problem, TESTS/GEN/MM*.c for the generalized one).  "dos" is the DOS method,
# "dos_deg" the KPM degree or Lanczos steps, "per_slice" says whether the
# number of wanted eigenvalues per slice comes from the slice's own estimate
# (+2) or from the total (x1.2).
_STANDARD: Dict[str, Dict[str, Any]] = {
    "PLanN": dict(tol=1e-6, dos="lanczos", dos_deg=80, dos_nvec=30, kpm_damping=1,
                  damping=2, thresh_int=0.8, thresh_ext=0.2, mlan=(5, 300), max_its=None),
    "PLanR": dict(tol=1e-8, dos="kpm", dos_deg=300, dos_nvec=60, kpm_damping=1,
                  damping=2, thresh_int=0.8, thresh_ext=0.2, mlan=(4, 300), max_its=3),
    "PSI": dict(tol=1e-10, dos="kpm", dos_deg=300, dos_nvec=60, kpm_damping=1,
                damping=0, thresh_int=0.5, thresh_ext=0.2, mlan=None, max_its=1000),
    "RLanN": dict(tol=1e-6, dos="kpm", dos_deg=300, dos_nvec=60, kpm_damping=0,
                  mlan=(4, 300), max_its=None),
    "RLanR": dict(tol=1e-8, dos="kpm", dos_deg=300, dos_nvec=100, kpm_damping=0,
                  mlan=(4, 300), max_its=3),
}
_GENERALIZED: Dict[str, Dict[str, Any]] = {
    "PLanN": dict(tol=1e-6, dos="lanczos", dos_deg=80, dos_nvec=10, kpm_damping=1,
                  damping=2, thresh_int=0.8, thresh_ext=0.2, mlan=(5, 300), max_its=None),
    "PLanR": dict(tol=1e-6, dos="kpm", dos_deg=50, dos_nvec=40, kpm_damping=1,
                  damping=2, thresh_int=0.8, thresh_ext=0.2, mlan=(4, 100), max_its=3),
    "PSI": dict(tol=1e-10, dos="kpm", dos_deg=300, dos_nvec=60, kpm_damping=1,
                damping=0, thresh_int=0.5, thresh_ext=0.2, mlan=None, max_its=1000),
    "RLanN": dict(tol=1e-6, dos="lanczos", dos_deg=40, dos_nvec=10, kpm_damping=0,
                  mlan=(4, 300), max_its=None),
    "RLanR": dict(tol=1e-6, dos="kpm", dos_deg=80, dos_nvec=40, kpm_damping=0,
                  mlan=(4, 300), max_its=3),
}


class _StartVector:
    """A random generator whose first draw of an ``n``-vector (or of the first
    column of an ``n x k`` block) is a given start vector (EVSL ``vinit``).

    Every other draw comes from the wrapped generator, so later restarts,
    deflation and the completeness check stay random.
    """

    def __init__(self, rng: np.random.Generator, v0: np.ndarray):
        self._rng, self._v0, self._used = rng, v0, False

    def standard_normal(self, size: Any = None, *args: Any, **kwargs: Any) -> Any:
        out = self._rng.standard_normal(size, *args, **kwargs)
        return self.with_start(out) if size is not None else out

    def with_start(self, out: np.ndarray) -> np.ndarray:
        """Insert the supplied vector once, including on a local row block."""
        if not self._used:
            shape = out.shape
            if shape[0] == self._v0.size and len(shape) in (1, 2):
                self._used = True
                if len(shape) == 1:
                    out = self._v0.copy()
                else:
                    out[:, 0] = self._v0
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rng, name)


def _check_options(nev: Any, nev_factor: Any, mlan: Any, max_its: Any, damping: Any,
                   thresh_int: Any, thresh_ext: Any, max_deg: Any, filter_deg: Any,
                   num_poles: Any, pole_pow: Any) -> Tuple[Any, ...]:
    """Validate the solver options shared by the serial and the parallel driver."""
    if nev is not None:
        nev = check_int(nev, "nev", 1)
    nev_factor = check_positive(nev_factor, "nev_factor")
    if mlan is not None:
        mlan = check_int(mlan, "mlan", 1)
    if max_its is not None:
        max_its = check_int(max_its, "max_its", 1)
    if damping is not None:
        damping = check_int(damping, "damping", 0)
        if damping > 2:
            raise ValueError("damping must be 0 (none), 1 (Jackson) or 2 (Lanczos sigma)")
    for name, val in (("thresh_int", thresh_int), ("thresh_ext", thresh_ext)):
        if val is not None and not check_positive(val, name) < 1:
            raise ValueError(f"{name} must lie in (0, 1), got {val}")
    return (nev, nev_factor, mlan, max_its, damping, thresh_int, thresh_ext,
            check_int(max_deg, "max_deg", 1), check_int(filter_deg, "filter_deg", 0),
            check_int(num_poles, "num_poles", 1), check_int(pole_pow, "pole_pow", 1))


def _method_name(method: str) -> str:
    key = str(method).strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return _ALIASES[key]


# Values closer than this, relative to the spectral radius, are not told
# apart by a filter: its rounding error would exceed its variation.
_RESOLUTION = 1e-10


def spectral_range(lmin: float, lmax: float, a: float, b: float) -> Tuple[float, float]:
    """Bounds wide enough to be mapped onto [-1, 1].

    A spectrum of one point (``A = lambda M``) has no width of its own, and
    ``A = 0`` has no scale either. The interval then supplies one.
    """
    width = _RESOLUTION * max(abs(lmin), abs(lmax), _RESOLUTION * max(abs(a), abs(b)))
    return (lmin - width, lmax + width) if lmax - lmin < width else (lmin, lmax)


def edge_slack(lmin: float, lmax: float) -> float:
    """Rounding error allowed to an eigenvalue on an end of the interval."""
    return 1e3 * EPS * max(abs(lmin), abs(lmax))


def mass_size(M: Any, x: np.ndarray, dot: Callable[[Any, Any], Any] = np.vdot) -> float:
    """``||M x||`` of a typical vector of unit ``M`` norm."""
    return 1. if M is None else float(np.sqrt(np.real(dot(x, M @ x)) / np.real(dot(x, x))))


def residual_limit(tol: Optional[float], default: float, a: float, b: float, lmin: float,
                   lmax: float, mass: float) -> float:
    """An absolute ``tol``, or ``default * ||M x||`` relative to the eigenvalues.

    That is relative to ``max(|a|, |b|)`` or the width of the spectrum, whichever
    is smaller. A residual far below the rounding level can never be reached.
    """
    size, width = max(abs(lmin), abs(lmax)), lmax - lmin
    floor = 1e3 * EPS * size
    if width > _RESOLUTION * size:
        floor = max(min(floor, 1e-6 * width), 10. * EPS * size)
        size = min(size, width)
    if tol is None:
        return max(default * min(max(abs(a), abs(b)), size), floor) * mass
    return max(tol, floor * min(mass, 1.))


def slice_limit(tol: float, mass: float, deg: int, interval: Tuple[float, float], lmin: float,
                lmax: float) -> float:
    """``tol``, raised to the rounding errors of a filter, which grow with its degree.

    ``mass`` is the size of ``||M x||``. Zero keeps ``tol``.
    """
    size = max(abs(lmin), abs(lmax))
    return max(tol, 2. * mass * min(EPS * deg * size, 1e-2 * (interval[1] - interval[0])))


def cut_slices(density: Any, a: float, b: float, lmin: float, lmax: float, nslices: int,
               npts: int) -> np.ndarray:
    """Slices of ``[a, b]``, one if its part of the spectrum is too narrow to divide."""
    left, right = max(a, lmin), min(b, lmax)
    if right - left <= 100 * _RESOLUTION * max(abs(lmin), abs(lmax)):
        # The remaining slices are empty.
        return np.r_[a, np.full(nslices, b)]
    cuts = slice_interval(density, left, right, nslices, npts)
    cuts[0], cuts[-1] = a, b
    return cuts


@dataclass(frozen=True)
class _SliceSolver:
    """One filter and convergence policy for serial and distributed slices."""

    method: str
    nev: Optional[int]
    nev_factor: float
    mlan: Optional[int]
    max_its: Optional[int]
    damping: Optional[int]
    thresh_int: Optional[float]
    thresh_ext: Optional[float]
    max_deg: int
    filter_deg: int
    num_poles: int
    pole_pow: int
    rational: str
    pole_rule: str
    ls_beta: float
    mass: float = 0.    # see slice_limit
    error: float = 0.   # of an eigenvalue, allowed by the residual limit

    def run(self, pencil, i, slices, lmin, lmax, D_, ecount, rng, tol, v0=None):
        n, nslices = pencil.n, len(slices) - 1
        opts = (_GENERALIZED if pencil.generalized else _STANDARD)[self.method]
        sa, sb = float(slices[i]), float(slices[i + 1])
        # Filter and accept on a slightly wider interval, so an eigenvalue
        # lying exactly on a slice end is inside for this slice, not on the
        # filter's edge, also if its error moves it across. Copies from
        # neighbouring slices are merged later.
        pad = max(1e-8 * (lmax - lmin), _RESOLUTION * max(abs(lmin), abs(lmax)),
                  min(self.error, 0.1 * (sb - sa)))
        fa, fb = sa - pad, sb + pad
        if fb < lmin or fa > lmax or (i and sa == sb):
            rec = SliceResult((sa, sb), np.zeros(0), np.zeros(0), 0, 0, 0, True)
            return rec, np.empty((pencil.nloc, 0), dtype=pencil.dtype)
        # The margin must stay visible in the variation of a rational filter,
        # also when the interval reaches far beyond the spectrum.
        spread = max(lmax - lmin, 1e-2 * max(abs(lmin), abs(lmax)))
        fa, fb = max(fa, lmin - spread), min(fb, lmax + spread)
        if self.nev is not None:
            k = self.nev
        elif pencil.generalized:
            k = int(D_.count(sa, sb)) + 2
        else:
            k = int(self.nev_factor * int(1 + ecount / nslices))
        k = max(1, min(k, n))
        f: Any
        if self.method.startswith("P"):
            f = find_pol(fa, fb, lmin, lmax,
                         damping=opts["damping"] if self.damping is None else self.damping,
                         thresh_int=opts["thresh_int"] if self.thresh_int is None else self.thresh_int,
                         thresh_ext=opts["thresh_ext"] if self.thresh_ext is None else self.thresh_ext,
                         max_deg=self.max_deg, deg=self.filter_deg)
        elif self.rational == "ls":
            f = LSRatFilter(fa, fb, num=self.num_poles, pw=self.pole_pow,
                            pole_rule=self.pole_rule, beta=self.ls_beta)
        else:
            f = RatFilter(fa, fb, num=self.num_poles, pw=self.pole_pow)
        # The merge can add the residuals of two copies.
        tol = 0.5 * slice_limit(tol, self.mass, int(getattr(f, "deg", 0)), (sa, sb), lmin, lmax)
        if opts["mlan"] is not None:
            fac, floor = opts["mlan"]
            ml = min(max(fac * k, floor), n) if self.mlan is None else min(self.mlan, n)
        else:
            ml = 0   # PSI has no Lanczos basis in its first pass.
        srng: Any = rng if v0 is None else _StartVector(rng, v0)
        if self.method in ("PLanN", "RLanN"):
            out = lanczos_nr(pencil, f, fa, fb, mlan=ml, tol=tol, rng=srng)
        elif self.method in ("PLanR", "RLanR"):
            mi = opts["max_its"] * ml if self.max_its is None else self.max_its
            out = lanczos_tr(pencil, f, fa, fb, nev=k, mlan=ml, max_its=mi, tol=tol, rng=srng)
        else:
            mi = opts["max_its"] if self.max_its is None else self.max_its
            out = subspace_iteration(pencil, f, fa, fb, nev=k, max_its=mi, tol=tol, rng=srng)
        if v0 is not None:
            # Only a random start vector shows that nothing is left.
            out.empty = getattr(f, "kind", 0) == 3 and out.empty
        if getattr(f, "kind", 0) != 3:
            # Second pass for pairs the first one missed (repeated eigenvalues,
            # early stops). It can only add pairs, B-orthogonal to those found.
            cl = min(max(ml, 2 * len(out.eigenvalues) + 60, 100), n)
            # Budget: about the filter applications of the main solve.
            applies = out.steps * (k if self.method == "PSI" else 1)
            out = complete_slice(pencil, f, fa, fb, out, tol=tol, rng=rng, mlan=cl,
                                 budget=max(applies, 4 * cl))
        rec = SliceResult((sa, sb), out.eigenvalues, out.residuals, k,
                          int(getattr(f, "deg", 0)), out.steps, out.converged)
        return rec, out.eigenvectors


def _merge(A: Any, bmul: Callable[[np.ndarray], np.ndarray], lams: List[np.ndarray],
           vecs: List[np.ndarray], n: int, spectral_scale: float,
           layout: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate slice results and drop copies of pairs found in two slices.

    ``A`` is the (scaled) matrix and ``bmul(X) = B X`` the product with the
    (scaled) mass matrix.

    Neighbouring slices overlap slightly, so a pair near a shared end can come
    back from both.  Pairs with the same eigenvalue are grouped; the group's
    vectors span its eigenspace, and the dimension of that span (Gram
    eigenvalues of the B-normalized vectors above 1/2: a duplicate gives
    ``2`` and ``0``, two different eigenvectors give ``1`` and ``1``) is how
    many pairs are kept, rebuilt by Rayleigh-Ritz inside the group.
    """
    def eigh(X, Y):
        if layout is None:
            return np.linalg.eigh(0.5 * (X.conj().T @ Y + Y.conj().T @ X))
        G = layout.dot(X, Y)
        pair = layout.checked("slice merge", lambda: np.linalg.eigh(0.5 * (G + G.conj().T))
                              if layout.rank == 0 else None)
        return layout.comm.bcast(pair, root=0)

    if not lams:
        return np.zeros(0), np.zeros((n, 0), dtype=A.dtype)
    lam = np.concatenate(lams)
    X = np.hstack(vecs)
    order = np.argsort(lam, kind="stable")
    lam, X = lam[order], X[:, order]
    if lam.size < 2:
        return lam, X
    scale = max(float(np.max(np.abs(lam))), 1e-300)
    # If the interval contains only a zero eigenvalue, its independent
    # estimates can differ by orders of magnitude while both are roundoff.
    gap = max(1e-10 * scale, 100 * np.finfo(float).eps * spectral_scale)
    breaks = np.flatnonzero(np.diff(lam) > gap) + 1
    sources = np.repeat(np.arange(len(lams)), [len(w) for w in lams])[order]
    out_l, out_x = [], []
    for g in np.split(np.arange(lam.size), breaks):
        # Pairs from one slice are already B-orthonormal. Rotating them
        # again can push individual residuals above tol for a multiple root.
        if g.size == 1 or np.all(sources[g] == sources[g[0]]):
            out_l.append(lam[g])
            out_x.append(X[:, g])
            continue
        Xg = X[:, g]
        BXg = bmul(Xg)
        w, U = eigh(Xg, BXg)
        keep = w > 0.5
        Y = (Xg @ U[:, keep]) / np.sqrt(w[keep])
        AY = A @ Y
        mu, Z = eigh(Y, AY)
        out_l.append(mu)
        out_x.append(Y @ Z)
    return np.concatenate(out_l), np.hstack(out_x)


def _residual_errors(M: Any, R: np.ndarray, res: np.ndarray, dscale: Optional[np.ndarray],
                     layout: Any) -> np.ndarray:
    """Estimates of the norms of R in M⁻¹, which bound the eigenvalue errors."""
    if M is None:
        return res
    # A lower bound, sharp up to the condition of the diagonally scaled M.
    Z = R if dscale is None else R * dscale[:, None] ** 2
    peaks = np.max(np.abs(Z), axis=0, initial=0.)
    if layout is not None:
        peaks = layout.max(peaks)
    Z = Z / np.where(peaks > 0., peaks, 1.)
    forms = np.array([np.einsum("ij,ij->j", Z.conj(), Y).real for Y in (M @ Z, R)])
    if layout is not None:
        forms = layout.sum(forms)
    return np.abs(forms[1]) / np.sqrt(np.where(forms[0] > 0., forms[0], 1.))


def _original_pairs(A: Any, M: Any, lam: np.ndarray, X: np.ndarray,
                    dscale: Optional[np.ndarray], tol: float, records: List[SliceResult],
                    slack: float, a: float, b: float, layout: Any = None
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize and recheck the actual vectors after merging and unscaling.

    ``slack`` follows the spectral radius. When that is huge it can admit
    eigenvalues well outside ``[a, b]``. Drop those farther away than their
    residuals explain.
    """
    if not lam.size:
        # A matvec-only LinearOperator cannot stack zero columns.
        return lam, X, np.zeros(0)
    if dscale is not None:
        X = X * dscale[:, None]
    MX = X if M is None else M @ X
    sq = np.einsum("ij,ij->j", X.conj(), MX).real
    if layout is not None:
        sq = layout.sum(sq)
    nrm = np.sqrt(np.maximum(sq, 1e-300))
    X = X / nrm
    MX = MX / nrm
    R = A @ X - MX * lam
    res = column_norms(R) if layout is None else layout.column_norms(R)
    away = np.maximum(a - lam, lam - b)
    if np.any(away > 0.):
        near = away <= 10. * (_residual_errors(M, R, res, dscale, layout)
                              + EPS * np.abs(lam))
        lam, X, res = lam[near], X[:, near], res[near]
    ok = res < tol
    if not ok.all():
        bad = lam[~ok]
        for rec in records:
            lo, hi = rec.interval
            if np.any((bad >= lo - slack) & (bad <= hi + slack)):
                rec.converged = False
        return lam[ok], X[:, ok], res[ok]
    return lam, X, res


def drop_copies(A: Any, M: Any, lam: np.ndarray, X: np.ndarray, res: np.ndarray, tol: float,
                layout: Any = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge pairs that two slices found, if a large ``tol`` hid that from :func:`_merge`."""
    if len(lam) < 2:
        return lam, X, res

    def dot(Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        return Y.conj().T @ Z if layout is None else layout.dot(Y, Z)

    def eigh(G: np.ndarray) -> Any:
        pair = np.linalg.eigh(0.5 * (G + G.conj().T)) if layout is None or not layout.rank else None
        return pair if layout is None else layout.comm.bcast(pair, root=0)

    w, U = eigh(dot(X, X if M is None else M @ X))
    if w[0] > 0.25:
        return lam, X, res
    keep = w > 0.25
    Y = (X @ U[:, keep]) / np.sqrt(w[keep])
    mu, Z = eigh(dot(Y, A @ Y))
    Y = Y @ Z
    R = A @ Y - (Y if M is None else M @ Y) * mu
    new = column_norms(R) if layout is None else layout.column_norms(R)
    ok = new < tol
    return mu[ok], Y[:, ok], new[ok]


def evsl(A: Any, M: Optional[Any] = None, a: float = 0.0, b: float = 1.0,
         method: str = "PLanN", nslices: int = 1, *, tol: Optional[float] = None,
         bounds: Optional[Tuple[float, float]] = None, dos: Optional[str] = None,
         dos_deg: Optional[int] = None, dos_nvec: Optional[int] = None,
         nev: Optional[int] = None, nev_factor: float = 1.2, mlan: Optional[int] = None,
         max_its: Optional[int] = None, damping: Optional[int] = None,
         thresh_int: Optional[float] = None, thresh_ext: Optional[float] = None,
         max_deg: int = 10000, filter_deg: int = 0, num_poles: int = 1, pole_pow: int = 2,
         diag_scale: bool = True, eigvecs: bool = True,
         seed: int = 0, verbose: int = 0, backend: Optional[str] = None,
         bsolve: Any = "lu", bsqrt: Any = None, bsolve_tol: Optional[float] = None,
         bsolve_deg: int = 500, n: Optional[int] = None,
         v0: Optional[Any] = None, rational: str = "power", pole_rule: str = "midpoint",
         ls_beta: float = 0.01, refinement: str = "none", solve_shift: Any = None,
         shift_tol: Optional[float] = None, hermitian: bool = False) -> EigResult:
    """All eigenpairs of the pencil ``(A, M)`` with eigenvalues in ``[a, b]``.

    ``method`` picks the EVSL solver: ``"PLanN"`` (polynomial filter, Lanczos
    without restart), ``"PLanR"`` (polynomial filter, thick-restart Lanczos),
    ``"PSI"`` (polynomial filter, subspace iteration), ``"RLanN"`` and
    ``"RLanR"`` (rational filter, Lanczos without / with restart).  ``nslices``
    is the number of spectrum slices.  Options left as ``None`` take the
    defaults of the matching EVSL test driver (docs/eigen.md).

    Unlike EVSL, each slice is searched again with the same filter, B-orthogonal to
    the eigenvectors found, until a random start vector shows that no eigenvalue is
    left. This adds pairs the main solver missed (extra copies of repeated
    eigenvalues, early stops). A slice where the search does not get that far
    raises a ``RuntimeWarning`` and has ``converged=False``.

    Matrix-free use (EVSL ``SetAMatvec``/``SetBMatvec``/``SetBSol``/``SetLTSol``):
    ``A`` and ``M`` may also be ``scipy.sparse.linalg.LinearOperator`` objects
    or functions ``x -> A x`` (give ``n`` then).  ``bsolve`` says how ``M^{-1}``
    is applied: ``"lu"`` (sparse LU, default), ``"poly"`` (Chebyshev
    polynomial in ``M`` of relative accuracy ``bsolve_tol`` and degree at most
    ``bsolve_deg``, no factorization, as EVSL's generalized drivers) or a
    function ``x -> M^{-1} x``.  ``bsqrt`` is a function ``x -> W x`` with
    ``W W^T = M^{-1}`` (for example ``L^{-T}`` from ``M = L L^T``) used for the
    start vectors of the Lanczos DOS; by default a polynomial for ``M^{-1/2}``.
    Rational methods need explicit matrices or a callback ``solve_shift(z, B)``
    for ``(A - z M) X = B``. Its relative residual is checked against
    ``shift_tol`` (default 1e-8 for callbacks). Specifying ``shift_tol`` also
    enables residual checks on built-in LU solves.

    ``rational`` picks the rational filter of ``RLanN``/``RLanR``: ``"power"``
    (default, ``(1 + x^(2 num_poles))^(-pole_pow)``) or ``"ls"``, EVSL's
    least-squares filter (``num_poles`` poles by ``pole_rule`` ``"midpoint"`` or
    ``"gauss"``, each repeated ``pole_pow`` times, weight ``ls_beta`` inside).

    ``v0``: start vector of every slice's solver (EVSL ``vinit``; for ``PSI``
    the first column of the start block), in the original unknowns.
    Default: random.

    ``refinement="check"`` reports the Frobenius norm of the final mass-Gram
    error and its cross-slice part. ``"ritz"`` also attempts a Rayleigh-Ritz
    step on all merged pairs, subject to the original interval and tolerance.
    See ``info["refinement"]``. The default ``"none"`` skips both operations.

    The default residual limit is relative to ``max(|a|, |b|) ||M x||``, with a
    factor from 1e-6 to 1e-10 set by the method. A given ``tol`` is absolute.

    Set ``hermitian=True`` for complex Hermitian A and Hermitian positive
    definite M. This uses complex128 arithmetic in original coordinates,
    with ``bsolve_tol=1e-12``. Rational filters apply
    both conjugate poles and check both solves, including direct LU.
    """
    hermitian = hermitian_mode(hermitian)
    refinement = check_refinement(refinement)
    operator_input = is_operator(A) or is_operator(M)
    if not isinstance(bsolve, str) and not callable(bsolve):
        raise ValueError("bsolve must be 'lu', 'poly' or a function x -> M^{-1} x")
    if isinstance(bsolve, str) and bsolve not in ("lu", "poly"):
        raise ValueError("bsolve must be 'lu', 'poly' or a function x -> M^{-1} x")
    use_operators = operator_input or bsolve != "lu" or bsqrt is not None
    if hermitian:
        A, M = hermitian_pencil(A, M, n)
    elif use_operators:
        A = as_operator(A, n, "A")
        M = as_operator(M, A.shape[0], "M")
        if M is not None and M.shape != A.shape:
            raise ValueError(f"M has shape {M.shape}, A has shape {A.shape}")
    else:
        A, M = check_pencil(A, M)
    a, b = check_interval((a, b), "[a, b]")
    method = _method_name(method)
    shift_tol = shift_options(method, solve_shift, shift_tol)
    if hermitian and method.startswith("R") and shift_tol is None:
        shift_tol = 1e-8
    if rational not in ("power", "ls"):
        raise ValueError("rational must be 'power' or 'ls'")
    if pole_rule not in ("midpoint", "gauss"):
        raise ValueError("pole_rule must be 'midpoint' or 'gauss'")
    if solve_shift is None and method.startswith("R") and not (
            sp.issparse(A) and (M is None or sp.issparse(M))):
        raise ValueError(f"{method} (rational filter) needs explicit matrices or solve_shift")
    nslices = check_int(nslices, "nslices", 1)
    if bounds is not None:
        bounds = check_interval(bounds, "bounds")
    if dos is not None and dos not in ("kpm", "lanczos"):
        raise ValueError("dos must be 'kpm' or 'lanczos'")
    if tol is not None:
        tol = check_positive(tol, "tol")
    (nev, nev_factor, mlan, max_its, damping, thresh_int, thresh_ext, max_deg, filter_deg,
     num_poles, pole_pow) = _check_options(nev, nev_factor, mlan, max_its, damping, thresh_int,
                                           thresh_ext, max_deg, filter_deg, num_poles, pole_pow)
    if bsolve_tol is None:
        # Errors of the solves go into the residuals.
        bsolve_tol = 1e-12
    bsolve_tol = check_positive(bsolve_tol, "bsolve_tol")
    bsolve_deg = check_int(bsolve_deg, "bsolve_deg", 1)
    ls_beta = check_positive(ls_beta, "ls_beta")
    seed = check_int(seed, "seed", 0)
    verbose = check_int(verbose, "verbose", 0)
    backend = _backend._resolve(backend)
    opts = dict((_GENERALIZED if M is not None else _STANDARD)[method])
    dos = opts["dos"] if dos is None else dos
    dos_deg = opts["dos_deg"] if dos_deg is None else check_int(dos_deg, "dos_deg", 1)
    dos_nvec = opts["dos_nvec"] if dos_nvec is None else check_int(dos_nvec, "dos_nvec", 1)
    rng = np.random.default_rng(seed)
    times: Dict[str, float] = {}
    if v0 is not None:
        v0 = complex_output(v0, "v0", A.shape[0]) if hermitian else _real_output(v0, "v0").ravel()
        if v0.size != A.shape[0]:
            raise ValueError(f"v0 must be a finite nonzero vector of length {A.shape[0]}")
        v0 = scaled_start(v0)

    # Generalized problem: scale by D = diag(M) as the EVSL GEN drivers do.
    n = A.shape[0]
    dscale = None
    As, Ms = A, M
    user_solves = callable(bsolve) or callable(bsqrt) or shift_tol is not None
    if not hermitian and M is not None and diag_scale and sp.issparse(M) and not user_solves:
        d = M.diagonal()
        if np.all(d > 0):
            dscale = 1.0 / np.sqrt(d)
            D = sp.diags(dscale)
            if sp.issparse(A):
                As = (D @ A @ D).tocsr()
            else:
                Dop = aslinearoperator(D)
                As = Dop @ A @ Dop
            Ms = (D @ M @ D).tocsr()
    pencil: Any
    if hermitian:
        pencil = HermitianPencil(A, M, bsolve=bsolve, bsqrt=bsqrt, tol=bsolve_tol,
                                 cap=bsolve_deg, seed=seed)
        backend = pencil.backend
    elif use_operators:
        pencil = OperatorPencil(As, Ms, bsolve=bsolve, bsqrt=bsqrt, poly_tol=bsolve_tol,
                                poly_deg=bsolve_deg, rng=rng, backend=backend)
        backend = pencil.backend
    else:
        pencil = Pencil(As, Ms, backend)
    if dscale is not None:
        pencil.residual_scale = 1.0 / dscale
    if shift_tol is not None:
        pencil.shift_solver = ShiftSolver(A, M, solve_shift, shift_tol)

    t0 = time.perf_counter()
    if bounds is None:
        lmin, lmax = lanczos_bounds(pencil, lanm=50, maxit=200, tol=1e-8, rng=rng)
    else:
        lmin, lmax = bounds
    lmin, lmax = spectral_range(lmin, lmax, a, b)
    times["bounds"] = time.perf_counter() - t0
    mass = mass_size(M, np.random.default_rng([seed, 5]).standard_normal(n))
    limit = residual_limit(tol, opts["tol"], a, b, lmin, lmax, mass)
    error = limit / mass
    mass, tol = mass if tol is None else 0., limit
    info: Dict[str, Any] = dict(method=method, backend=backend, lmin=lmin, lmax=lmax, tol=tol,
                                generalized=M is not None, times=times, hermitian=hermitian,
                                dtype=pencil.dtype.name, seed=seed, dos_deg=dos_deg,
                                dos_nvec=0, ecount_stderr=0.,
                                bsolve=getattr(pencil, "bsolve_kind", "lu" if M is not None else "none"))
    if hermitian:
        info.update(pencil.stats)
    elif getattr(pencil, "bsolve_kind", "") == "poly":
        info.update(bsolve_deg=pencil.bpoly.deg, bsolve_err=pencil.bpoly.err)
    slack = edge_slack(lmin, lmax)
    if b < lmin - slack or a > lmax + slack:
        if shift_tol is not None:
            info["shift_solver"] = pencil.shift_solver.report()
        info.update(ecount=0.0, slices=np.array([a, b]), slice_results=[], dos=dos,
                    matvecs=pencil.matvecs, solves=pencil.solves)
        empty = np.zeros((n, 0), dtype=A.dtype)
        info["refinement"] = refine_pairs(refinement, A, M, np.zeros(0), empty, np.zeros(0),
                                           info["slices"], tol, 0.)[3]
        return EigResult(np.zeros(0), empty if eigvecs else None, np.zeros(0), info)
    aa, bb = max(a, lmin), min(b, lmax)

    t0 = time.perf_counter()
    counts = ProbeCounts(n, lmin, lmax, aa, bb, dos, dos_deg, opts["kpm_damping"], dos_nvec)
    if dos == "kpm":
        D_ = kpm_dos(pencil, lmin, lmax, deg=dos_deg, nvec=dos_nvec,
                     damping=opts["kpm_damping"], rng=rng, _counts=counts)
    else:
        D_ = lanczos_dos(pencil, lmin, lmax, msteps=dos_deg, nvec=dos_nvec, rng=rng,
                         _counts=counts)
    ecount = D_.count(aa, bb)
    npts = 100 * nslices if dos == "lanczos" else int(10 * max(ecount, 1.0))
    slices = cut_slices(D_, a, b, lmin, lmax, nslices, npts)
    times["dos"] = time.perf_counter() - t0
    info.update(ecount=ecount, ecount_stderr=counts.stderr(), dos_nvec=dos_nvec,
                slices=slices, dos=dos)
    if verbose:
        print(f"evsl: bounds [{lmin:.6g}, {lmax:.6g}], estimated count {ecount:.1f}, "
              f"slices {np.array2string(slices, precision=6)}")

    lams, vecs = [], []
    srecs: List[SliceResult] = []
    algorithm = _SliceSolver(method, nev, nev_factor, mlan, max_its, damping, thresh_int,
                             thresh_ext, max_deg, filter_deg, num_poles, pole_pow, rational,
                             pole_rule, ls_beta, mass, error)
    if v0 is not None and dscale is not None:
        v0 = scaled_start(v0 / dscale)   # the scaled pencil works with D^{-1} x
    t0 = time.perf_counter()
    for i in range(nslices):
        rec, X = algorithm.run(pencil, i, slices, lmin, lmax, D_, ecount, rng, tol, v0)
        lams.append(rec.eigenvalues)
        vecs.append(X)
        srecs.append(rec)
        if verbose:
            sa, sb = rec.interval
            print(f"evsl: slice {i + 1}/{nslices} [{sa:.6g}, {sb:.6g}] filter degree "
                  f"{rec.filter_degree}, {len(rec.eigenvalues)} eigenvalues, "
                  f"{rec.matvecs} steps")
    times["slices"] = time.perf_counter() - t0
    info["tol"] = tol = max(slice_limit(tol, mass, rec.filter_degree, rec.interval, lmin, lmax)
                            for rec in srecs)
    lam, X = _merge(pencil.A, pencil.bmul, lams, vecs, n, max(abs(lmin), abs(lmax)))
    # Accept eigenvalues on the interval ends up to rounding: a pair whose
    # exact eigenvalue equals a or b must not be lost to a last-bit error.
    inside = (lam >= a - slack) & (lam <= b + slack)
    lam, X, res = _original_pairs(A, M, lam[inside], X[:, inside], dscale, tol, srecs, slack,
                                  a, b)
    if nslices > 1:
        lam, X, res = drop_copies(A, M, lam, X, res, tol)
    lam, X, res, info["refinement"] = refine_pairs(refinement, A, M, lam, X, res, slices,
                                                    tol, slack)
    for rec in srecs:
        if not rec.converged:
            sa, sb = rec.interval
            warnings.warn(f"EVSL {method}: slice [{sa!r}, {sb!r}] stopped before convergence, "
                          "eigenvalues can be missing", RuntimeWarning, stacklevel=2)
    info.update(slice_results=srecs, matvecs=pencil.matvecs, solves=pencil.solves)
    if hermitian:
        info.update(pencil.stats)
    if shift_tol is not None:
        info["shift_solver"] = pencil.shift_solver.report()
    return EigResult(lam, X if eigvecs else None, res, info)
