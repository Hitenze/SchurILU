"""General square eigenproblems with optional left vectors and shifted solves."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from schurilu.krylov._vectors import layout_of
from ._block_space import BlockMap, BlockSpace
from ._extreme import ExtremeResult, numpy_rows
from ._krylov_schur import assign, search
from ._params import EXTREME_FLOOR, check_int, check_positive, residual_limits

_EPS = np.finfo(float).eps


@dataclass
class GeneralEigResult(ExtremeResult):
    """Right eigenpairs and orthonormal invariant basis of a general matrix.

    Right eigenvectors have unit norm and need not be mutually orthogonal.
    `A @ schur_vectors ≈ schur_vectors @ info["schur_form"]`. With
    `left=True`, column j of `left_eigenvectors` approximates an
    eigenvector of the adjoint for `conj(eigenvalues[j])`.
    """

    schur_vectors: Optional[np.ndarray] = None
    left_eigenvectors: Optional[np.ndarray] = None
    left_residuals: Optional[np.ndarray] = None
    condition_numbers: Optional[np.ndarray] = None

    _KEYS = ExtremeResult._KEYS + ("schur_vectors", "left_eigenvectors",
                                   "left_residuals", "condition_numbers")


def _options(n, k, which, sigma, left, shift, adjoint, shift_tol, tol, m, maxiter, seed, dense):
    k = check_int(k, "k", 1)
    if k > n:
        raise ValueError("k cannot exceed n")
    for value, name in ((left, "left"), (dense, "allow_dense")):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean")
    if n > 1 and k == n and not dense:
        raise ValueError("k == n requires allow_dense=True")
    grow = m is None
    if grow:
        m = min(n, max(24, 3*k + 4))
    m = check_int(m, "m", 1)
    if not min(n, k+2) <= m <= n:
        raise ValueError("require min(n, k+2) <= m <= n")
    if not isinstance(which, str) or which.upper() not in ("LM", "SM", "LR", "SR", "LI", "SI"):
        raise ValueError("which must be LM, SM, LR, SR, LI or SI")
    which = which.upper()
    if sigma is None:
        if shift is not None or adjoint is not None:
            raise ValueError("a shifted solver requires sigma")
    else:
        z = np.asarray(sigma)
        if z.ndim or z.dtype.kind not in "iufc" or not np.isfinite(z):
            raise ValueError("sigma must be a finite real or complex number")
        sigma = complex(z) if z.imag else float(z.real)
        if not np.isfinite(sigma) or (z.imag != 0. and not np.imag(sigma)):
            raise ValueError("sigma must be representable in float64 or complex128")
        if which != "LM":
            raise ValueError("a shift requires which='LM' to select the nearest values")
        for fun, name in ((shift, "solve_shift"), (adjoint, "solve_adjoint_shift")):
            if fun is not None and not callable(fun):
                raise TypeError(f"{name} must be callable")
        if adjoint is not None and (shift is None or not left):
            raise ValueError("solve_adjoint_shift needs solve_shift and left=True")
        if left and shift is not None and adjoint is None:
            raise ValueError("left=True with solve_shift requires solve_adjoint_shift")
    return (k, which, sigma, bool(left), check_positive(shift_tol, "shift_tol"),
            None if tol is None else check_positive(tol, "tol"), m, check_int(maxiter, "maxiter", 1),
            check_int(seed, "seed", 0), bool(dense), shift is not None, grow)


def _factor(A, sigma, dtype):
    """Factor once. Apply the same factors to both the system and its adjoint."""
    if A is None:
        raise ValueError("matrix-free and row-distributed shifts require solve_shift")
    n = A.shape[0]
    try:
        if sp.issparse(A):
            lu = splu((A.astype(dtype) - sigma*sp.eye(n)).tocsc())
            return (lambda z, b: lu.solve(b)), (lambda z, b: lu.solve(b, trans="H"))
        B = np.array(A, dtype=dtype, copy=True)
        B[np.diag_indices(n)] -= sigma
        with warnings.catch_warnings():
            warnings.simplefilter("error", la.LinAlgWarning)
            factors = la.lu_factor(B)
        return (lambda z, b: la.lu_solve(factors, b)), (
            lambda z, b: la.lu_solve(factors, b, trans=2))
    except (RuntimeError, la.LinAlgWarning, la.LinAlgError) as exc:
        raise ValueError(f"cannot factor A - sigma I at sigma={sigma}") from exc


def _norm_bound(A):
    """Bound the 2-norm by the row and column sums."""
    A = abs(A)
    with np.errstate(over="ignore"):
        rows, cols = (float(np.max(np.asarray(A.sum(axis=i)), initial=0.)) for i in (1, 0))
    bound = float(np.sqrt(rows) * np.sqrt(cols))
    return bound if np.isfinite(bound) else 0.


class _Inverse:
    def __init__(self, op, sigma, callback, tol, dtype, size=0., advice=""):
        self.op, self.sigma, self.size, self.advice = op, sigma, size, advice
        self.callback, self.tol, self.dtype = callback, tol, dtype
        self.solves = 0
        self.max_relative_residual = 0.

    def _apply(self, b):
        y = np.asarray(self.callback(self.sigma, b.copy()))
        if y.shape != b.shape or y.dtype.kind not in "iufc":
            raise ValueError(f"shifted solve must return a numeric vector of shape {b.shape}")
        if self.dtype.kind != "c" and np.iscomplexobj(y):
            if np.any(y.imag):
                raise ValueError("shifted solve returned complex values in a real problem")
            y = y.real
        y = np.array(y, copy=True, dtype=self.dtype)
        if not np.isfinite(y).all():
            raise ValueError("shifted solve returned non-finite values")
        return y[:, None]

    def __call__(self, B):
        space = self.op.space
        Y = space.checked("shifted solve", self._apply, B[:, 0])
        R = self.op(Y) - self.sigma * Y - B
        norm = space.norms(B)[0]
        rel = float(space.norms(R)[0] / norm)
        # Next to an eigenvalue the solution is large, and even a stable
        # factorization leaves a residual in proportion to it.
        if not rel <= self.tol + 128 * _EPS * self.size * float(space.norms(Y)[0] / norm):
            raise ValueError(f"shifted solve failed residual check ({rel:.3g} > {self.tol:.3g})"
                             + self.advice)
        self.solves += 1
        self.max_relative_residual = max(self.max_relative_residual, rel)
        return Y

    def explain(self, R):
        """Name solves that missed the tolerance as the cause of an unfinished search."""
        unfinished = R.reason in ("iteration_limit", "selection_unverified", "start_unverified")
        # A search in the whole space does not depend on the solves.
        missed = R.m < self.op.space.n and self.max_relative_residual > self.tol
        return "shift_residual" if unfinished and missed else R.reason


def _adjoint(A, op):
    if op.explicit is not None:
        return op.explicit.conj().T
    H = getattr(A, "H", None)
    if H is not None:
        return H
    if not callable(getattr(A, "rmatvec", None)):
        raise TypeError("left=True requires an adjoint action H or rmatvec")
    return SimpleNamespace(shape=A.shape, dtype=A.dtype, layout=op.space.rows,
                           matvec=A.rmatvec, matmat=getattr(A, "rmatmat", None))


def _check_adjoint(space, op, adj, seed, tol):
    """Compare both products on random vectors, since left residuals use the adjoint alone."""
    x, y = (space.unit_columns(space.random(1, seed+i, op.dtype)) for i in (2, 3))
    Ax = op(x)
    try:
        By = adj(y)
    except (TypeError, NotImplementedError) as exc:
        raise TypeError("left=True requires an adjoint action H or rmatvec") from exc
    # The difference of the two forms understates the error by about sqrt(n).
    root = np.sqrt(space.n)
    allowed = (1e-12 + _EPS*root) * max(space.norms(Ax)[0], space.norms(By)[0])
    if tol is not None:
        allowed = max(allowed, tol / root)
    difference = abs(space.dot(y, Ax) - space.dot(By, x)).item()
    if not difference <= allowed:
        raise ValueError(f"the adjoint action does not match A (difference {difference:.3g})")


def _eigs(A, k, which, sigma, left, solve_shift, solve_adjoint_shift, shift_tol, tol, m,
          maxiter, v0, seed, allow_dense, rows=None):
    space = BlockSpace(A, rows)
    opts = space.checked("eigs options", _options, space.n, k, which, sigma, left, solve_shift,
                         solve_adjoint_shift, shift_tol, tol, m, maxiter, seed, allow_dense)
    space.same(opts, "eigs options")
    k, which, sigma, left, shift_tol, tol, m, maxiter, seed, _, callback, grow = opts
    op = BlockMap(space, A, "A", hermitian=False)
    start = space.initial(v0, "v0")
    if v0 is not None and start.shape[1] != 1:
        raise ValueError("v0 must be one vector")
    dtype = np.result_type(op.dtype, start.dtype, complex if np.iscomplexobj(sigma) else float)
    if which == "SI" and dtype.kind != "c" and m < space.n:
        raise ValueError("which='SI' on a real problem selects interior eigenvalues, which a "
                         "Krylov search cannot verify. Use sigma, or convert A to complex to "
                         "select the most negative imaginary parts")
    adj = None
    if left:
        AH = space.checked("adjoint operator", _adjoint, A, op)
        adj = BlockMap(space, AH, "adjoint", hermitian=False)
        if adj.dtype != op.dtype:
            raise TypeError("adjoint dtype must match A")
        if op.explicit is None:
            _check_adjoint(space, op, adj, seed, tol)
    inverse = adj_inverse = None
    scale = spread = 0.
    if sigma is not None:
        # The products of a shifted search only see values next to sigma.
        x = space.unit_columns(space.random(1, seed+1, dtype))
        Ax = op(x)
        scale = float(space.norms(Ax)[0])
        spread = float(space.norms(Ax - x*space.dot(x, Ax))[0])
        size, advice = scale + abs(sigma), ""
        if not callback:
            solve_shift, solve_adjoint_shift = _factor(op.explicit, sigma, dtype)
            size = _norm_bound(op.explicit) + abs(sigma)
            advice = (". The LU factors of A - sigma I are inaccurate. Use another sigma, a "
                      + ("dense" if sp.issparse(op.explicit) else "sparse")
                      + " matrix or solve_shift")
        inverse = _Inverse(op, sigma, solve_shift, shift_tol, dtype, size, advice)
        if left:
            adj_inverse = _Inverse(adj, np.conj(sigma), solve_adjoint_shift, shift_tol, dtype,
                                   size, advice)

    R = search(space, op, inverse, k, which, m, maxiter, seed, start, dtype, tol, scale=scale,
               spread=spread, grow=grow)
    w, X, res = R.w, R.vectors, R.residuals
    if tol is None:
        distance = np.inf if sigma is None else np.abs(w - sigma)
        limit = residual_limits(w, R.size, floor=EXTREME_FLOOR if sigma is None else 1e-12,
                                spread=np.minimum(R.spread, distance))
    else:
        limit = np.full(len(w), tol)
    valid = res <= limit
    reason = R.reason if inverse is None else inverse.explain(R)
    rank = R.rank
    LV = Lres = cond = None
    restarts = R.restarts
    info = dict(method="krylov_schur", which=which, sigma=sigma, tol=float(np.max(limit)), seed=seed,
                k=k, m=R.m, block_width=R.block_width, start_recheck=R.start_recheck,
                real_schur=dtype.kind != "c", breakdowns=R.breakdowns,
                schur_form=R.schur_form, schur_residuals=R.schur_residuals,
                schur_orthogonality_error=R.orthogonality,
                eigenvector_rank=rank, eigenvector_condition=R.condition,
                arnoldi_budget_per_side=m*maxiter, right_steps=R.steps,
                right_matvecs=op.products, right_restarts=R.restarts)
    if adj is not None:
        # For complex spectra, conjugation swaps signed imaginary targets.
        which_h = {"LI": "SI", "SI": "LI"}.get(which, which) if dtype.kind == "c" else which
        L = search(space, adj, adj_inverse, len(w), which_h, m, maxiter, seed+1,
                   start[:, :0], dtype, tol, w.conj() if R.reason == "converged" else None,
                   scale=R.size, spread=R.spread, grow=grow)
        order = space.root("left eigenvector matching", assign, L.w, w.conj())
        LV = L.vectors[:, order]
        Lres = space.norms(adj(LV) - LV*w.conj())
        overlap = np.abs(space.dot(LV, X).diagonal())
        cond = np.divide(1., overlap, out=np.full_like(overlap, np.inf), where=overlap > 0.)
        valid &= Lres <= limit
        if reason == "converged":
            if L.reason != "converged":
                reason = "left_" + (L.reason if adj_inverse is None
                                    else adj_inverse.explain(L))
            elif not np.all(valid):
                reason = "left_residual"
        restarts += L.restarts
        rank = min(rank, L.rank)
        info.update(left_matvecs=adj.products, left_restarts=L.restarts, left_steps=L.steps,
                    left_eigenvector_rank=L.rank, left_eigenvector_condition=L.condition,
                    left_breakdowns=L.breakdowns, left_m=L.m, left_eigenvalues=L.w[order])
    if inverse is not None:
        solves = [inv for inv in (inverse, adj_inverse) if inv is not None]
        info.update(shift_tol=shift_tol, factorizations=0 if callback else 1,
                    shift_solves=sum(inv.solves for inv in solves),
                    shift_max_relative_residual=max(inv.max_relative_residual for inv in solves))
    info.update(converged=reason == "converged", reason=reason,
                nconv=min(rank, int(valid.sum())), verified_residuals=int(valid.sum()),
                matvecs=op.products + (0 if adj is None else adj.products), restarts=restarts)
    return w, X, res, info, R.schur_vectors, LV, Lres, cond


@np.errstate(under="ignore")
def eigs(A: Any, k: int, *, which: str = "LM", sigma: Any = None,
         left: bool = False, solve_shift: Any = None, solve_adjoint_shift: Any = None,
         shift_tol: float = 1e-8, tol: Optional[float] = None, m: Optional[int] = None,
         maxiter: int = 300, v0: Any = None, seed: int = 0,
         allow_dense: bool = False) -> GeneralEigResult:
    """Find selected eigenpairs of a square matrix or general linear operator.

    `LM/SM` order by magnitude, `LR/SR` by real part and `LI/SI` by
    imaginary part (absolute imaginary part with real Schur blocks).
    `SI` is not available for real problems with m < n.
    A real Schur pair crossing k returns k+1 vectors. A second search
    in the complement of the first selection checks it. Set `sigma` with
    `which="LM"` to target the nearest values. An explicit matrix can
    use LU, otherwise provide `solve_shift(z, b)`. For `left=True` also
    provide an adjoint action and, when using callbacks, a solver for
    `(Aᴴ - zI) x = b`. The residual test uses the original equations.
    Its default limit is `1e-8 |λ|`, or `1e-14 ‖A‖` (`1e-12 ‖A‖`
    with `sigma`) close to zero, with ‖A‖
    estimated from the products of the search. The width of the spectrum
    or `|λ - sigma|` replaces `|λ|` where it is smaller, down to `1e-12 |λ|`.
    A given `tol` is absolute. `info["tol"]` holds the largest limit in use.
    `m` sets the size of the Arnoldi subspace and `maxiter` bounds the cycles
    per side. By default the subspace starts with `max(24, 3k + 4)` vectors
    and doubles in a long search, up to `max(4m, 2**23/n)`.
    With a distributed A, call it on all processes with the same options. v0,
    the shifted solves and all vectors of the result hold the local rows.
    """
    rows = None
    if layout_of(A) is not None:
        A, rows = numpy_rows(A)
    return GeneralEigResult(*_eigs(A, k, which, sigma, left, solve_shift, solve_adjoint_shift,
                                   shift_tol, tol, m, maxiter, v0, seed, allow_dense,
                                   rows=rows))
