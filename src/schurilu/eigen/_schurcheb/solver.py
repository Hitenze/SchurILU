# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb: Chebyshev interpolation of Schur complement eigenvectors.

Follows T. Xu, A. P. Austin, V. Kalantzis, Y. Saad, "A Parallel Algorithm for
Computing Partial Spectral Factorizations of Matrix Pencils via Chebyshev
Approximation", SIAM J. Sci. Comput. (2024), doi:10.1137/22M1501155.
Interface and defaults: docs/eigen.md.

Outline of :meth:`SchurCheb.solve`:

1. split the unknowns into interior (block diagonal ``B``) and interface ones;
2. at each Chebyshev node ``sigma`` in ``[a, b]`` compute the ``neig``
   smallest eigenvectors ``Z`` of the Schur complement ``S(sigma)`` and extend
   them to the interior, ``V = -(B - sigma MB)^{-1}(F - sigma MF) Z``;
3. orthonormalize all ``[V; Z]`` and do Rayleigh-Ritz with ``(A, M)``;
4. keep the ``neig`` smallest Ritz pairs; report those in ``[a, b]``.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu import backend as _backend
from schurilu.eigen._evsl._ops import column_norms
from schurilu.eigen._params import check_int, check_interval, check_pencil, check_positive
from schurilu.eigen._result import DDQualityWarning, EigResult
from schurilu.eigen._schurcheb._dd import decompose
from schurilu.eigen._schurcheb._interior import (
    clear_of_poles, coupled_rows, interior_modes, negative_eigenvalues)
from schurilu.eigen._schurcheb._schur import SplitLike, SplitPencil
from schurilu.eigen.linalg import orthonormalize, trlan

_PARTITIONS = ("auto", "kway", "spectral")
_KRYLOV = ("trlan", "arpack")
_ORTH = ("mgs", "cholqr")
# A pole of S(sigma) just above b slows the interpolation as well.
MODE_MARGIN = 0.5


def chebyshev_nodes(a: float, b: float, nnode: int) -> np.ndarray:
    """Chebyshev-Lobatto points of ``[a, b]`` (both end points included).

    ``sigma_i = (a+b)/2 + (b-a)/2 cos(i pi / (nnode-1))``, ``i = 0..nnode-1``;
    a single node is the midpoint.
    """
    if nnode == 1:
        return np.array([0.5 * (a + b)])
    i = np.arange(nnode)
    return 0.5 * (a + b) + 0.5 * (b - a) * np.cos(i * np.pi / (nnode - 1))


def _min_eig_block(Bj: sp.spmatrix, Mj: sp.spmatrix) -> float:
    """Smallest eigenvalue of the SPD-``Mj`` pencil ``(Bj, Mj)``."""
    from scipy.sparse.linalg import eigsh

    if Bj.shape[0] <= 400:
        w = sla.eigh(Bj.toarray(), Mj.toarray(), eigvals_only=True, subset_by_index=[0, 0])
        return float(w[0])
    # Shift-invert at 0 finds the eigenvalue lam0 closest to 0.  When lam0 > 0
    # and Bj is positive definite (no eigenvalue <= 0), no eigenvalue lies
    # below lam0, so it is the smallest.  Otherwise (indefinite Bj) look for
    # the smallest algebraic eigenvalue directly.
    # Zero is only an acceleration shift. A singular Bj is a valid input
    # here, even if none of the actual Chebyshev nodes are singular.
    try:
        lam0 = float(np.min(eigsh(Bj.tocsc(), k=1, M=Mj.tocsc(), sigma=0.0, which="LM",
                                  return_eigenvectors=False)))
    except RuntimeError:
        lam0 = np.inf
    if np.isfinite(lam0) and lam0 > 0 and negative_eigenvalues(Bj) == 0:
        return lam0
    v0 = np.random.default_rng(0).standard_normal(Bj.shape[0])
    w = eigsh(Bj.tocsc(), k=1, M=Mj.tocsc(), which="SA", v0=v0, ncv=min(Bj.shape[0], 40),
              maxiter=10 * Bj.shape[0], tol=1e-8, return_eigenvectors=False)
    return min(float(np.min(w)), lam0)


def _min_eig_interior(split: SplitLike) -> float:
    """Smallest eigenvalue of the interior pencil ``(B, MB)`` over all subdomains."""
    dd = split.dd
    lam = np.inf
    for j in range(dd.ndom):
        s = slice(int(dd.dom_ptr[j]), int(dd.dom_ptr[j + 1]))
        lam = min(lam, _min_eig_block(split.B[s, s], split.MB[s, s]))
    return lam


def row_sum_norm(X: sp.spmatrix) -> float:
    """Infinity norm, equal to the 1-norm for a symmetric matrix."""
    return float(np.max(np.asarray(abs(X).sum(axis=1)), initial=0.))


def absolute_forms(X: sp.spmatrix, V: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``|v|^T |X| |v|`` for each column, with ``rows`` of V matching those of X."""
    return np.sum(np.abs(rows) * (abs(X) @ np.abs(V)), axis=0)


def edge_slack(a: float, b: float, forms: np.ndarray) -> np.ndarray:
    """Rounding error allowed to an eigenvalue on an end of ``[a, b]``.

    ``v^T A v`` carries an error of the order ``eps |v|^T |A| |v|`` (``forms``),
    which exceeds ``eps |b|`` at the low end of a spectrum. Unlike
    ``eps ||A|| ||v||^2`` this does not grow with badly scaled unknowns.
    """
    return 100 * np.finfo(float).eps * (max(abs(a), abs(b)) + forms)


def residual_scale(a: float, b: float, size: float, length: np.ndarray,
                   mass: np.ndarray) -> np.ndarray:
    """``max(|a|, |b|) ||M v||``, at most ``||A|| ||v||`` for a very wide interval."""
    return np.minimum(max(abs(a), abs(b)) * mass, size * length)


def warn_residuals(errors: np.ndarray, tol: float, stacklevel: int) -> None:
    bad = int(np.count_nonzero(~(errors <= tol)))
    if bad:
        warnings.warn(f"{bad} of {len(errors)} eigenpairs have a relative residual above "
                      f"residual_tol={tol:g} (largest {np.max(errors):.1e}), eigenvalues may be "
                      "missing. Try more nodes, node_vectors or subdomains",
                      RuntimeWarning, stacklevel=stacklevel + 1)


def warn_truncated(neig: int, stacklevel: int) -> None:
    warnings.warn(f"[a, b] reaches past the neig={neig} smallest eigenvalues, the result does "
                  "not hold all of the interval. Raise neig", RuntimeWarning,
                  stacklevel=stacklevel + 1)


def projection_bytes(rank: int, limit: Optional[int]) -> int:
    """Storage for the two projected float64 matrices, before workspace."""
    if rank < 1:
        raise RuntimeError("SchurCheb found an empty search space")
    size = 2 * int(rank) ** 2 * np.dtype(np.float64).itemsize
    if limit is not None and size > check_int(limit, "max_projected_bytes"):
        raise MemoryError(f"SchurCheb projection of rank {rank} needs {size} bytes, "
                          f"exceeding max_projected_bytes={limit}")
    return size


class SchurCheb:
    """Reusable SchurCheb solver: reorder once, solve for several intervals.

    Parameters
    ----------
    A, M : sparse symmetric matrices, ``M`` SPD or ``None`` for ``M = I``.
    ndom : number of subdomains of the domain decomposition. Small or dense
        matrices use fewer when these would leave no interior unknowns.
    partition : ``"auto"``, ``"kway"``, ``"spectral"`` or ``(perm, dom_ptr)``.
    seed : seed of the partitioner and of the Krylov start vectors.
    """

    def __init__(self, A: Any, M: Optional[Any] = None, *, ndom: int = 8,
                 partition: Union[str, Tuple[Any, Any]] = "auto", seed: int = 0,
                 backend: Optional[str] = None) -> None:
        self.A, self.M = check_pencil(A, M)
        self.ndom = check_int(ndom, "ndom", 1)
        if isinstance(partition, str) and partition not in _PARTITIONS:
            raise ValueError(f"partition must be one of {_PARTITIONS} or (perm, dom_ptr)")
        self.partition = partition
        self.seed = check_int(seed, "seed", 0)
        self.backend = _backend._resolve(backend)
        self._splits: Dict[int, SplitPencil] = {}
        if not isinstance(partition, str):
            self._setup(self.ndom)  # validate a user partition now

    # -- set up ---------------------------------------------------------------
    def _setup(self, ndom: int, strict: bool = False) -> SplitPencil:
        if not isinstance(self.partition, str):
            ndom = self.ndom  # A fixed user partition cannot be refined.
        if ndom not in self._splits:
            dd = decompose(self.A, self.M, ndom, self.partition, self.seed, strict)
            self._splits[ndom] = SplitPencil(self.A, self.M, dd)
        return self._splits[ndom]

    @property
    def split(self) -> SplitPencil:
        return self._setup(self.ndom)

    # -- solve ----------------------------------------------------------------
    def solve(self, a: float = 0.0, b: float = 2.0, neig: int = 20, *, nnode: int = 8,
              m: Optional[int] = None, check_dd: bool = False, krylov: str = "trlan",
              maxiter: int = 100, tol: float = 1e-8, orth: str = "mgs", orth_block: int = 32,
              node_vectors: Optional[int] = None,
              eigvecs: bool = True, residuals: bool = True, verbose: int = 0,
              interior_solver: str = "lu", interior_tol: Optional[float] = 1e-12,
              interior_maxiter: int = 500, interior_restart: int = 50,
              ilu_droptol: float = 1e-2, ilu_fill: int = 100,
              max_projected_bytes: Optional[int] = None,
              residual_tol: float = 1e-5) -> EigResult:
        """Return the eigenpairs in ``[a, b]`` among the ``neig`` smallest Ritz pairs.

        ``interior_solver``: ``"lu"`` (exact sparse LU, default, as the C++ code)
        or ``"ilu"`` (GMRES preconditioned by ILUTP with drop tolerance
        ``ilu_droptol`` and fill ``ilu_fill``, to relative residual
        ``interior_tol``; ``interior_tol=None`` applies the ILU once without
        iterating). Each right-hand side gets at most ``interior_maxiter``
        FGMRES steps, restarting every ``interior_restart`` steps.
        These limits are separate from the node eigensolver's ``maxiter``.
        ``tol`` applies to the node eigensolver. TRLan takes it relative to
        ``max(|a|, |b|) ‖M‖₁``, at most ``‖A‖₁``, and ARPACK to its Ritz values.
        ``max_projected_bytes`` limits the two projected matrices together.
        Basis storage and dense eigensolver workspace are additional.
        ``residual_tol`` bounds ``‖A v - λ M v‖ / (max(|a|, |b|) ‖M v‖)`` for a
        returned pair to count as converged. It does not change the computation. Larger errors give a warning, as does an interval that
        holds more than ``neig`` eigenvalues.
        """
        from schurilu.eigen._schurcheb._inexact import interior_options

        interior = interior_options(interior_solver, interior_tol, interior_maxiter,
                                    interior_restart, ilu_droptol, ilu_fill)
        istats = dict(solves=0, iterations=0, failures=0, ilu_nnz=0,
                      maxiter=interior["maxiter"], restart=interior["restart"])
        a, b = check_interval((a, b), "[a, b]")
        neig = check_int(neig, "neig", 1)
        nnode = check_int(nnode, "nnode", 1)
        if m is not None:
            m = check_int(m, "m", 1)
        if krylov not in _KRYLOV:
            raise ValueError(f"krylov must be one of {_KRYLOV}")
        if orth not in _ORTH:
            raise ValueError(f"orth must be one of {_ORTH}")
        maxiter = check_int(maxiter, "maxiter", 1)
        tol = check_positive(tol, "tol")
        orth_block = check_int(orth_block, "orth_block", 1)
        residual_tol = check_positive(residual_tol, "residual_tol")

        times: Dict[str, float] = {}
        t0 = time.perf_counter()
        split = self.split
        if check_dd:
            split = self._check_dd(split, b)
        times["setup"] = time.perf_counter() - t0
        dd = split.dd
        n, ni = self.A.shape[0], dd.n_interior
        nc = n - ni
        neig = min(neig, n)

        if node_vectors is None:
            nvec = 2 * neig
        else:
            nvec = check_int(node_vectors, "node_vectors", 1)
        nvec = max(nvec, neig)

        rng = np.random.default_rng(self.seed)
        blocks: List[np.ndarray] = []
        t0 = time.perf_counter()
        poles, modes = self._interior_modes(split, a, b, nvec, interior_solver)
        if len(poles):
            blocks.append(np.vstack([modes.toarray(), np.zeros((nc, len(poles)))]))
        times["interior_modes"] = time.perf_counter() - t0
        # S(sigma) has the units of A.
        size_a = row_sum_norm(self.A)
        size_m = 1. if self.M is None else row_sum_norm(self.M)
        node_tol = tol * min(max(abs(a), abs(b)) * size_m, size_a) if krylov == "trlan" else tol
        shifts = clear_of_poles(chebyshev_nodes(a, b, nnode), poles, b - a)
        matvecs = 0
        unconverged: List[float] = []
        t0 = time.perf_counter()
        for sigma in shifts:
            X, nmv, ok = self._solve_node(split, sigma, neig, m, krylov, maxiter, node_tol, rng,
                                          nvec, interior, istats)
            blocks.append(X)
            matvecs += nmv
            if not ok:
                unconverged.append(float(sigma))
            if verbose:
                print(f"schurcheb: node sigma={sigma:.6g} done ({nmv} Schur matvecs"
                      f"{'' if ok else ', NOT converged'})")
        times["nodes"] = time.perf_counter() - t0
        if interior_solver != "lu" and istats["failures"]:
            warnings.warn(f"{istats['failures']} interior GMRES solves did not "
                          "reach interior_tol. Check interior_maxiter, ilu_droptol and interior_tol",
                          RuntimeWarning, stacklevel=3)
        if unconverged:
            warnings.warn(f"the Schur complement eigensolver did not converge at shifts "
                          f"{unconverged}; results may be less accurate", RuntimeWarning,
                          stacklevel=3)

        t0 = time.perf_counter()
        Q = orthonormalize(np.hstack(blocks), method=orth, block=orth_block)
        required = projection_bytes(Q.shape[1], max_projected_bytes)
        times["orth"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Put the small basis in original order once. Repermuting all
        # sparse entries at every solve costs two extra matrix copies.
        original = np.empty_like(Q)
        original[dd.perm] = Q
        Q = original
        AQ = self.A @ Q
        MQ = Q if self.M is None else self.M @ Q
        G = Q.T @ AQ
        H = Q.T @ MQ
        G = 0.5 * (G + G.T)
        H = 0.5 * (H + H.T)
        r = Q.shape[1]
        kk = min(neig, r)
        if kk < neig:
            warnings.warn(f"the search space has rank {r} < neig = {neig}", RuntimeWarning,
                          stacklevel=3)
        times["project"] = time.perf_counter() - t0
        # One Ritz pair more than returned shows whether neig cuts the interval short.
        w, Y = sla.eigh(G, H, subset_by_index=[0, min(kk, r - 1)])
        beyond, w, Y = w[kk:], w[:kk], Y[:, :kk]
        times["rayleigh_ritz"] = time.perf_counter() - t0
        times["projected_solve"] = times["rayleigh_ritz"] - times["project"]

        # residuals of all Ritz pairs (info["ritz_residuals"], always computed)
        res_all = column_norms(AQ @ Y - (MQ @ Y) * w)
        QY = Q @ Y
        length = column_norms(QY)
        slack = edge_slack(a, b, absolute_forms(self.A, QY, QY))
        inside = (w >= a - slack) & (w <= b + slack)
        errors = res_all / residual_scale(a, b, size_a, length, column_norms(MQ @ Y))
        nconv = int(np.count_nonzero(errors[inside] <= residual_tol))
        warn_residuals(errors[inside], residual_tol, 3)
        truncated = bool(np.any(beyond <= b + slack[-1]))
        if truncated:
            warn_truncated(neig, 3)
        V = Vall = None
        if eigvecs:
            Vall = QY
            V = Vall[:, inside]
        info: Dict[str, Any] = {
            "ritz_values": w,
            "backend": self.backend,
            "ritz_residuals": res_all,
            "ritz_vectors": Vall,
            "interior_solver": interior_solver,
            "ndom": dd.ndom,
            "nnode": nnode,
            "shifts": shifts,
            "perm": dd.perm,
            "dom_ptr": dd.dom_ptr,
            "n_interior": ni,
            "n_interface": nc,
            "basis_rank": r,
            "projected_bytes": required,
            "shift_structure": split.structure.report(),
            "matvecs": matvecs,
            "unconverged_shifts": unconverged,
            "interior": (istats if interior_solver != "lu" else None),
            "relative_residuals": errors[inside],
            "residual_tol": residual_tol,
            "nconv": nconv,
            "truncated": truncated,
            "converged": (nconv == np.count_nonzero(inside) and not unconverged and kk == neig
                          and not truncated and not istats["failures"]),
            "times": times,
        }
        return EigResult(w[inside].copy(), V,
                         res_all[inside].copy() if residuals else None, info)

    @staticmethod
    def _interior_modes(split: SplitLike, a: float, b: float, limit: int, solver: str):
        """Interior eigenvectors up to and slightly above ``b``."""
        width = b - a
        return interior_modes(split.B, split.MB, coupled_rows(split.F, split.MF),
                              b + MODE_MARGIN * width, width, limit, solver == "lu")

    def _solve_node(self, split: SplitPencil, sigma: float, neig: int, m: Optional[int],
                    krylov: str, maxiter: int, tol: float, rng: np.random.Generator,
                    nvec: Optional[int] = None, interior: Optional[Dict[str, Any]] = None,
                    istats: Optional[Dict[str, int]] = None
                    ) -> Tuple[np.ndarray, int, bool]:
        """Eigenvectors of ``S(sigma)`` extended to the whole domain (permuted order).

        ``interior`` chooses the interior solver (see ``make_shifted``); the
        counts of inexact interior solves are added to ``istats``.
        """
        from schurilu.eigen._schurcheb._inexact import make_shifted

        S = make_shifted(split, sigma, self.backend, interior)
        nc = S.n
        if nc == 0:    # 1x1 matrix
            return np.ones((1, 1)), 0, True
        k = min(neig, nc)
        mm = 2 * neig if m is None else m
        mm = min(max(mm, k + 1), nc)
        v0 = rng.random(nc)
        if krylov == "arpack" and k < nc - 1 and mm > k:
            from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

            op = LinearOperator((nc, nc), matvec=S.matvec, dtype=np.float64)
            ok = True
            try:
                _, Z = eigsh(op, k=k, which="SA", ncv=mm, tol=tol, maxiter=maxiter * mm, v0=v0)
            except ArpackNoConvergence as exc:
                Z, ok = exc.eigenvectors, False
        else:
            # These are interpolation vectors pooled across shifts. Keep
            # the extra Ritz vectors for the final Rayleigh-Ritz step.
            res = trlan(S.matvec, nc, k, which="SA", m=mm, maxiter=maxiter, tol=tol, v0=v0,
                        rng=rng, nreturn=nvec, check_multiplicity=False, check_residuals=False)
            Z, ok = res.eigenvectors, res.converged
        X = np.vstack([S.extend(Z), Z])
        st = getattr(S, "stats", None)
        if st is not None and istats is not None:
            for key in ("solves", "iterations", "failures"):
                istats[key] += st[key]
            istats["ilu_nnz"] = max(istats["ilu_nnz"], st["ilu_nnz"])
        return X, S.matvecs, ok

    def _check_dd(self, split: SplitPencil, b: float) -> SplitPencil:
        ndom = split.dd.ndom
        for _ in range(3):
            lam = _min_eig_interior(split)
            if lam > b:
                return split
            if not isinstance(self.partition, str):
                break
            ndom *= 2
            if ndom >= self.A.shape[0]:
                break
            try:
                split = self._setup(ndom, strict=True)
            except ValueError:    # no interior unknowns are left
                break
        lam = _min_eig_interior(split)
        if lam <= b:
            warnings.warn(f"the interior blocks have an eigenvalue {lam:g} <= b = {b:g}; "
                          "the Schur complement may have poles in [a, b]", DDQualityWarning,
                          stacklevel=4)
        return split


def schurcheb(A: Any, M: Optional[Any] = None, a: float = 0.0, b: float = 2.0,
              neig: int = 20, ndom: int = 8, nnode: int = 8, m: Optional[int] = None, *,
              partition: Union[str, Tuple[Any, Any]] = "auto", check_dd: bool = False,
              krylov: str = "trlan", maxiter: int = 100, tol: float = 1e-8,
              orth: str = "mgs", orth_block: int = 32, node_vectors: Optional[int] = None,
              eigvecs: bool = True, residuals: bool = True, seed: int = 0, verbose: int = 0,
              backend: Optional[str] = None, interior_solver: str = "lu",
              interior_tol: Optional[float] = 1e-12, interior_maxiter: int = 500,
              interior_restart: int = 50, ilu_droptol: float = 1e-2,
              ilu_fill: int = 100, max_projected_bytes: Optional[int] = None,
              residual_tol: float = 1e-5) -> EigResult:
    """Eigenvalues of the pencil ``(A, M)`` in ``[a, b]`` by SchurCheb.

    Like the C++ Schurcheb, the solver computes the ``neig`` smallest Ritz pairs
    of the search space and returns those that lie in ``[a, b]`` (ascending).
    ``m`` is the Krylov subspace size at each node (default ``2*neig``).
    All ``neig`` Ritz values are in ``result.info["ritz_values"]``.

    ``node_vectors`` (default ``2*neig``) is how many Ritz vectors of each
    node's Schur complement enter the search space: the ``neig`` converged ones
    plus the next ones from the same Krylov subspace, at no extra Krylov cost.
    ``node_vectors=neig`` gives the search space of the original C++ code;
    the default is usually 100 to 1000 times more accurate inside ``[a, b]``.
    It applies to ``krylov="trlan"``.
    ``check_dd=True`` doubles ``ndom`` (up to three times) until ``b`` is below
    the smallest eigenvalue of the interior blocks.  Without that condition the
    accuracy depends on the partition.
    ``interior_solver="ilu"`` replaces the exact LU of the interior blocks by
    ILU-preconditioned GMRES (not in the C++ code; see :meth:`SchurCheb.solve`).
    See docs/eigen.md for the interface and accuracy considerations.
    """
    solver = SchurCheb(A, M, ndom=ndom, partition=partition, seed=seed, backend=backend)
    return solver.solve(a, b, neig, nnode=nnode, m=m, check_dd=check_dd, krylov=krylov,
                        maxiter=maxiter, tol=tol, orth=orth, orth_block=orth_block,
                        node_vectors=node_vectors, eigvecs=eigvecs, residuals=residuals,
                        verbose=verbose, interior_solver=interior_solver,
                        interior_maxiter=interior_maxiter, interior_restart=interior_restart,
                        interior_tol=interior_tol, ilu_droptol=ilu_droptol, ilu_fill=ilu_fill,
                        max_projected_bytes=max_projected_bytes, residual_tol=residual_tol)
