"""Numerical skeletons for nested, strongly or weakly admissible kernel blocks."""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import qr, solve_triangular

from schurilu._params import check_int, check_real
from .._custom import CustomKernel
from .._matrix import KernelOperator
from ._clusters import ClusterTree


class InteractionLists:
    """Traverse only the ancestors needed by the owned target clusters."""

    def __init__(self, tree, storage, eta):
        self.far: dict[int, tuple[int, ...]] = {}
        self.near: dict[int, tuple[int, ...]] = {}
        self.exterior: dict[int, tuple[int, ...]] = {}
        unresolved: dict[int, tuple[int, ...]] = {1: (1,)}
        self.exterior[1] = ()

        def visit(t):
            if t in unresolved:
                return
            parent = t//2
            visit(parent)
            far, close = [], []
            for k in unresolved[parent]:
                for s in (2*k, 2*k+1):
                    if s != t and (storage == "hss" or tree.separated(t, s, eta)):
                        far.append(s)
                    else:
                        close.append(s)
            unresolved[t] = tuple(close)
            self.exterior[t] = tuple(far) + self.exterior[parent]

        for level in tree.levels:
            for t in level:
                visit(t)
                outside = self.exterior[t]
                self.far[t] = outside[:len(outside)-len(self.exterior[t//2])] if t > 1 else ()
                if t >= tree.leaves:
                    self.near[t] = unresolved[t]


@dataclass
class Interpolation:
    """Rows of the transfer matrix follow left, then right child order."""

    transfer: np.ndarray
    left: int
    error: float
    capped: bool

    @property
    def rank(self) -> int:
        return self.transfer.shape[1]


def _interpolate(A, tol, max_rank):
    """Select skeleton rows by pivoted QR and a relative Frobenius tail test."""
    n = len(A)
    scale = float(np.max(np.abs(A), initial=0.))
    if not np.isfinite(scale):
        raise ValueError("nonfinite kernel samples")
    if not scale:
        return np.zeros((n, 0)), np.empty(0, dtype=np.intp), 0., False
    # A.T[:, piv] = Q R. The first r pivot rows interpolate the other
    # rows with coefficients (R11^-1 R12).T. No inverse is formed.
    B = A.T/scale
    if len(B) > 2*n:
        # Blocked elimination first. The pivoted QR then only sees n rows.
        B = qr(B, mode="r", overwrite_a=True, check_finite=False)[0][:n]
    _, R, piv = qr(B, mode="economic", pivoting=True, check_finite=False)
    squares = np.einsum("ij,ij->i", R, R)
    tail = np.sqrt(np.r_[np.cumsum(squares[::-1])[::-1], 0.])
    desired = int(np.flatnonzero(tail <= tol*tail[0])[0])
    r = desired if max_rank is None else min(desired, max_rank)
    if r == n:
        return np.eye(n), np.arange(n), 0., False
    transfer = np.empty((n, r))
    transfer[piv[:r]] = np.eye(r)
    transfer[piv[r:]] = solve_triangular(R[:r, :r], R[:r, r:], check_finite=False).T
    if not np.isfinite(transfer).all():
        raise np.linalg.LinAlgError("unstable interpolation matrix")
    return transfer, piv[:r], float(tail[r]/tail[0]), r < desired


class Evaluator:
    """Re-evaluate signal blocks on arbitrary local coordinate subsets."""

    def __init__(self, source):
        local = getattr(source, "_local", source)
        self.options: dict[str, Any] = dict(local._options(), noise=0.)
        self.shift = local._diagonal_shift
        self.name = local.derivative_name
        self.axis = local.derivative_axis
        self.symmetric = local.is_symmetric

    def __call__(self, X, Y=None):
        """Without ``Y`` the points are the same, and the diagonal is exact."""
        if not len(X) or Y is not None and not len(Y):
            return np.zeros((len(X), len(X if Y is None else Y)))
        op = KernelOperator(X, Y, **self.options)
        if self.name is not None:
            op = op.derivative(self.name, axis=self.axis)
        block = np.asarray(op.block(slice(None), slice(None), include_noise=False), dtype=float)
        if Y is None and not isinstance(op.kind, CustomKernel):
            # A squared distance from a matrix product is not exactly zero here.
            np.fill_diagonal(block, op.diag() - op._diagonal_shift)
        return block


class NestedBasis:
    """Build leaf interpolation matrices and transfer matrices bottom-up."""

    def __init__(self, source, storage, *, leaf_size=64, compression_tol=1.e-6,
                 eta=1., sample_size=96, max_rank=None, max_bytes=None):
        self.tree = tree = ClusterTree(source, leaf_size)
        self.team = team = tree.team
        self.eval = Evaluator(source)
        self.storage = storage

        def check():
            if storage not in ("h2", "hss"):
                raise ValueError("expected storage='h2' or storage='hss'")
            tol = check_real(compression_tol, "compression_tol")
            if not 0. < tol < 1.:
                raise ValueError("compression_tol must lie in (0, 1)")
            distance = check_real(eta, "eta")
            if distance == 0:
                raise ValueError("eta must be positive")
            budget = None if max_bytes is None else check_int(max_bytes, "max_bytes")
            cap = None if max_rank is None else check_int(max_rank, "max_rank", 1)
            return tol, distance, check_int(sample_size, "sample_size", 2), cap, budget
        tol, eta, self.sample_size, self.max_rank, self.max_bytes = team.checked(
            "compression options", check)
        team.same((storage, tol, eta, self.sample_size, self.max_rank), "compression options")
        # Samples are only as accurate as the source precision. A tighter
        # tolerance would fit their rounding errors with full ranks.
        self.tol = max(tol/max(tree.depth, 1), float(np.finfo(source.dtype).eps))
        self.nbytes = 0
        team.checked("hierarchy budget", self.reserve, tree.nbytes)
        self.links = team.checked("hierarchical partition", InteractionLists, tree, storage, eta)
        self.bases: dict[int, Interpolation] = {}
        self.skeletons: dict[int, np.ndarray] = {}
        self.peak_sample_rows = 0
        self.refined: set[int] = set()
        self.max_sample_size = 0
        self._build()

    def reserve(self, amount):
        if self.max_bytes is not None and self.nbytes + amount > self.max_bytes:
            raise MemoryError("local hierarchy exceeds max_bytes")
        self.nbytes += amount

    def _spread(self, t, width):
        """Evenly spaced IDs in cluster ``t`` and up to 32 midpoints of the gaps between them.

        With the points on the faces of its box, which single points outside a cloud are.
        """
        lo, hi = int(self.tree.lo[t]), int(self.tree.hi[t])
        count = min(hi-lo, width)
        if count == hi-lo:
            return np.arange(lo, hi), np.empty(0, dtype=np.intp)
        ids = lo + (hi-lo-1)*np.arange(count)//(count-1)
        gaps = np.flatnonzero(np.diff(ids) > 1)
        ncheck = min(32, len(gaps))  # at least one unsampled row
        pick = gaps[(2*np.arange(ncheck) + 1)*len(gaps)//(2*ncheck)]
        middle = (ids[pick] + ids[pick+1])//2
        ids = np.union1d(ids, self.tree.faces[t])
        return ids, np.setdiff1d(middle, ids)

    def _samples(self, nodes, width, graded):
        """Fitting and validation points of each node.

        Weakly admissible partners can touch the node. Even spacing can then
        step over the only points that interact strongly with it, so those
        partners are validated on parts that shrink toward the node, down to
        whole leaves. A node that fails is fitted on these parts.
        """
        tree = self.tree

        def proxy_ids():
            spread = functools.lru_cache(None)(self._spread)
            ids, checks = {}, {}
            for t in nodes:
                partners = self.links.exterior[t]
                close = tree.graded(t, partners) if self.storage == "hss" and partners else ()
                parts = [(int(s), width) for s in partners]
                fine = [(int(s), width) for s in close]
                sets = [spread(*p) for p in (parts + fine if graded else parts)]
                fit = np.concatenate([x for x, _ in sets]) if sets else np.empty(0, dtype=np.intp)
                check = np.concatenate([x for _, x in sets]) if sets else fit
                if graded:
                    fit = np.unique(fit)
                    check = np.setdiff1d(check, fit)
                elif fine:
                    # All of them. The few points that interact can be anywhere.
                    near = np.concatenate([spread(*p)[0] for p in fine])
                    check = np.union1d(check, np.setdiff1d(near, fit))
                ids[t], checks[t] = fit, check
                self.max_sample_size = max(self.max_sample_size, len(fit))
            if not ids:
                return {}, {}, np.empty(0, dtype=np.intp)
            flat = np.unique(np.concatenate(list(ids.values())+list(checks.values())))
            return ({t: np.searchsorted(flat, x) for t, x in ids.items()},
                    {t: np.searchsorted(flat, x) for t, x in checks.items()}, flat)
        positions, validation, ids = self.team.checked("proxy indices", proxy_ids)
        self.peak_sample_rows = max(self.peak_sample_rows, len(ids))
        return positions, validation, tree.samples(ids)

    def _signals(self, X, Y):
        block = self.eval(X, Y)
        if not self.eval.symmetric:
            block = np.column_stack((block, self.eval(Y, X).T))
        return block

    def _fit(self, t, C, left, samples):
        partners = self.links.exterior[t]
        if not partners:
            self.bases[t] = Interpolation(np.empty((len(C), 0)), left, 0., False)
            self.skeletons[t] = C[:0].copy()
            return True
        lookup, holdout, proxy = samples
        Y, check = proxy[lookup[t]], holdout[t]
        fit_tol = self.tol/4 if len(check) else self.tol
        U, take, error, capped = _interpolate(self._signals(C, Y), fit_tol, self.max_rank)
        if len(check) and len(take) < len(C):
            # A saturated QR can report a zero tail while missing whole
            # directions on the unsampled exterior. Test those directions
            # before accepting, and only refine the affected clusters.
            extra = self._signals(C, proxy[check])
            scale = float(np.max(np.abs(extra), initial=0.))
            if not np.isfinite(scale):
                raise ValueError("nonfinite validation kernel samples")
            if scale:
                extra = extra/scale
                err = np.linalg.norm(extra - U @ extra[take])/np.linalg.norm(extra)
                error = max(error, float(err))
                if not capped and error > self.tol:
                    self.refined.add(t)
                    return False
        self.reserve(U.nbytes)
        self.bases[t] = Interpolation(U, left, error, capped)
        self.skeletons[t] = C[take]
        return True

    def _build(self):
        tree = self.tree
        for depth in range(tree.depth, -1, -1):
            nodes = tree.levels[depth]
            children = (tree.children[depth].pull(self.skeletons)
                        if depth < tree.depth else {})
            width = self.sample_size
            graded = False
            while True:
                samples = self._samples(nodes, width, graded)

                def level():
                    repeat = []
                    for t in nodes:
                        if t >= tree.leaves:
                            left = 0
                            C = tree.X[tree.slice(t)]
                        else:
                            left = len(children[2*t])
                            C = np.vstack([children[2*t], children[2*t+1]])
                        if not self._fit(t, C, left, samples):
                            repeat.append(t)
                    return tuple(repeat)
                nodes = self.team.checked("nested interpolation", level)
                if not self.team.maximum(len(nodes)):
                    break
                if self.storage == "hss" and not graded:
                    graded = True
                else:
                    width *= 2
