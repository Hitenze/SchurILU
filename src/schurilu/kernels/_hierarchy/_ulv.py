"""Symmetric ULV elimination on a distributed HSS representation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.linalg.lapack import dpocon

from schurilu._params import check_int, check_real
from .._nystrom import _rhs, _Solver
from ._products import _symmetric_part


def _solve(L, B, transpose=False):
    if not B.size:
        return B.copy()
    return solve_triangular(L, B, lower=True, trans="T" if transpose else "N")


@dataclass
class _Elimination:
    Q: np.ndarray
    L: np.ndarray
    W: np.ndarray

    @property
    def nbytes(self):
        return self.Q.nbytes + self.L.nbytes + self.W.nbytes

    def up(self, B, mode):
        r = len(self.W)
        active = self.Q[:, :r].T @ B
        tail = self.Q[:, r:].T @ B
        if mode == "solve":
            tail = _solve(self.L, tail)
            active -= self.W @ tail
        return active, tail

    def down(self, active, tail, mode):
        r = len(self.W)
        if mode == "factor":
            y = active + self.W @ tail
            z = self.L @ tail
        else:
            y = active
            z = _solve(self.L, tail - self.W.T @ active, True)
        return self.Q[:, :r] @ y + self.Q[:, r:] @ z


def _resolved(A, Q, H, r, L):
    """Check the eliminated block at the scale of the original front."""
    diagonal = A.diagonal()
    tolerance = len(A)*np.finfo(float).eps
    peak = diagonal.max()
    if peak <= 0.:
        return False
    # Test suspiciously small pivots at the square root of the tolerance.
    # Compare Cholesky diagonals directly to avoid squaring extreme values.
    if L.diagonal().min() > np.sqrt(peak) * tolerance**.25:
        return True
    if r:
        # Rotating two duplicate samples into their difference can leave
        # a tiny positive variance. Retain the scale before cancellation.
        Z = Q[:, r:]
        diagonal = np.einsum("ij,i,ij->j", Z, diagonal, Z)
    scale = np.sqrt(np.maximum(diagonal, H.diagonal()[r:]))
    # With ANORM=1, DPOCON estimates 1 / ||D (L L.T)^-1 D||_1,
    # D = diag(scale). No inverse or unscaled squared pivots are formed.
    reciprocal, info = dpocon(L/scale[:, None], 1., uplo="L")
    return info == 0 and reciprocal > tolerance


def _eliminate(A, U, node):
    """Keep the span of U and eliminate its orthogonal complement."""
    m, r = U.shape
    if not r:
        Q = np.eye(m)
        R = np.empty((0, 0))
        H = A
    else:
        Q, upper = qr(U, mode="full")
        R = upper[:r].copy()
        H = Q.T @ A @ Q
    H = _symmetric_part(H)
    if not np.isfinite(H).all():
        raise FloatingPointError("nonfinite ULV front")
    if m == r:
        L, W = np.empty((0, 0)), np.empty((r, 0))
    else:
        try:
            L = np.linalg.cholesky(H[r:, r:])
            if not _resolved(A, Q, H, r, L):
                raise np.linalg.LinAlgError("numerically singular ULV block")
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                f"compressed HSS matrix is not positive definite to working precision at node {node}, "
                "reduce compression_tol, increase sample_size or use an explicit positive shift") from exc
        W = _solve(L, H[r:, :r]).T.copy()
    S = H[:r, :r] - W @ W.T
    return _Elimination(Q, L, W), (S, R)


class ULV(_Solver):
    """An SPD factorization of H + shift I with a fixed compressed HSS matrix H."""

    def __init__(self, matrix, *, shift=0., max_bytes=None, max_front_bytes=None):
        self.matrix = matrix
        self.shape, self.dtype, self._nloc = matrix.shape, matrix.dtype, len(matrix.X)
        self._rep = rep = matrix._rep
        team = rep.team
        self.layout = team.rows

        def options():
            if matrix.storage != "hss" or not matrix.is_symmetric:
                raise ValueError("ULV requires a symmetric HSS representation")
            return (check_real(shift, "shift"),
                    None if max_bytes is None else check_int(max_bytes, "max_bytes"),
                    None if max_front_bytes is None else check_int(max_front_bytes, "max_front_bytes"))
        self.shift, self._budget, self._front_budget = team.checked("ULV options", options)
        team.same(self.shift, "ULV shift")
        self.factor_bytes = 0
        self._peak = 0
        self._nodes: dict[int, _Elimination] = {}
        self._sent = self._received = 0
        start = team.sent, team.received
        self._factorize()
        volume = sum(np.log(e.L.diagonal()).sum() for e in self._nodes.values())
        self._logdet = 2.*float(team.total(float(volume)))
        count = sum(len(e.L) for e in self._nodes.values())
        self._stats = dict(
            local_bytes=self.factor_bytes, total_bytes=int(team.total(self.factor_bytes)),
            max_local_bytes=int(team.maximum(self.factor_bytes)),
            local_max_front=self._peak, max_front=int(team.maximum(self._peak)),
            root_front=int(team.total(len(self._nodes[1].L) if team.rank == 0 else 0)),
            local_eliminated=count, total_eliminated=int(team.total(count)),
            setup_sent_bytes=team.sent-start[0], setup_received_bytes=team.received-start[1])

    def _factorize(self):
        tree = self._rep.tree
        fronts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for depth in range(tree.depth, -1, -1):
            child = tree.children[depth].pull(fronts) if depth < tree.depth else {}

            def process():
                out = {}
                for t in tree.levels[depth]:
                    basis = self._rep.bases[t]
                    m, r = basis.transfer.shape
                    self._peak = max(self._peak, m)
                    if self._front_budget is not None and 8*m*m > self._front_budget:
                        raise MemoryError(f"ULV node {t} exceeds max_front_bytes")
                    if self._budget is not None and self.factor_bytes + 8*m*(2*m-r) > self._budget:
                        raise MemoryError(f"ULV factors at node {t} exceed max_bytes")
                    if depth == tree.depth:
                        A = self._rep.near.blocks[t, t].copy()
                        A.flat[::m+1] += self._rep.shift + self.shift
                        U = basis.transfer
                    else:
                        a, b = 2*t, 2*t+1
                        # The parent owns its left child and thus this coupling.
                        S1, R1 = child[a]
                        S2, R2 = child[b]
                        B = R1 @ self._rep.far.blocks[a, b] @ R2.T
                        A = np.block([[S1, B], [B.T, S2]])
                        U = np.vstack([R1 @ basis.transfer[:basis.left],
                                       R2 @ basis.transfer[basis.left:]])
                    elim, out[t] = _eliminate(A, U, t)
                    self._nodes[t] = elim
                    self.factor_bytes += elim.nbytes
                return out
            fronts = tree.team.checked("ULV elimination", process)

    def _run(self, B, mode):
        tree = self._rep.tree
        team = tree.team
        b, dtype, X = _rhs(self.layout, self._nloc, B, self.dtype, mode)
        begin = team.sent, team.received
        ordered = tree.perm.pull(X)
        active: dict[int, np.ndarray] = {}
        saved: dict[int, np.ndarray] = {}
        for depth in range(tree.depth, -1, -1):
            children = tree.children[depth].pull(active) if depth < tree.depth else {}

            def up():
                for t in tree.levels[depth]:
                    v = (ordered[tree.slice(t)] if depth == tree.depth else
                         np.vstack([children[2*t], children[2*t+1]]))
                    active[t], saved[t] = self._nodes[t].up(v, mode)
            team.checked("ULV forward substitution", up)

        out = team.checked("ULV back substitution", np.empty_like, ordered)
        for depth, level in enumerate(tree.levels):
            def down():
                packets = {}
                for t in level:
                    x = self._nodes[t].down(active[t], saved[t], mode)
                    if depth == tree.depth:
                        out[tree.slice(t)] = x
                    else:
                        cut = self._rep.bases[t].left
                        packets[2*t], packets[2*t+1] = x[:cut], x[cut:]
                return packets
            outgoing = team.checked("ULV back substitution", down)
            if depth < tree.depth:
                active = tree.children[depth].push(outgoing)
        values = tree.perm.invert_permutation(out)
        self._sent, self._received = team.sent-begin[0], team.received-begin[1]

        def finish():
            result = values.astype(dtype, copy=False)
            if not np.isfinite(result).all():
                raise FloatingPointError("ULV product overflowed")
            return result[:, 0] if b.ndim == 1 else result
        return team.checked("ULV result", finish)

    def __repr__(self) -> str:
        return f"ULV(n={self.shape[0]}, shift={self.shift}, dtype={self.dtype})"

    def solve(self, B):
        """Solve the represented system for local rows of a vector or block."""
        return self._run(B, "solve")

    def factor(self, B, *, inverse_transpose=False):
        """Apply F or F^-T, where F F.T is the shifted HSS representation."""
        inverse = self._rep.team.checked("ULV factor option", bool, inverse_transpose)
        return self._run(B, "inverse" if inverse else "factor")

    def logdet(self) -> float:
        """Return the log determinant of the represented shifted system."""
        return self._logdet

    def storage_stats(self):
        """Local and global factor storage, frontal order and communication."""
        return dict(self._stats, last_sent_bytes=self._sent, last_received_bytes=self._received)

    def __matmul__(self, B):
        if not self.shift:
            return self.matrix @ B
        # Apply the complete shift in the FP64 tree workspace. The scalar
        # itself may exceed FP32 range while its product is representable.
        b = _rhs(self.layout, self._nloc, B, self.dtype, "product")[0]
        return self.matrix._apply_nested(b, False, shift=self._rep.shift + self.shift)
